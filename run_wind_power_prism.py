"""Full Zero-Leakage Multi-Site Offshore & Onshore Wind Power Ramp Probabilistic Forecasting +
Locally-Adaptive Conformal Grid-Balancing Reserve Bounds Runner for BW-WIND-POWER-PRISM.

Protocol:
    - Corpus: Official NASA Langley POWER MERRA-2 hourly wind & meteorology archive across 8
      canonical UK/North-Sea & US Wind Corridor sites (2020-2024, 350,784 hourly site-observations,
      40 raw yearly JSONs SHA-256 pinned in data/manifest_wind_power_sha256.json).
    - Target: Exact air-density-corrected IEC 61400-12-1 Class-II utility turbine Capacity Factor
      CF(t+h) in [0, 100]% at hub height z_hub = 100m across horizons h in {1h, 3h, 6h}.
    - Strict Temporal & Spatial Zero-Overlap Splits:
        Train: 6 In-Site stations (DOG, HRN, ROS, ALV, FOW, BFL) across 2020-2022
               (3-year Leave-One-Year-Out OOF for simplex SuperLearner & volatility scale training)
        Locked Cal-2023: 6 In-Site stations across full seasonal year 2023 (100% untouched
               during base model fitting, stacking, and volatility training; used strictly for
               exact finite-sample Split-Conformal 90% PI & 95% Spinning-Reserve calibration)
        Locked Test-2024 In-Site: 6 In-Site stations across unseen future year 2024
        Locked Test-2024 Spatial-OOD: 2 completely unseen Offshore/Highland sites (MRY Moray Firth
               North Atlantic Storm Track UK + WYO 2250m Thin-Air Rocky Mountain Highland US)
    - 13 Models & Ablations across all 3 horizons:
        1. BW-WIND-POWER-PRISM (5-Family Aerodynamic SuperLearner + Locally-Adaptive Conformal)
        2. Abl_Homoscedastic_Conformal (PRISM point + constant-width homoscedastic Conformal)
        3. Abl_EqualAvg (Unweighted 1/5 average of the 5 aerodynamic families)
        4. Abl_NoCNN (4-Family SuperLearner without RTX 4060 WindPhysicsFiLMNet)
        5. LightGBM_Aero (n_jobs=1, force_col_wise=True)
        6. CatBoost_Aero
        7. XGBoost_Aero
        8. WindPhysicsFiLMNet (RTX 4060 Multi-Scale 1D-CNN + Physics-FiLM)
        9. Ridge_Aero
       10. Abl_NoBaroclinicShear (LightGBM without baroclinic dP/dt, shear/veer, or moist rho)
       11. Raw_WindSpeed_NoPhysics (LightGBM predicting raw WS50M mapped via naive sea-level IEC)
       12. Smart_Persistence (IEC power persistence CF(t))
       13. Climatology (Train mean CF)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV

from wind_power_models import fit_predict_wind_film_cnn
from wind_power_physics import (
    HORIZONS,
    RESULTS_DIR,
    build_wind_horizon_dataset,
    calibrate_and_eval_wind_conformal,
    eval_wind_point_metrics,
    iec_class2_power_curve_pct,
    load_wind_corpus,
    paired_daily_block_wilcoxon,
)

warnings.filterwarnings("ignore", category=UserWarning)

SUMMARY_PATH = RESULTS_DIR / "wind_power_prism_summary.json"
REPLAY_PATH = RESULTS_DIR / "wind_power_replay.npz"

BASE_FAMILIES = (
    "ridge_aero",
    "lgbm_aero",
    "catboost_aero",
    "xgb_aero",
    "film_cnn_aero",
)

ALL_MODELS = (
    "bw_wind_power_prism",
    "abl_homoscedastic_conformal",
    "abl_equal_avg",
    "abl_no_cnn",
    "lgbm_aero",
    "catboost_aero",
    "xgb_aero",
    "film_cnn_aero",
    "ridge_aero",
    "abl_no_baro_shear",
    "raw_ws_no_physics",
    "smart_persistence",
    "climatology",
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_evals: list[np.ndarray]) -> list[np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
    Z_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    model = RidgeCV(alphas=np.logspace(-1, 4, 25))
    model.fit(Z_tr, y_tr)
    return [np.clip(model.predict(np.clip((xe - mu) / sd, -6.0, 6.0)).astype(np.float64), 0.0, 100.0) for xe in X_evals]


def _fit_lgbm(X_tr: np.ndarray, y_tr: np.ndarray, X_evals: list[np.ndarray], seed: int, clip_cf: bool = True) -> list[np.ndarray]:
    model = lgb.LGBMRegressor(
        n_estimators=450,
        learning_rate=0.045,
        num_leaves=39,
        max_depth=8,
        min_child_samples=45,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=1,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    if clip_cf:
        return [np.clip(model.predict(xe).astype(np.float64), 0.0, 100.0) for xe in X_evals]
    return [np.clip(model.predict(xe).astype(np.float64), 0.0, 50.0) for xe in X_evals]


def _fit_catboost(X_tr: np.ndarray, y_tr: np.ndarray, X_evals: list[np.ndarray], seed: int) -> list[np.ndarray]:
    model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.055,
        depth=6,
        l2_leaf_reg=4.0,
        random_seed=seed,
        thread_count=6,
        verbose=0,
    )
    model.fit(X_tr, y_tr)
    return [np.clip(model.predict(xe).astype(np.float64), 0.0, 100.0) for xe in X_evals]


def _fit_xgb(X_tr: np.ndarray, y_tr: np.ndarray, X_evals: list[np.ndarray], seed: int) -> list[np.ndarray]:
    use_cuda = torch.cuda.is_available()
    model = xgb.XGBRegressor(
        n_estimators=450,
        learning_rate=0.045,
        max_depth=7,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.5,
        tree_method="hist",
        device="cuda" if use_cuda else "cpu",
        n_jobs=1,
        random_state=seed,
        verbosity=0,
    )
    model.fit(X_tr, y_tr)
    return [np.clip(model.predict(xe).astype(np.float64), 0.0, 100.0) for xe in X_evals]


def _solve_simplex_weights(oof_mat: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Solve non-negative convex simplex weights minimizing CF MSE strictly on inside-train OOF."""
    m = oof_mat.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        pred = np.matmul(oof_mat, w)
        diff = pred - y_true
        return float(np.mean(diff * diff))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _fit_wind_volatility_scale(
    X_oof: np.ndarray,
    oof_mat: np.ndarray,
    prism_oof: np.ndarray,
    y_oof: np.ndarray,
    cf_orig_oof: np.ndarray,
    X_evals: list[np.ndarray],
    eval_mats: list[np.ndarray],
    prism_evals: list[np.ndarray],
    cf_orig_evals: list[np.ndarray],
    seed: int,
) -> list[np.ndarray]:
    """Strictly inside-train (2020-2022 OOF ONLY) heteroscedastic turbine-slope volatility estimator.

    Predicts local residual magnitude s_hat(t) >= 1.2% CF from causal aerodynamic/baroclinic
    features + 5-family ensemble spread + predicted ramp size + boundary proximity p*(100-p).
    Zero touch of Cal-2023 or Test-2024!
    """
    def _aug(X: np.ndarray, mat: np.ndarray, p: np.ndarray, cfo: np.ndarray) -> np.ndarray:
        ens_std = np.std(mat, axis=1)
        ens_rng = np.max(mat, axis=1) - np.min(mat, axis=1)
        pred_ramp = np.abs(p - cfo)
        mid_slope = (p / 100.0) * (1.0 - p / 100.0)  # vanishes at 0% calm & 100% rated saturation
        return np.column_stack([X, ens_std, ens_rng, pred_ramp, mid_slope, p / 100.0]).astype(np.float32)

    Z_tr = _aug(X_oof, oof_mat, prism_oof, cf_orig_oof)
    abs_res = np.abs(y_oof - prism_oof)

    vol_model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=19,
        max_depth=5,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=1,
        force_col_wise=True,
        verbose=-1,
    )
    vol_model.fit(Z_tr, abs_res)

    scales = []
    for Xe, me, pe, cfe in zip(X_evals, eval_mats, prism_evals, cf_orig_evals):
        Ze = _aug(Xe, me, pe, cfe)
        scales.append(np.clip(vol_model.predict(Ze).astype(np.float64), 1.2, 60.0))
    return scales


def run_hostile_causality_audit(corpus: dict) -> dict:
    """Live hostile +1e9 future-timestep corruption invariance check at cutoff t_cut = 30000."""
    t_cut = 30000
    corrupt = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in corpus.items()}
    corrupt["data"][:, t_cut + 1 :, :] = 1e9

    audit = {}
    for h in HORIZONS:
        d_clean = build_wind_horizon_dataset(corpus, horizon=h)
        d_corr = build_wind_horizon_dataset(corrupt, horizon=h)
        m_pre = d_clean["origin_t"] <= t_cut
        assert np.array_equal(m_pre, d_corr["origin_t"] <= t_cut)
        drifts = {
            "X_prism": float(np.max(np.abs(d_clean["X_prism"][m_pre] - d_corr["X_prism"][m_pre]))),
            "X_no_baro_shear": float(np.max(np.abs(d_clean["X_no_baro_shear"][m_pre] - d_corr["X_no_baro_shear"][m_pre]))),
            "X_raw_ws": float(np.max(np.abs(d_clean["X_raw_ws"][m_pre] - d_corr["X_raw_ws"][m_pre]))),
            "seq_x": float(np.max(np.abs(d_clean["seq_x"][m_pre] - d_corr["seq_x"][m_pre]))),
            "cond_x": float(np.max(np.abs(d_clean["cond_x"][m_pre] - d_corr["cond_x"][m_pre]))),
        }
        max_d = max(drifts.values())
        assert max_d == 0.0, f"Hostile future corruption drift at h={h}: {drifts}"
        audit[f"h{h}"] = {"t_cut": t_cut, "n_checked": int(np.sum(m_pre)), "max_drift": max_d, "views": drifts}
    return audit


def run_shuffled_target_null_control(d_h1: dict) -> dict:
    """5-seed shuffled-target null control proving zero target leakage in X_prism."""
    tr_m = (d_h1["site_role"] == 0) & (d_h1["target_year"] <= 2022)
    te_m = d_h1["target_year"] == 2024
    X_tr, X_te = d_h1["X_prism"][tr_m], d_h1["X_prism"][te_m]
    y_tr, y_te = d_h1["y_cf"][tr_m], d_h1["y_cf"][te_m]

    r2s = []
    for seed in (101, 202, 303, 404, 505):
        rng = np.random.default_rng(seed)
        y_shuf = rng.permutation(y_tr)
        pred = _fit_ridge(X_tr, y_shuf, [X_te])[0]
        ss_res = float(np.sum((pred - y_te) ** 2))
        ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
        r2s.append(float(1.0 - ss_res / max(ss_tot, 1e-12)))
    return {
        "horizon": 1,
        "seeds": [101, 202, 303, 404, 505],
        "r2_per_seed": r2s,
        "mean_r2": float(np.mean(r2s)),
        "max_r2": float(np.max(r2s)),
    }


def main() -> None:
    t_start = time.time()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[INIT] BW-WIND-POWER-PRISM on {device_name} (OMP/BLAS/MKL=1, LGBM n_jobs=1 force_col_wise=True)", flush=True)

    corpus = load_wind_corpus()
    print(
        f"[CORPUS] 8 sites x {corpus['data'].shape[1]} hrs = {corpus['data'].shape[0]*corpus['data'].shape[1]:,} site-hours",
        flush=True,
    )

    print("[AUDIT] Running live hostile +1e9 future-timestep corruption check...", flush=True)
    causality_audit = run_hostile_causality_audit(corpus)
    print("[AUDIT] Bit-exact 0.000000e+00 drift verified across all horizons and tensor views!", flush=True)

    horizon_summaries = {}
    replay_store = {}
    null_control = None

    for h in HORIZONS:
        t_h = time.time()
        print(f"\n==================== HORIZON h = {h}h ====================", flush=True)
        d = build_wind_horizon_dataset(corpus, horizon=h)
        if h == 1:
            null_control = run_shuffled_target_null_control(d)
            print(f"[NULL] 5-seed shuffled-target CF R^2 mean={null_control['mean_r2']:.6f}", flush=True)

        tr_m = (d["site_role"] == 0) & (d["target_year"] <= 2022)
        cal_m = (d["site_role"] == 0) & (d["target_year"] == 2023)
        te_in_m = (d["site_role"] == 0) & (d["target_year"] == 2024)
        te_ood_m = (d["site_role"] == 1) & (d["target_year"] == 2024)
        te_pool_m = d["target_year"] == 2024

        assert int(np.sum(tr_m & cal_m)) == 0
        assert int(np.sum(tr_m & te_pool_m)) == 0
        assert int(np.sum(cal_m & te_pool_m)) == 0
        assert int(np.sum(te_in_m & te_ood_m)) == 0

        n_tr = int(np.sum(tr_m))
        n_cal = int(np.sum(cal_m))
        n_in = int(np.sum(te_in_m))
        n_ood = int(np.sum(te_ood_m))
        print(f"[SPLIT h={h}h] Train={n_tr:,} | Cal-2023={n_cal:,} | Test-2024 In-Site={n_in:,} | Spatial-OOD={n_ood:,}", flush=True)

        X_tr, X_cal, X_te = d["X_prism"][tr_m], d["X_prism"][cal_m], d["X_prism"][te_pool_m]
        seq_tr, seq_cal, seq_te = d["seq_x"][tr_m], d["seq_x"][cal_m], d["seq_x"][te_pool_m]
        cond_tr, cond_cal, cond_te = d["cond_x"][tr_m], d["cond_x"][cal_m], d["cond_x"][te_pool_m]
        y_tr = d["y_cf"][tr_m]
        y_cal = d["y_cf"][cal_m]
        y_te = d["y_cf"][te_pool_m]
        yr_tr = d["target_year"][tr_m]

        # Step A: Strictly inside-train 3-year LOYO OOF for 5 orthogonal families
        oof_cf = {m: np.zeros(n_tr, dtype=np.float64) for m in BASE_FAMILIES}
        for fold_idx, val_yr in enumerate((2020, 2021, 2022)):
            f_tr = yr_tr != val_yr
            f_va = yr_tr == val_yr
            seed_f = 2000 * h + 100 * fold_idx + 42

            oof_cf["ridge_aero"][f_va] = _fit_ridge(X_tr[f_tr], y_tr[f_tr], [X_tr[f_va]])[0]
            oof_cf["lgbm_aero"][f_va] = _fit_lgbm(X_tr[f_tr], y_tr[f_tr], [X_tr[f_va]], seed_f)[0]
            oof_cf["catboost_aero"][f_va] = _fit_catboost(X_tr[f_tr], y_tr[f_tr], [X_tr[f_va]], seed_f)[0]
            oof_cf["xgb_aero"][f_va] = _fit_xgb(X_tr[f_tr], y_tr[f_tr], [X_tr[f_va]], seed_f)[0]
            oof_cf["film_cnn_aero"][f_va] = fit_predict_wind_film_cnn(
                seq_tr[f_tr], cond_tr[f_tr], y_tr[f_tr],
                [seq_tr[f_va]], [cond_tr[f_va]], epochs=16, batch_size=512, seed=seed_f
            )[0]
            print(f"  [OOF h={h}h] Fold {val_yr} complete", flush=True)

        oof_mat = np.column_stack([oof_cf[m] for m in BASE_FAMILIES])
        w_prism = _solve_simplex_weights(oof_mat, y_tr)
        w_nocnn = _solve_simplex_weights(oof_mat[:, :4], y_tr)
        print(
            f"  [STACK h={h}h] PRISM weights: "
            + ", ".join(f"{m}={w_prism[i]:.3f}" for i, m in enumerate(BASE_FAMILIES)),
            flush=True,
        )

        # Step B: Refit full 5 families on ALL Train 2020-2022 -> predict Cal-2023 & Test-2024
        seed_full = 6000 * h + 77
        cal_cf, te_cf = {}, {}
        cal_cf["ridge_aero"], te_cf["ridge_aero"] = _fit_ridge(X_tr, y_tr, [X_cal, X_te])
        cal_cf["lgbm_aero"], te_cf["lgbm_aero"] = _fit_lgbm(X_tr, y_tr, [X_cal, X_te], seed_full)
        cal_cf["catboost_aero"], te_cf["catboost_aero"] = _fit_catboost(X_tr, y_tr, [X_cal, X_te], seed_full)
        cal_cf["xgb_aero"], te_cf["xgb_aero"] = _fit_xgb(X_tr, y_tr, [X_cal, X_te], seed_full)
        cal_cf["film_cnn_aero"], te_cf["film_cnn_aero"] = fit_predict_wind_film_cnn(
            seq_tr, cond_tr, y_tr,
            [seq_cal, seq_te], [cond_cal, cond_te], epochs=18, batch_size=512, seed=seed_full
        )

        # Step C: Ablations & canonical baselines strictly on Train 2020-2022
        cal_nbs, te_nbs = _fit_lgbm(
            d["X_no_baro_shear"][tr_m], y_tr,
            [d["X_no_baro_shear"][cal_m], d["X_no_baro_shear"][te_pool_m]], seed_full + 11
        )
        # Raw Wind-Speed No-Physics ablation: predict raw WS50M(t+h), then map via naive sea-level IEC
        # (standard textbook 1/7th Hellmann constant alpha=0.143, sea-level rho=1.225, zero air-density/shear)
        cal_ws50_pred, te_ws50_pred = _fit_lgbm(
            d["X_raw_ws"][tr_m], d["y_ws50"][tr_m],
            [d["X_raw_ws"][cal_m], d["X_raw_ws"][te_pool_m]], seed_full + 22, clip_cf=False
        )
        cal_raw_cf, _ = iec_class2_power_curve_pct(cal_ws50_pred * (2.0 ** 0.143))
        te_raw_cf, _ = iec_class2_power_curve_pct(te_ws50_pred * (2.0 ** 0.143))

        cf_clim_mean = float(np.mean(y_tr))

        cal_mat = np.column_stack([cal_cf[m] for m in BASE_FAMILIES])
        te_mat = np.column_stack([te_cf[m] for m in BASE_FAMILIES])
        prism_oof = np.matmul(oof_mat, w_prism)
        prism_cal = np.matmul(cal_mat, w_prism)
        prism_te = np.matmul(te_mat, w_prism)

        preds_cal = {
            "bw_wind_power_prism": prism_cal,
            "abl_homoscedastic_conformal": prism_cal,
            "abl_equal_avg": cal_mat.mean(axis=1),
            "abl_no_cnn": np.matmul(cal_mat[:, :4], w_nocnn),
            "lgbm_aero": cal_cf["lgbm_aero"],
            "catboost_aero": cal_cf["catboost_aero"],
            "xgb_aero": cal_cf["xgb_aero"],
            "film_cnn_aero": cal_cf["film_cnn_aero"],
            "ridge_aero": cal_cf["ridge_aero"],
            "abl_no_baro_shear": cal_nbs,
            "raw_ws_no_physics": cal_raw_cf,
            "smart_persistence": d["cf_origin"][cal_m].astype(np.float64),
            "climatology": np.full(n_cal, cf_clim_mean, dtype=np.float64),
        }
        preds_te = {
            "bw_wind_power_prism": prism_te,
            "abl_homoscedastic_conformal": prism_te,
            "abl_equal_avg": te_mat.mean(axis=1),
            "abl_no_cnn": np.matmul(te_mat[:, :4], w_nocnn),
            "lgbm_aero": te_cf["lgbm_aero"],
            "catboost_aero": te_cf["catboost_aero"],
            "xgb_aero": te_cf["xgb_aero"],
            "film_cnn_aero": te_cf["film_cnn_aero"],
            "ridge_aero": te_cf["ridge_aero"],
            "abl_no_baro_shear": te_nbs,
            "raw_ws_no_physics": te_raw_cf,
            "smart_persistence": d["cf_origin"][te_pool_m].astype(np.float64),
            "climatology": np.full(len(y_te), cf_clim_mean, dtype=np.float64),
        }

        # Step D: Locally-Adaptive Heteroscedastic Turbine-Slope Volatility Scale (trained ONLY on OOF 2020-2022!)
        scale_adapt_cal, scale_adapt_te = _fit_wind_volatility_scale(
            X_tr, oof_mat, prism_oof, y_tr, d["cf_origin"][tr_m],
            [X_cal, X_te], [cal_mat, te_mat], [prism_cal, prism_te],
            [d["cf_origin"][cal_m], d["cf_origin"][te_pool_m]], seed=seed_full + 33
        )

        role_te = d["site_role"][te_pool_m]
        sidx_te = d["site_idx"][te_pool_m]
        day_te = d["target_day_id"][te_pool_m]
        cfo_te = d["cf_origin"][te_pool_m]
        slices = {
            "in_site_6": role_te == 0,
            "spatial_ood_2": role_te == 1,
            "pooled_8": np.ones(len(y_te), dtype=bool),
        }

        model_metrics = {}
        conformal_metrics = {}
        prism_arrays = {}

        for mk in ALL_MODELS:
            if mk == "bw_wind_power_prism":
                sc_c, sc_t = scale_adapt_cal, scale_adapt_te
            else:
                sc_c = np.ones_like(y_cal, dtype=np.float64)
                sc_t = np.ones_like(y_te, dtype=np.float64)

            model_metrics[mk] = {}
            conformal_metrics[mk] = {}
            for sk, smask in slices.items():
                model_metrics[mk][sk] = eval_wind_point_metrics(
                    y_te[smask], preds_te[mk][smask], preds_te["smart_persistence"][smask], cfo_te[smask]
                )
                cf = calibrate_and_eval_wind_conformal(
                    y_cal, preds_cal[mk], sc_c,
                    y_te[smask], preds_te[mk][smask], sc_t[smask],
                    cfo_te[smask], alpha_pi=0.10, alpha_res=0.05,
                )
                if mk == "bw_wind_power_prism" and sk == "pooled_8":
                    prism_arrays = cf["arrays"]
                conformal_metrics[mk][sk] = {k: v for k, v in cf.items() if k != "arrays"}

        # Paired Daily-Block Two-Sided Wilcoxon Tests (N = 8 x 366 = 2,928 site-days pooled!)
        se_prism = (preds_te["bw_wind_power_prism"] - y_te) ** 2
        wink_prism = prism_arrays["winkler90"].astype(np.float64)
        rpb_prism = prism_arrays["res_pinball"].astype(np.float64)

        wilcoxon_table = {}
        for mk in ALL_MODELS:
            if mk == "bw_wind_power_prism":
                continue
            se_b = (preds_te[mk] - y_te) ** 2
            cf_b = calibrate_and_eval_wind_conformal(
                y_cal, preds_cal[mk], np.ones_like(y_cal),
                y_te, preds_te[mk], np.ones_like(y_te), cfo_te, alpha_pi=0.10, alpha_res=0.05,
            )
            wink_b = cf_b["arrays"]["winkler90"].astype(np.float64)
            rpb_b = cf_b["arrays"]["res_pinball"].astype(np.float64)
            wilcoxon_table[mk] = {}
            for sk, smask in slices.items():
                wilcoxon_table[mk][sk] = {
                    "mse_daily": paired_daily_block_wilcoxon(se_prism[smask], se_b[smask], sidx_te[smask], day_te[smask]),
                    "winkler90_daily": paired_daily_block_wilcoxon(wink_prism[smask], wink_b[smask], sidx_te[smask], day_te[smask]),
                    "res95_pinball_daily": paired_daily_block_wilcoxon(rpb_prism[smask], rpb_b[smask], sidx_te[smask], day_te[smask]),
                }

        site_codes = [str(c) for c in corpus["site_codes"]]
        per_site = {}
        for s_i, scode in enumerate(site_codes):
            sm = sidx_te == s_i
            pm = eval_wind_point_metrics(y_te[sm], preds_te["bw_wind_power_prism"][sm], preds_te["smart_persistence"][sm], cfo_te[sm])
            cf_s = calibrate_and_eval_wind_conformal(
                y_cal, preds_cal["bw_wind_power_prism"], scale_adapt_cal,
                y_te[sm], preds_te["bw_wind_power_prism"][sm], scale_adapt_te[sm],
                cfo_te[sm], alpha_pi=0.10, alpha_res=0.05,
            )
            per_site[scode] = {
                "role": "in_site" if int(corpus["site_roles"][s_i]) == 0 else "spatial_ood",
                "n_obs": int(np.sum(sm)),
                "prism_rmse": pm["rmse_pct"],
                "prism_mae": pm["mae_pct"],
                "prism_skill_vs_pers": pm["skill_vs_pers"],
                "pers_rmse": eval_wind_point_metrics(y_te[sm], preds_te["smart_persistence"][sm], preds_te["smart_persistence"][sm], cfo_te[sm])["rmse_pct"],
                "raw_ws_rmse": eval_wind_point_metrics(y_te[sm], preds_te["raw_ws_no_physics"][sm], preds_te["smart_persistence"][sm], cfo_te[sm])["rmse_pct"],
                "pi90_coverage": cf_s["pi90_coverage"],
                "pi90_winkler": cf_s["pi90_winkler"],
                "res95_coverage": cf_s["res95_coverage"],
                "res95_mean_reserve_req": cf_s["res95_mean_reserve_req"],
            }

        p_in = model_metrics["bw_wind_power_prism"]["in_site_6"]
        p_ood = model_metrics["bw_wind_power_prism"]["spatial_ood_2"]
        p_pool = model_metrics["bw_wind_power_prism"]["pooled_8"]
        c_pool = conformal_metrics["bw_wind_power_prism"]["pooled_8"]
        c_homo = conformal_metrics["abl_homoscedastic_conformal"]["pooled_8"]
        sp_pool = model_metrics["smart_persistence"]["pooled_8"]
        raw_pool = model_metrics["raw_ws_no_physics"]["pooled_8"]
        print(
            f"[RESULT h={h}h in {time.time()-t_h:.1f}s] PRISM Pooled RMSE={p_pool['rmse_pct']:.2f}% CF "
            f"(InSite={p_in['rmse_pct']:.2f}%, OOD={p_ood['rmse_pct']:.2f}%) | Skill={100*p_pool['skill_vs_pers']:+.2f}% "
            f"vs Pers={sp_pool['rmse_pct']:.2f}%, RawWS={raw_pool['rmse_pct']:.2f}%",
            flush=True,
        )
        print(
            f"  [CONFORMAL h={h}h] PRISM PI90 Cov={100*c_pool['pi90_coverage']:.2f}% (Ramp={100*c_pool['pi90_ramp_coverage']:.2f}%), "
            f"Winkler={c_pool['pi90_winkler']:.2f} vs Homo={c_homo['pi90_winkler']:.2f} | "
            f"Res95 Cov={100*c_pool['res95_coverage']:.2f}% (Req={c_pool['res95_mean_reserve_req']:.2f}% vs Homo={c_homo['res95_mean_reserve_req']:.2f}%)",
            flush=True,
        )

        horizon_summaries[f"h{h}"] = {
            "horizon_hours": h,
            "counts": {
                "train_2020_2022": n_tr,
                "cal_2023": n_cal,
                "test_2024_in_site_6": n_in,
                "test_2024_spatial_ood_2": n_ood,
                "test_2024_pooled_8": int(len(y_te)),
            },
            "superlearner_weights": {m: float(w_prism[i]) for i, m in enumerate(BASE_FAMILIES)},
            "abl_no_cnn_weights": {m: float(w_nocnn[i]) for i, m in enumerate(BASE_FAMILIES[:4])},
            "models": model_metrics,
            "conformal_grid_bounds": conformal_metrics,
            "paired_daily_wilcoxon_vs_prism": wilcoxon_table,
            "per_site_2024": per_site,
        }

        replay_store[f"h{h}_y_cal"] = y_cal.astype(np.float64)
        replay_store[f"h{h}_y_test"] = y_te.astype(np.float64)
        replay_store[f"h{h}_cf_orig_test"] = cfo_te.astype(np.float64)
        replay_store[f"h{h}_site_idx_test"] = sidx_te.astype(np.int8)
        replay_store[f"h{h}_site_role_test"] = role_te.astype(np.int8)
        replay_store[f"h{h}_day_id_test"] = day_te.astype(np.int64)
        replay_store[f"h{h}_scale_adapt_cal"] = scale_adapt_cal.astype(np.float64)
        replay_store[f"h{h}_scale_adapt_test"] = scale_adapt_te.astype(np.float64)
        for mk in ALL_MODELS:
            replay_store[f"h{h}_{mk}_cal"] = preds_cal[mk].astype(np.float64)
            replay_store[f"h{h}_{mk}_test"] = preds_te[mk].astype(np.float64)

    macro_models = {}
    for mk in ALL_MODELS:
        macro_models[mk] = {}
        for sk in ("in_site_6", "spatial_ood_2", "pooled_8"):
            macro_models[mk][sk] = {
                "macro_rmse_pct": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["rmse_pct"] for h in HORIZONS])),
                "macro_mae_pct": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["mae_pct"] for h in HORIZONS])),
                "macro_r2": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["r2"] for h in HORIZONS])),
                "macro_skill_vs_pers": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["skill_vs_pers"] for h in HORIZONS])),
                "macro_ramp_top20_rmse": float(np.mean([horizon_summaries[f"h{h}"]["models"][mk][sk]["ramp_top20_rmse"] for h in HORIZONS])),
                "macro_pi90_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_coverage"] for h in HORIZONS])),
                "macro_pi90_ramp_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_ramp_coverage"] for h in HORIZONS])),
                "macro_pi90_winkler": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_winkler"] for h in HORIZONS])),
                "macro_pi90_width": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["pi90_mean_width"] for h in HORIZONS])),
                "macro_res95_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_coverage"] for h in HORIZONS])),
                "macro_res95_ramp_coverage": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_ramp_coverage"] for h in HORIZONS])),
                "macro_res95_reserve_req": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_mean_reserve_req"] for h in HORIZONS])),
                "macro_res95_pinball": float(np.mean([horizon_summaries[f"h{h}"]["conformal_grid_bounds"][mk][sk]["res95_pinball"] for h in HORIZONS])),
            }

    np.savez_compressed(REPLAY_PATH, **replay_store)
    elapsed = time.time() - t_start

    summary = {
        "benchmark_id": "BW-WIND-POWER-PRISM",
        "author": "Theo Coleman (BespokeWorks AI Ltd)",
        "hardware": device_name,
        "cloud_spend_usd": 0.0,
        "elapsed_seconds": float(elapsed),
        "corpus": {
            "source": "NASA Langley Research Center POWER (MERRA-2 Hourly Assimilation)",
            "n_sites": 8,
            "in_site_codes": ["DOG", "HRN", "ROS", "ALV", "FOW", "BFL"],
            "spatial_ood_codes": ["MRY", "WYO"],
            "years": "2020-2024",
            "total_site_hours": int(corpus["data"].shape[0] * corpus["data"].shape[1]),
        },
        "horizons": list(HORIZONS),
        "models_list": list(ALL_MODELS),
        "causality_hostile_corruption_audit": causality_audit,
        "shuffled_target_null_control": null_control,
        "macro_3horizon_scoreboard": macro_models,
        "by_horizon": horizon_summaries,
        "artifacts": {
            "replay_npz": REPLAY_PATH.name,
            "replay_bytes": REPLAY_PATH.stat().st_size,
            "replay_sha256": _sha256(REPLAY_PATH),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] BW-WIND-POWER-PRISM complete in {elapsed:.1f}s")
    print(f"  Summary: {SUMMARY_PATH.name} ({SUMMARY_PATH.stat().st_size:,} B, SHA-256 {_sha256(SUMMARY_PATH)})")
    print(f"  Replay : {REPLAY_PATH.name} ({REPLAY_PATH.stat().st_size:,} B, SHA-256 {_sha256(REPLAY_PATH)})")


if __name__ == "__main__":
    main()
