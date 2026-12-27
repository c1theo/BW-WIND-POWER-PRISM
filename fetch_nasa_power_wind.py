"""Fetch official NASA Langley POWER MERRA-2 hourly wind & meteorology corpus (2020-2024)
across 8 canonical UK/North-Sea and US Wind Corridor sites and pin SHA-256 digests.

Data Source:
    NASA Langley Research Center (LaRC) POWER Project (MERRA-2 Hourly Assimilation)
    Community: Renewable Energy (RE), Public Domain (US Federal Government)
    Endpoint: https://power.larc.nasa.gov/api/temporal/hourly/point (UTC standard)

Site Design (6 In-Site Train/Cal/Test + 2 Zero-Shot Spatial-OOD Offshore/Highland Sites):
    In-Site (Train 2020-2022, Cal 2023, In-Site Future Test 2024):
        DOG - Dogger Bank Offshore, UK North Sea (54.7667N, 2.3333E, 0m)
        HRN - Hornsea Offshore, UK North Sea (53.8850N, 1.7911E, 0m)
        ROS - Roscoe Wind Corridor, TX, USA (32.4468N, -100.5387W, 728m)
        ALV - Alta Tehachapi Pass, CA, USA (35.0211N, -118.3210W, 1150m)
        FOW - Fowler Ridge, IN, USA (40.6100N, -87.3200W, 245m)
        BFL - Buffalo Ridge, MN, USA (44.2700N, -96.2800W, 540m)
    Spatial-OOD (Zero-Shot Unseen Sites, Evaluated ONLY on Locked Future Test 2024):
        MRY - Moray Firth Offshore/Highland, Scotland UK (58.1833N, -2.7200W, 0m)
        WYO - Chokecherry Highland Corridor, WY, USA (41.6500N, -107.1800W, 2250m)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import concurrent.futures
import datetime as dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = DATA_DIR / "manifest_wind_power_sha256.json"
CACHE_PATH = DATA_DIR / "wind_power_8site_2020_2024.npz"

YEARS = (2020, 2021, 2022, 2023, 2024)

PARAMETERS = [
    "WS50M",   # Wind speed at 50m (m/s)
    "WS10M",   # Wind speed at 10m (m/s)
    "WD50M",   # Wind direction at 50m (deg)
    "WD10M",   # Wind direction at 10m (deg)
    "T2M",     # 2m air temperature (C)
    "RH2M",    # 2m relative humidity (%)
    "PS",      # Surface pressure (kPa)
]

SITES = [
    {"code": "DOG", "name": "Dogger_Bank_UK", "lat": 54.76670, "lon": 2.33330, "elev_m": 0.0, "regime": "North_Sea_Offshore", "role": "in_site"},
    {"code": "HRN", "name": "Hornsea_UK", "lat": 53.88500, "lon": 1.79110, "elev_m": 0.0, "regime": "Southern_North_Sea_Offshore", "role": "in_site"},
    {"code": "ROS", "name": "Roscoe_TX_USA", "lat": 32.44680, "lon": -100.53870, "elev_m": 728.0, "regime": "Great_Plains_LLJ", "role": "in_site"},
    {"code": "ALV", "name": "Tehachapi_CA_USA", "lat": 35.02110, "lon": -118.32100, "elev_m": 1150.0, "regime": "Mountain_Pass_Thermal", "role": "in_site"},
    {"code": "FOW", "name": "Fowler_Ridge_IN_USA", "lat": 40.61000, "lon": -87.32000, "elev_m": 245.0, "regime": "Midwest_Frontal_Plain", "role": "in_site"},
    {"code": "BFL", "name": "Buffalo_Ridge_MN_USA", "lat": 44.27000, "lon": -96.28000, "elev_m": 540.0, "regime": "Upper_Plains_Synoptic", "role": "in_site"},
    {"code": "MRY", "name": "Moray_Firth_Scotland_UK", "lat": 58.18330, "lon": -2.72000, "elev_m": 0.0, "regime": "North_Atlantic_Offshore_Storm", "role": "spatial_ood"},
    {"code": "WYO", "name": "Chokecherry_Highland_WY_USA", "lat": 41.65000, "lon": -107.18000, "elev_m": 2250.0, "regime": "Rocky_Mountain_Highland", "role": "spatial_ood"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_url(lat: float, lon: float, year: int) -> str:
    p_str = ",".join(PARAMETERS)
    return (
        "https://power.larc.nasa.gov/api/temporal/hourly/point"
        f"?parameters={p_str}&community=RE"
        f"&longitude={lon:.5f}&latitude={lat:.5f}"
        f"&start={year}0101&end={year}1231&time-standard=UTC&format=JSON"
    )


def fetch_site_year_json(site: dict, year: int) -> Path:
    fname = f"nasa_power_wind_{site['code'].lower()}_{year}.json"
    out_path = DATA_DIR / fname
    if out_path.exists() and out_path.stat().st_size > 400_000:
        return out_path
    url = build_url(site["lat"], site["lon"], year)
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "BespokeWorks-WindPower-PRISM/1.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            parsed = json.loads(raw.decode("utf-8"))
            if "properties" not in parsed or "parameter" not in parsed["properties"]:
                raise RuntimeError(f"Unexpected payload for {site['code']} {year}")
            out_path.write_bytes(raw)
            print(f"[OK] {fname}: {len(raw):,} bytes", flush=True)
            return out_path
        except Exception as exc:
            print(f"[RETRY {attempt+1}] {site['code']} {year}: {exc}", flush=True)
            time.sleep(2.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch NASA POWER for {site['code']} {year}")


def parse_and_pin() -> dict:
    tasks = [(s, yr) for s in SITES for yr in YEARS]
    print(f"[FETCH] Downloading/verifying {len(tasks)} official NASA POWER MERRA-2 wind files...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_site_year_json, s, yr) for s, yr in tasks]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    raw_manifest = {}
    site_arrays = []
    common_keys = None

    for site in SITES:
        site_keys = []
        site_mats = []
        for yr in YEARS:
            fpath = DATA_DIR / f"nasa_power_wind_{site['code'].lower()}_{yr}.json"
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            pmap = payload["properties"]["parameter"]
            keys = sorted(pmap[PARAMETERS[0]].keys())
            mat = np.zeros((len(keys), len(PARAMETERS)), dtype=np.float64)
            missing_counts = {}
            for j, p in enumerate(PARAMETERS):
                vals = np.array([float(pmap[p][k]) for k in keys], dtype=np.float64)
                bad = (vals <= -900.0) | ~np.isfinite(vals)
                missing_counts[p] = int(np.sum(bad))
                mat[:, j] = np.where(bad, np.nan, vals)
            raw_manifest[fpath.name] = {
                "site_code": site["code"],
                "site_name": site["name"],
                "year": yr,
                "lat": site["lat"],
                "lon": site["lon"],
                "elev_m": site["elev_m"],
                "regime": site["regime"],
                "role": site["role"],
                "url": build_url(site["lat"], site["lon"], yr),
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "n_hours": len(keys),
                "missing_fill_values": missing_counts,
            }
            site_keys.extend(keys)
            site_mats.append(mat)

        full_mat = np.vstack(site_mats)
        for j in range(len(PARAMETERS)):
            col = full_mat[:, j]
            bad = ~np.isfinite(col)
            if np.any(bad):
                good_idx = np.where(~bad)[0]
                for idx in np.where(bad)[0]:
                    prev = good_idx[good_idx < idx]
                    col[idx] = col[prev[-1]] if len(prev) > 0 else col[good_idx[0]]
                full_mat[:, j] = col

        if common_keys is None:
            common_keys = site_keys
        else:
            assert site_keys == common_keys, f"Timestamp key mismatch for {site['code']}"

        site_arrays.append(full_mat.astype(np.float32))
        print(
            f"  Parsed {site['code']} (2020-2024): T={len(site_keys)}, "
            f"WS50M mean={full_mat[:,0].mean():.2f} m/s, max={full_mat[:,0].max():.1f} m/s, "
            f"PS mean={full_mat[:,6].mean():.1f} kPa",
            flush=True,
        )

    assert common_keys is not None
    n_t = len(common_keys)
    years_arr = np.zeros(n_t, dtype=np.int16)
    months = np.zeros(n_t, dtype=np.int8)
    days = np.zeros(n_t, dtype=np.int8)
    hours = np.zeros(n_t, dtype=np.int8)
    doys = np.zeros(n_t, dtype=np.int16)
    epoch_sec = np.zeros(n_t, dtype=np.int64)

    for i, k in enumerate(common_keys):
        yr = int(k[0:4])
        mo = int(k[4:6])
        dy = int(k[6:8])
        hr = int(k[8:10])
        t_utc = dt.datetime(yr, mo, dy, hr, 0, 0, tzinfo=dt.timezone.utc)
        years_arr[i] = yr
        months[i] = mo
        days[i] = dy
        hours[i] = hr
        doys[i] = int(t_utc.timetuple().tm_yday)
        epoch_sec[i] = int(t_utc.timestamp())

    diffs = np.diff(epoch_sec)
    assert np.all(diffs == 3600), f"Non-hourly gap detected: min={diffs.min()}, max={diffs.max()}"

    data_tensor = np.stack(site_arrays, axis=0)  # (8, 43848, 7)
    site_codes = np.array([s["code"] for s in SITES])
    site_roles = np.array([0 if s["role"] == "in_site" else 1 for s in SITES], dtype=np.int8)
    lats = np.array([s["lat"] for s in SITES], dtype=np.float64)
    lons = np.array([s["lon"] for s in SITES], dtype=np.float64)
    elevs = np.array([s["elev_m"] for s in SITES], dtype=np.float64)

    np.savez_compressed(
        CACHE_PATH,
        data=data_tensor,
        param_names=np.array(PARAMETERS),
        site_codes=site_codes,
        site_roles=site_roles,
        lats=lats,
        lons=lons,
        elevs=elevs,
        years=years_arr,
        months=months,
        days=days,
        hours=hours,
        doys=doys,
        epoch_sec=epoch_sec,
        timestamps=np.array(common_keys),
    )

    manifest = {
        "benchmark": "BW-WIND-POWER-PRISM",
        "source": "NASA Langley Research Center POWER Project (MERRA-2 Hourly Assimilation)",
        "license": "US Federal Public Domain (NASA POWER Open Data)",
        "time_standard": "UTC",
        "date_span": "20200101..20241231",
        "parameters": PARAMETERS,
        "counts": {
            "n_sites": len(SITES),
            "n_in_site": int(np.sum(site_roles == 0)),
            "n_spatial_ood_sites": int(np.sum(site_roles == 1)),
            "n_hours_per_site": int(n_t),
            "total_site_hours": int(len(SITES) * n_t),
            "n_raw_files": len(raw_manifest),
            "train_years": [2020, 2021, 2022],
            "calibration_year": 2023,
            "locked_test_year": 2024,
        },
        "cache_file": {
            "filename": CACHE_PATH.name,
            "bytes": CACHE_PATH.stat().st_size,
            "sha256": sha256_file(CACHE_PATH),
        },
        "raw_files": raw_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {CACHE_PATH.name} ({CACHE_PATH.stat().st_size:,} bytes) & {MANIFEST_PATH.name}")
    return manifest


if __name__ == "__main__":
    parse_and_pin()
