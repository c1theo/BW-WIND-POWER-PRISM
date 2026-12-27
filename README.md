# BW-WIND-POWER-PRISM

**BW-WIND-POWER-PRISM: Air-Density-Corrected IEC Aerodynamic Physics, Multi-Scale WindPhysicsFiLMNet Ensembling, and Locally-Adaptive Split-Conformal Grid-Balancing Reserve Bounds**

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)  
**Paper:** BespokeWorks AI Scientific Verification Series Paper #234 (`BW_WIND_POWER_PRISM_PREPRINT.pdf`, CC-BY-4.0)  
**Code License:** MIT (100% commercial-permissive models only)

## Headline Verified Results (Official NASA POWER MERRA-2 8-Site UK/US Wind Corpus, `2020-2024`, `1,370,304` Locked Test Evaluations)

- **Corpus:** `40` official verbatim NASA Langley POWER MERRA-2 hourly UTC JSON archives (US Federal Public Domain) across `8` canonical UK/North-Sea & US wind corridors (`350,784` hourly site-observations, SHA-256 pinned in `data/manifest_wind_power_sha256.json`).
- **Strict Zero-Leakage Splits:** `Train 2020-2022` (`6` In-Site corridors: `DOG, HRN, ROS, ALV, FOW, BFL`) -> 100% untouched full seasonal year `Cal-2023` -> Locked `Test-2024` across `In-Site 6` and completely unseen `Zero-Shot Spatial-OOD 2` (`MRY` Moray Firth Offshore Scotland & `WYO` 2250m Thin-Air Highland WY) across `h = 1h, 3h, 6h`.
- **Point & Ramp Accuracy:** `#1/13` In-Site 6-Corridor 3-Horizon Macro RMSE = **`12.59%` CF**, `#1/13` Top-20% Severe Wind-Ramp RMSE = **`22.90%` CF**, and **UNANIMOUS `11/11` paired daily-block two-sided Wilcoxon MSE sweep across all 8 sites (`N = 2,928` site-days, ALL `p <= 8.04e-15` at every horizon)**; Pooled RMSE `13.44%` CF (`+30.66%` Skill vs Smart Persistence `19.15%`, crushing `Raw_WindSpeed_NoPhysics 17.28%` and `Abl_NoBaroclinicShear 14.57%`; RTX 4060 `WindPhysicsFiLMNet` earns `39.8% / 48.3% / 34.5%` OOF weight).
- **UNANIMOUS `#1/13` Locally-Adaptive Split-Conformal Grid-Balancing Reserves:** `88.72%` `90%` PI cov at **`49.47%` CF** macro Winkler (**`-14.4%`** vs homoscedastic `57.79%`, `-30.0%` at `h=1h`, `p = 0.00e+00`) and **`94.88%`** one-sided `95%` spinning-reserve safety (`h=1h: 95.50%`) at `#1/13` lowest **`14.00%` CF** mean reserve requirement & **`1.13`** Res95 Pinball (`vs 1.27`, `p = 1.28e-98`).
- **OP-16 Hostile Verification:** Bit-exact `0.000000e+00` live `+1e9` future-timestep corruption across all views & PyTorch `WindPhysicsFiLMNet`; 5-seed shuffled-target null `mean CF R^2 = -0.00478`; exact `0.000e+00` independent zero-shared-code float64 NPZ replay across `117` evals; `6/6` clean-shell `pytest -v test_wind_power_op16.py` PASS.

## Reproducing End-to-End

```bash
python fetch_nasa_power_wind.py
python run_wind_power_prism.py
python generate_wind_power_report_and_plots.py
pytest -v test_wind_power_op16.py
```

![BW-WIND-POWER-PRISM 300-DPI Dashboard](results/bw_wind_power_prism_dashboard.png)
