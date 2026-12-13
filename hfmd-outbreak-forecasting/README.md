# Provincial HFMD Outbreak Forecasting Pipeline

> **Transparency & Reproducibility Note:** This pipeline reproduces the feature-engineering and temporal validation methodology used in **Super AI Engineer Season 4 — Data Science & Big Data Hackathon (Ranked 14th / 112 Teams)**. Because private hackathon data cannot be redistributed, [`generate_epidemiology_panel.py`](generate_epidemiology_panel.py) generates a **deterministic simulated 77-province Thailand monthly epidemiological panel (`5,544` records, `2019–2024`)** modeling regional monsoon phase offsets (`Jun–Sep` Southwest Monsoon vs. `Oct–Dec` Southern Gulf Northeast Monsoon) and school-semester reopening transmission surges (`May–Jun`, `Nov`).

---

## Pipeline Architecture

1. **[`generate_epidemiology_panel.py`](generate_epidemiology_panel.py)** — Deterministic 77-province × 72-month panel generator (`seed=42`).
2. **[`features.py`](features.py)** — Leakage-free past-only per-province lag construction (`shift(1..12)`), 3-month rolling velocity, outbreak momentum, cyclical calendar encoding, and `Region × Monsoon` seasonal interactions.
3. **[`train_evaluate.py`](train_evaluate.py)** — Expanding-window `TimeSeriesSplit` cross-validation (`2020–2023`) + strict out-of-time `2024` holdout benchmark (`924` province-months) comparing **Seasonal Naive**, **Ridge Regression**, and **Random Forest Regressor**, exporting [`results/evaluation_metrics.json`](results/evaluation_metrics.json) and [`results/hfmd_forecast_error_analysis.png`](results/hfmd_forecast_error_analysis.png).

---

## 2024 Out-of-Time Holdout Benchmark (`924` Province-Months)

| Model | RMSE | MAE | MAPE | $R^2$ | RMSE Delta vs. Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (`lag_12m_yoy`) | `20.05` | `12.60` | `14.74%` | `0.9153` | — |
| Ridge Regression (L2 Linear) | `20.52` | `13.11` | `16.54%` | `0.9113` | `+2.34%` |
| **Random Forest Regressor (300 trees)** | **`17.52`** | **`10.71`** | **`13.01%`** | **`0.9354`** | **`-12.62%` (`-14.62%` vs. Ridge)** |

![HFMD Error Analysis](results/hfmd_forecast_error_analysis.png)

## Run Locally

```bash
python3 train_evaluate.py
```
