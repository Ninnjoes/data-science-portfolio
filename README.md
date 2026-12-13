# Applied Machine Learning & Spatiotemporal Forecasting Portfolio

Production-structured machine learning pipelines emphasizing **leakage-free temporal & cross-validation splits**, **domain-driven feature engineering**, **quantitative baseline benchmarking**, and **error analysis**.

---

## 1. Provincial HFMD Outbreak Forecasting (Epidemiological Time-Series ML)

* **Directory:** [`hfmd-outbreak-forecasting/`](hfmd-outbreak-forecasting/)
* **Domain Origin:** Modeled on the epidemiological forecasting task from **Super AI Engineer Season 4 — Data Science & Big Data Hackathon (Ranked 14th / 112 Teams)**.
* **Dataset:** `5,544` province-month observations across **77 Thailand provinces** (`2019-01` to `2024-12`; `4,620` supervised post-warmup records).
  * *Reproducibility Note:* `generate_epidemiology_panel.py` synthesizes a deterministic simulated 77-province panel reproducing regional monsoon phase lags and school-reopening transmission dynamics from the Super AI Engineer S4 task for full open-source reproducibility.
* **Feature Engineering (`features.py`):**
  * Strictly past-only per-province autoregressive lags (`lag_1m`, `lag_2m`, `lag_3m`, `lag_12m_yoy`), rolling 3-month velocity, and outbreak momentum (`lag_1m / rolling_mean_3m`).
  * Cyclical month encodings (`sin` / `cos`), school-reopening indicators (`May–Jun`, `Nov`), and **Region × Monsoon phase interactions** (Southwest Monsoon `Jun–Sep` vs. Southern Gulf Northeast Monsoon `Oct–Dec`).
* **Leakage-Free Validation & 2024 Out-of-Time Holdout Results (`924` province-months):**

| Model | Holdout RMSE | Holdout MAE | Holdout MAPE | Holdout $R^2$ | vs. Seasonal Naive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (`lag_12m_yoy`) | `20.05` | `12.60` | `14.74%` | `0.9153` | Baseline |
| Ridge Regression (L2 Linear) | `20.52` | `13.11` | `16.54%` | `0.9113` | `+2.34%` worse |
| **Random Forest Regressor (300 trees)** | **`17.52`** | **`10.71`** | **`13.01%`** | **`0.9354`** | **`-12.62%` RMSE (`-14.62%` vs Ridge)** |

![HFMD Error Analysis](hfmd-outbreak-forecasting/results/hfmd_forecast_error_analysis.png)

---

## 2. Tabular Binary Classification & Demographic Imputation Benchmark

* **Directory:** [`01-titanic-survival-prediction/`](01-titanic-survival-prediction/)
* **Summary:** End-to-end classification pipeline evaluating title-based demographic imputation and Stratified 5-Fold Cross-Validation (`Random Forest: 83.28% ± 0.74%`, `+4.60%` over heuristic baseline).

---

## Quickstart

```bash
pip install -r requirements.txt

# Run Provincial HFMD Outbreak Forecasting & regenerate metrics + error plots
python3 hfmd-outbreak-forecasting/train_evaluate.py
```
