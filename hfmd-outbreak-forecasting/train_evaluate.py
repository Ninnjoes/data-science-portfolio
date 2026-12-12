"""
Provincial HFMD Outbreak Forecasting — Training, Temporal CV & Error Analysis
Evaluates:
  1. Seasonal Naive Baseline (prior-year same-province same-month `lag_12m_yoy`)
  2. Ridge Regression (L2 regularized linear baseline)
  3. Random Forest Regressor (non-linear spatiotemporal + monsoon interaction model)

Validation Strategy:
  - Expanding-window 4-fold Temporal Cross-Validation across chronological month blocks (2020-2023)
  - Strict out-of-time 12-month final holdout test set (2024: 77 provinces x 12 months = 924 records)
"""

import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generate_epidemiology_panel import generate_hfmd_panel
from features import build_spatiotemporal_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_pred_clipped = np.maximum(0.0, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred_clipped))
    mae = mean_absolute_error(y_true, y_pred_clipped)
    mape = float(np.mean(np.abs(y_true - y_pred_clipped) / np.maximum(1.0, y_true)) * 100.0)
    r2 = r2_score(y_true, y_pred_clipped)
    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape_pct": round(mape, 2),
        "r2": round(float(r2), 4),
    }


def run_training_and_evaluation() -> dict:
    raw_df = generate_hfmd_panel(seed=42)
    df, feature_cols = build_spatiotemporal_features(raw_df)

    # Chronological split: 2020-2023 for Expanding-Window Temporal CV, 2024 for Final Out-of-Time Holdout
    train_cv_df = df[df["year"] < 2024].reset_index(drop=True)
    holdout_df = df[df["year"] == 2024].reset_index(drop=True)

    # Group strictly by chronological year_month blocks so all 77 provinces move together per time step
    unique_months = sorted(train_cv_df["year_month"].unique())
    tscv = TimeSeriesSplit(n_splits=4)

    cv_rmse = {"seasonal_naive": [], "ridge": [], "random_forest": []}
    for train_m_idx, val_m_idx in tscv.split(unique_months):
        tr_months = set(np.array(unique_months)[train_m_idx])
        va_months = set(np.array(unique_months)[val_m_idx])

        tr_sub = train_cv_df[train_cv_df["year_month"].isin(tr_months)]
        va_sub = train_cv_df[train_cv_df["year_month"].isin(va_months)]

        X_tr, y_tr = tr_sub[feature_cols].values, tr_sub["hfmd_cases"].values
        X_va, y_va = va_sub[feature_cols].values, va_sub["hfmd_cases"].values

        cv_rmse["seasonal_naive"].append(compute_metrics(y_va, va_sub["lag_12m_yoy"].values)["rmse"])

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        ridge.fit(X_tr, y_tr)
        cv_rmse["ridge"].append(compute_metrics(y_va, ridge.predict(X_va))["rmse"])

        rf = RandomForestRegressor(n_estimators=250, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        cv_rmse["random_forest"].append(compute_metrics(y_va, rf.predict(X_va))["rmse"])

    # Final fit on full 2020-2023 history -> evaluate on strict 2024 out-of-time holdout (924 records)
    X_train, y_train = train_cv_df[feature_cols].values, train_cv_df["hfmd_cases"].values
    X_test, y_test = holdout_df[feature_cols].values, holdout_df["hfmd_cases"].values

    naive_pred = holdout_df["lag_12m_yoy"].values

    final_ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    final_ridge.fit(X_train, y_train)
    ridge_pred = np.maximum(0.0, final_ridge.predict(X_test))

    final_rf = RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1)
    final_rf.fit(X_train, y_train)
    rf_pred = np.maximum(0.0, final_rf.predict(X_test))

    m_naive = compute_metrics(y_test, naive_pred)
    m_ridge = compute_metrics(y_test, ridge_pred)
    m_rf = compute_metrics(y_test, rf_pred)

    rmse_reduction_vs_naive_pct = round(100.0 * (m_naive["rmse"] - m_rf["rmse"]) / m_naive["rmse"], 2)
    rmse_reduction_vs_ridge_pct = round(100.0 * (m_ridge["rmse"] - m_rf["rmse"]) / m_ridge["rmse"], 2)

    importances = sorted(
        zip(feature_cols, final_rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )

    # Render Visual Error Analysis Plot
    results_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    holdout_plot = holdout_df.copy()
    holdout_plot["rf_pred"] = rf_pred
    holdout_plot["naive_pred"] = naive_pred
    holdout_plot["abs_err"] = np.abs(y_test - rf_pred)

    monthly_agg = holdout_plot.groupby("month", as_index=False)[["hfmd_cases", "rf_pred", "naive_pred"]].sum()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    ax1.plot(monthly_agg["month"], monthly_agg["hfmd_cases"], marker="o", linewidth=2.2, color="#0F172A", label="Actual 2024 Cases")
    ax1.plot(monthly_agg["month"], monthly_agg["rf_pred"], marker="s", linewidth=2.0, linestyle="--", color="#2563EB", label=f"Random Forest (RMSE {m_rf['rmse']})")
    ax1.plot(monthly_agg["month"], monthly_agg["naive_pred"], marker="^", linewidth=1.6, linestyle=":", color="#94A3B8", label=f"Seasonal Naive (RMSE {m_naive['rmse']})")
    ax1.set_title("2024 Out-of-Time Holdout: National Monthly HFMD Trajectory", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Month of 2024 (Monsoon Peak: Jun–Sep)")
    ax1.set_ylabel("Total Provincial HFMD Cases")
    ax1.set_xticks(range(1, 13))
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=True, fontsize=8.8)

    top_feats = importances[:8][::-1]
    ax2.barh([f[0] for f in top_feats], [f[1] for f in top_feats], color="#0F172A", alpha=0.88)
    ax2.set_title("Top 8 Spatiotemporal & Seasonal Features (Random Forest)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Gini Importance Share")
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "hfmd_forecast_error_analysis.png")
    plt.savefig(plot_path)
    plt.close(fig)

    report = {
        "dataset_summary": {
            "provinces": int(raw_df["province_id"].nunique()),
            "total_raw_province_months": int(len(raw_df)),
            "supervised_post_warmup_rows": int(len(df)),
            "train_cv_period": "2020-01 to 2023-12 (3,696 rows)",
            "out_of_time_holdout_period": "2024-01 to 2024-12 (924 rows)",
        },
        "expanding_window_4fold_cv_mean_rmse": {
            k: f"{np.mean(v):.2f} +/- {np.std(v):.2f}" for k, v in cv_rmse.items()
        },
        "holdout_2024_metrics": {
            "seasonal_naive_baseline": m_naive,
            "ridge_regression": m_ridge,
            "random_forest_regressor": m_rf,
        },
        "random_forest_rmse_reduction_vs_naive_pct": rmse_reduction_vs_naive_pct,
        "random_forest_rmse_reduction_vs_ridge_pct": rmse_reduction_vs_ridge_pct,
        "top_5_features": [{ "feature": k, "importance": round(float(v), 4) } for k, v in importances[:5]],
    }

    with open(os.path.join(results_dir, "evaluation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== PROVINCIAL HFMD OUTBREAK FORECASTING EVALUATION ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_training_and_evaluation()
