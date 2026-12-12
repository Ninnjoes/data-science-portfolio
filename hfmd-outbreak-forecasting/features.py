"""
Leakage-Free Spatiotemporal & Seasonal Feature Engineering
Constructs strictly past-only autoregressive lags (`shift(1..12)` per province)
and Region x Month seasonal climatic interaction features inspired by Super AI S4.
"""

import numpy as np
import pandas as pd


def build_spatiotemporal_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = raw_df.sort_values(["province_id", "year", "month"]).copy()
    grp = df.groupby("province_id")["hfmd_cases"]

    # Strictly past-only lags per province (zero future target leakage)
    df["lag_1m"] = grp.shift(1)
    df["lag_2m"] = grp.shift(2)
    df["lag_3m"] = grp.shift(3)
    df["lag_12m_yoy"] = grp.shift(12)

    df["rolling_mean_3m"] = (df["lag_1m"] + df["lag_2m"] + df["lag_3m"]) / 3.0
    df["rolling_std_3m"] = (
        df[["lag_1m", "lag_2m", "lag_3m"]].std(axis=1).fillna(0.0)
    )
    df["momentum_1m_vs_3m"] = df["lag_1m"] / (df["rolling_mean_3m"] + 1.0)
    df["per_100k_lag_1m"] = df["lag_1m"] / df["population_100k"]

    # Cyclical calendar features
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)
    df["is_school_reopen"] = df["month"].isin([5, 6, 11]).astype(int)

    # Region x Monsoon Season interaction indicators (key domain insight from Super AI S4!)
    df["sw_monsoon_zone"] = (
        (~df["region"].eq("South")) & df["month"].isin([6, 7, 8, 9])
    ).astype(int)
    df["south_gulf_monsoon_zone"] = (
        df["region"].eq("South") & df["month"].isin([10, 11, 12])
    ).astype(int)

    region_dummies = pd.get_dummies(df["region"], prefix="reg", dtype=int)
    df = pd.concat([df, region_dummies], axis=1)

    # Drop initial 12 warm-up months per province where lag_12m_yoy is unavailable
    clean_df = df.dropna(subset=["lag_12m_yoy"]).sort_values(["year", "month", "province_id"]).reset_index(drop=True)

    feature_cols = [
        "population_100k",
        "month",
        "month_sin",
        "month_cos",
        "is_school_reopen",
        "sw_monsoon_zone",
        "south_gulf_monsoon_zone",
        "lag_1m",
        "lag_2m",
        "lag_3m",
        "lag_12m_yoy",
        "rolling_mean_3m",
        "rolling_std_3m",
        "momentum_1m_vs_3m",
        "per_100k_lag_1m",
    ] + list(region_dummies.columns)

    return clean_df, feature_cols
