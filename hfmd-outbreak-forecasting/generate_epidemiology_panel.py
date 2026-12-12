"""
Deterministic Thailand Provincial HFMD Epidemiological Panel Generator
Simulates 77 provinces x 72 months (2019-01 to 2024-12 = 5,544 province-month records)
modeling realistic Hand, Foot, and Mouth Disease (HFMD) transmission dynamics:
  - Distinct regional monsoon phases (Jun-Sep Southwest Monsoon in North/Central/NE/East
    vs Oct-Dec Northeast Monsoon peak in Southern Gulf provinces)
  - School-semester reopening transmission surges (May/Jun and Nov)
  - Provincial population scale & autoregressive outbreak momentum
"""

import math
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REGIONS = [
    ("Central", 22, 1.35, 7.0),    # Peak ~July
    ("Northeast", 20, 1.15, 6.8),  # Peak ~June-July
    ("North", 17, 0.95, 7.2),      # Peak ~July
    ("East", 7, 1.05, 6.9),        # Peak ~June-July
    ("South", 11, 0.90, 10.8),     # Later Gulf monsoon peak ~Oct-Nov!
]


def generate_hfmd_panel(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    provinces = []
    p_idx = 1
    for region_name, count, pop_mult, peak_month in REGIONS:
        for k in range(1, count + 1):
            base_pop_100k = round(float(rng.uniform(3.5, 16.0) * pop_mult), 2)
            if region_name == "Central" and k == 1:
                prov_name = "Bangkok"
                base_pop_100k = 55.0
            else:
                prov_name = f"{region_name}_Prov_{k:02d}"
            provinces.append((p_idx, prov_name, region_name, base_pop_100k, peak_month))
            p_idx += 1

    dates = pd.date_range("2019-01-01", "2024-12-01", freq="MS")
    records = []

    for prov_id, prov_name, region, pop_100k, peak_m in provinces:
        prev_cases = max(8.0, pop_100k * 4.5)
        prov_heterogeneity = rng.uniform(0.85, 1.20)

        for dt in dates:
            m = dt.month
            yr = dt.year

            # Non-linear province-by-month climatic monsoon multiplier
            phase_dist = min(abs(m - peak_m), 12 - abs(m - peak_m))
            monsoon_surge = 1.0 + 1.45 * math.exp(-0.5 * (phase_dist / 1.45) ** 2)

            # School term reopening effect (May-Jun & Nov)
            school_term = 1.28 if m in (6, 7) else (1.14 if m in (5, 8, 11) else 0.84)

            # Secular inter-annual epidemic cycle
            annual_wave = {2019: 1.08, 2020: 0.62, 2021: 0.58, 2022: 1.22, 2023: 1.12, 2024: 1.16}[yr]

            expected_rate = (4.2 * pop_100k * prov_heterogeneity * monsoon_surge * school_term * annual_wave)
            blended_mean = 0.68 * expected_rate + 0.32 * prev_cases
            noisy_cases = int(max(1, round(rng.normal(blended_mean, max(3.0, 0.12 * blended_mean)))))

            records.append(
                {
                    "province_id": prov_id,
                    "province": prov_name,
                    "region": region,
                    "year": yr,
                    "month": m,
                    "year_month": dt.strftime("%Y-%m"),
                    "population_100k": pop_100k,
                    "hfmd_cases": noisy_cases,
                }
            )
            prev_cases = noisy_cases

    df = pd.DataFrame(records).sort_values(["year", "month", "province_id"]).reset_index(drop=True)
    out_csv = os.path.join(BASE_DIR, "data", "thailand_hfmd_provincial_monthly.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[HFMD Data] Generated {len(df):,} province-month records ({df['province_id'].nunique()} provinces, 2019-2024)")
    return df


if __name__ == "__main__":
    generate_hfmd_panel()
