# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 17:52:01 2026

@author: sande
"""


from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

# ============================================================
# 1. LOAD EXISTING DATA
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

output_dir = data_dir / "accessibility_results"

target = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
)[["grid_id", "district", "neighborhood", "population"]]

results = []

# ============================================================
# 2. COMPARE NORMALIZATION METHODS
# ============================================================

for mode in ["walking", "cycling"]:

    raw = pd.read_csv(
        output_dir / f"{mode}_accessibility_raw_baseline.csv"
    )

    grid = target.merge(
        raw,
        on="grid_id",
        how="inner",
        validate="one_to_one",
    )

    amenity_types = [c for c in raw.columns if c != "grid_id"]

    population = grid["population"].to_numpy()

    for amenity in amenity_types:

        scores = grid[amenity].to_numpy(dtype=float)

        minimum = scores.min()
        maximum = scores.max()
        p99 = np.percentile(scores, 99)
        p995 = np.percentile(scores, 99.5)

        # Current min-max normalization
        if maximum > minimum:
            original = (scores - minimum) / (maximum - minimum)
        else:
            original = np.zeros_like(scores)

        # Percentile normalization with upper clipping
        def percentile_normalize(upper):
            if upper <= minimum:
                return np.full_like(scores, np.nan)
            return np.clip(
                (scores - minimum) / (upper - minimum),
                0,
                1,
            )

        normalized_p99 = percentile_normalize(p99)
        normalized_p995 = percentile_normalize(p995)

        # Identify grid cell producing the maximum
        maximum_cell = grid.iloc[np.argmax(scores)]

        # Upper-tail skew relative to P99
        max_vs_p99 = (
            (maximum - minimum) / (p99 - minimum)
            if p99 > minimum else np.nan
        )

        # Weighted percentage below 0.05.
        # Diagnostic only: NOT an AFI sufficiency threshold.
        def percent_low(values):
            if np.isnan(values).any():
                return np.nan
            return np.average(
                values < 0.05,
                weights=population,
            ) * 100

        results.append({
            "mode": mode,
            "amenity_type": amenity,
            "max_district": maximum_cell["district"],
            "max_neighborhood": maximum_cell["neighborhood"],
            "max_grid_id": maximum_cell["grid_id"],
            "max_cell_population": maximum_cell["population"],
            "max_vs_p99": max_vs_p99,
            "raw_zero_pct": np.average(
                scores == 0, weights=population
            ) * 100,
            "low_original_pct": percent_low(original),
            "low_p995_pct": percent_low(normalized_p995),
            "low_p99_pct": percent_low(normalized_p99),
        })

# ============================================================
# 3. DISPLAY AND SAVE RESULTS
# ============================================================

diagnostics = pd.DataFrame(results)

diagnostics.to_csv(
    output_dir / "normalization_diagnostics.csv",
    index=False,
)

walking = diagnostics[
    diagnostics["mode"] == "walking"
].sort_values("max_vs_p99", ascending=False)

columns = [
    "amenity_type",
    "max_neighborhood",
    "max_vs_p99",
    "raw_zero_pct",
    "low_original_pct",
    "low_p995_pct",
    "low_p99_pct",
]

print("\nWALKING NORMALIZATION COMPARISON")
print(walking[columns].round(1).to_string(index=False))

print("\nMEDIAN RESULTS BY TRANSPORT MODE")
print(
    diagnostics.groupby("mode")[
        ["low_original_pct", "low_p995_pct", "low_p99_pct"]
    ].median().round(1).to_string()
)

print("\nDiagnostics complete.")
