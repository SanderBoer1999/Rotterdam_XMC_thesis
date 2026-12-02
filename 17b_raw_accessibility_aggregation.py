# -*- coding: utf-8 -*-
"""
ADDITION TO ACCESSIBILITY ANALYSIS: RAW AGGREGATES

Run on its own, OR paste at the very end of your accessibility-analysis
script and run ONLY this section in Spyder (select section + F9).

Reads SAVED grid-cell raw E2SFCA scores. Does NOT load networks,
recalculate E2SFCA, or modify normalized scores.

Creates 4 CSVs under accessibility_results.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)
output_dir = data_dir / "accessibility_results"
output_dir.mkdir(parents=True, exist_ok=True)

target_raw = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
)[["grid_id", "district", "neighborhood", "population"]].copy()

target_raw["grid_id"] = target_raw["grid_id"].astype(str)
if target_raw.grid_id.duplicated().any():
    raise ValueError("Duplicate target grid IDs.")
if target_raw[["district", "neighborhood", "population"]].isna().any().any():
    raise ValueError("Missing target attributes.")
if (target_raw.population <= 0).any():
    raise ValueError("Target population must be positive.")


def population_weighted_raw_aggregate(grid, group_columns, amenities):
    """Weighted mean by district or neighborhood, one column per amenity."""
    weighted = grid[amenities].multiply(grid.population, axis=0)
    for key in group_columns:
        weighted[key] = grid[key]
    totals = weighted.groupby(group_columns, sort=True).sum()
    population = grid.groupby(group_columns, sort=True).population.sum()
    results = totals[amenities].div(population, axis=0)
    results.insert(0, "total_population", population)
    return results.reset_index()


for mode in ("walking", "cycling"):
    raw = pd.read_csv(
        output_dir / f"{mode}_accessibility_raw_baseline.csv",
        dtype={"grid_id": str},
    )
    if raw.grid_id.duplicated().any():
        raise ValueError(f"Duplicate {mode} raw grid IDs.")

    amenities = [c for c in raw.columns if c != "grid_id"]
    if len(amenities) != 21:
        raise ValueError(f"Expected 21 amenities, found {len(amenities)}.")

    grid = target_raw.merge(raw, on="grid_id", how="left",
                            validate="one_to_one")
    values = grid[amenities].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid/missing {mode} raw accessibility values.")

    for level, grouping in (
        ("district", ["district"]),
        ("neighborhood", ["district", "neighborhood"]),
    ):
        result = population_weighted_raw_aggregate(grid, grouping, amenities)
        expected = 2 if level == "district" else 13
        if len(result) != expected:
            raise ValueError(
                f"Expected {expected} {level} rows; found {len(result)}"
            )
        filename = f"{mode}_accessibility_{level}_raw_baseline.csv"
        result.to_csv(output_dir / filename, index=False)
        print(f"Saved {filename}: {len(result)} rows")

print("\nRAW AGGREGATION COMPLETE — normalized results unchanged.")
