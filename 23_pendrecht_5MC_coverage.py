# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 14:18:10 2026

@author: sande
"""


from pathlib import Path
import pandas as pd
import geopandas as gpd

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

grid_dir = (
    data_dir / "accessibility_results"
    / "sensitivity_analysis" / "grid_scores"
)

# Load residential grid cells
grid = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network"
)

grid["grid_id"] = grid["grid_id"].astype(str)

pendrecht = grid.loc[
    (grid["district"] == "Charlois")
    & (grid["neighborhood"] == "Pendrecht"),
    ["grid_id", "population"]
].copy()

# Compare 5MC and 15MC walking coverage
for minutes in [5, 15]:

    scores = pd.read_csv(
        grid_dir / f"walking_xmc_threshold_{minutes}.csv",
        dtype={"grid_id": str}
    )

    merged = pendrecht.merge(
        scores[["grid_id", "supermarket"]],
        on="grid_id",
        how="left",
        validate="one_to_one"
    )

    if merged["supermarket"].isna().any():
        raise ValueError("Missing accessibility scores.")

    covered_population = merged.loc[
        merged["supermarket"] > 0,
        "population"
    ].sum()

    total_population = merged["population"].sum()

    coverage = 100 * covered_population / total_population

    print(f"Pendrecht {minutes}MC supermarket walking coverage: "
          f"{coverage:.2f}%")

print(f"Total population: {total_population:,.0f}")
print(f"Residential grid cells: {len(pendrecht)}")
