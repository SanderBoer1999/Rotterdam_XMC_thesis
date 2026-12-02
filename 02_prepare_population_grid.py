# -*- coding: utf-8 -*-
"""
Created on Fri Sep 4 14:13:53 2026

@author: sande
"""

import geopandas as gpd
import pandas as pd


# Load processed study neighborhoods
neighborhood_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\study_neighborhoods.gpkg"

study_neighborhoods = gpd.read_file(
    neighborhood_path,
    layer="study_neighborhoods"
)

# Validate study neighborhood data
assert len(study_neighborhoods) == 13
assert study_neighborhoods.crs.to_epsg() == 28992


# Load CBS 100 x 100 m population grid
grid_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Raw\CBS\cbs_vk100_2025_v1.gpkg"

population_grid = gpd.read_file(
    grid_path,
    layer="cbs_vk100_2025"
)

# Validate coordinate system
assert population_grid.crs.to_epsg() == 28992


# Add a clear grid-cell identifier
population_grid["grid_id"] = population_grid["crs28992res100m"]

# Check that every grid ID is unique
assert population_grid["grid_id"].is_unique


# Create center points for neighborhood assignment
grid_centers = population_grid[
    ["grid_id", "geometry"]
].copy()

grid_centers["geometry"] = grid_centers.geometry.centroid


# Assign grid-cell centers to study neighborhoods
grid_assignment = gpd.sjoin(
    grid_centers,
    study_neighborhoods[
        ["neighborhood", "district", "geometry"]
    ],
    how="inner",
    predicate="within"
)


# Check that all study neighborhoods are represented
expected_neighborhoods = set(
    study_neighborhoods["neighborhood"]
)

assigned_neighborhoods = set(
    grid_assignment["neighborhood"]
)

assert expected_neighborhoods == assigned_neighborhoods


# Check that each grid cell is assigned only once
assert not grid_assignment.index.duplicated().any()


# Extract grid cells within the study neighborhoods
study_grid = population_grid.loc[
    grid_assignment.index
].copy()


# Add neighborhood and district assignments
study_grid = study_grid.join(
    grid_assignment[
        ["neighborhood", "district"]
    ]
)

# Check that all selected cells received an assignment
assert study_grid["neighborhood"].notna().all()
assert study_grid["district"].notna().all()

# Keep grid cells with a published positive population count
target_grid = study_grid[
    study_grid["aantal_inwoners"] > 0
].copy()

# Create a population variable
target_grid["population"] = target_grid["aantal_inwoners"].astype(int)

# Validate target population grid
assert target_grid["grid_id"].is_unique
assert (target_grid["population"] > 0).all()
assert target_grid.crs.to_epsg() == 28992

assert set(target_grid["neighborhood"]) == set(
    study_neighborhoods["neighborhood"]
)

# Export processed target population grid
output_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\target_population_grid.gpkg"

target_grid.to_file(
    output_path,
    layer="target_population_grid",
    driver="GPKG"
)

# Create neighborhood-level summary of target population grid
grid_summary = (
    target_grid
    .groupby(["district", "neighborhood"])
    .agg(
        populated_grid_cells=("grid_id", "nunique"),
        total_grid_population=("population", "sum")
    )
    .reset_index()
)

# Define district order for reporting
district_order = [
    "Charlois",
    "Hillegersberg-Schiebroek"
]

grid_summary["district"] = pd.Categorical(
    grid_summary["district"],
    categories=district_order,
    ordered=True
)

grid_summary = grid_summary.sort_values(
    ["district", "neighborhood"]
).reset_index(drop=True)

# Calculate grid-cell population per neighborhood
grid_population = (
    target_grid
    .groupby(["district", "neighborhood"])["population"]
    .sum()
    .reset_index(name="grid_population")
)

# Extract CBS neighborhood population
cbs_population = study_neighborhoods[
    ["district", "neighborhood", "aantal_inwoners"]
].copy()

cbs_population = cbs_population.rename(
    columns={"aantal_inwoners": "cbs_neighborhood_population"}
)

# Combine grid and CBS population data
population_validation = grid_population.merge(
    cbs_population,
    on=["district", "neighborhood"],
    how="left"
)

# Calculate percentage of CBS population represented by grid cells
population_validation["represented_population_pct"] = (
    population_validation["grid_population"]
    / population_validation["cbs_neighborhood_population"]
    * 100
)

# Define district order
district_order = [
    "Charlois",
    "Hillegersberg-Schiebroek"
]

population_validation["district"] = pd.Categorical(
    population_validation["district"],
    categories=district_order,
    ordered=True
)

population_validation = population_validation.sort_values(
    ["district", "neighborhood"]
).reset_index(drop=True)

print(population_validation.to_string(index=False))
