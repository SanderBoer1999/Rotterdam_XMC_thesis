# -*- coding: utf-8 -*-
"""
Created on Fri Sep  4 21:46:34 2026

@author: sande
"""

import geopandas as gpd

# Load processed study neighborhoods
neighborhood_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\study_neighborhoods.gpkg"

study_neighborhoods = gpd.read_file(
    neighborhood_path,
    layer="study_neighborhoods"
)

# Validate study neighborhood data
assert len(study_neighborhoods) == 13
assert study_neighborhoods.crs.to_epsg() == 28992

# Create one combined geometry for the complete target study area
study_area = study_neighborhoods[
    ["geometry"]
].dissolve()

# Create 20 km buffer around target study area
reference_buffer_distance = 20000  # meters

reference_area = study_area.copy()
reference_area["geometry"] = study_area.geometry.buffer(
    reference_buffer_distance
)

assert reference_area.crs.to_epsg() == 28992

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

# Keep grid cells with a published positive population count
populated_grid = population_grid[
    population_grid["aantal_inwoners"] > 0
].copy()

# Create a clear population variable
populated_grid["population"] = populated_grid[
    "aantal_inwoners"
].astype(int)

# Create center points for reference-area selection
grid_centers = populated_grid[
    ["grid_id", "geometry"]
].copy()

grid_centers["geometry"] = grid_centers.geometry.centroid

# Select populated grid-cell centers within the reference area
reference_selection = gpd.sjoin(
    grid_centers,
    reference_area[["geometry"]],
    how="inner",
    predicate="within"
)

# Extract the corresponding population grid cells
reference_grid = populated_grid.loc[
    reference_selection.index
].copy()

# Validate reference population grid
assert reference_grid["grid_id"].is_unique
assert (reference_grid["population"] > 0).all()
assert reference_grid.crs.to_epsg() == 28992

# Load processed target population grid
target_grid_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\target_population_grid.gpkg"

target_grid = gpd.read_file(
    target_grid_path,
    layer="target_population_grid"
)

# Validate coordinate system
assert target_grid.crs.to_epsg() == 28992

# Check that all target grid cells are included in the reference population set
assert set(target_grid["grid_id"]).issubset(
    set(reference_grid["grid_id"])
)

# Export processed reference population grid
output_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\reference_population_grid.gpkg"

reference_grid.to_file(
    output_path,
    layer="reference_population_grid",
    driver="GPKG"
)