# -*- coding: utf-8 -*-
"""
Created on Mon Sep  7 23:19:27 2026

@author: sande
"""

import geopandas as gpd
import osmnx as ox
from pyproj import CRS

# --------------------------------------------------
# Load population grids
# --------------------------------------------------

target_grid_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\target_population_grid_sociodemographic.gpkg"

reference_grid_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\reference_population_grid.gpkg"

target_grid = gpd.read_file(
    target_grid_path,
    layer="target_population_grid_sociodemographic"
)

reference_grid = gpd.read_file(
    reference_grid_path,
    layer="reference_population_grid"
)

# Validate coordinate reference systems
assert target_grid.crs.to_epsg() == 28992
assert reference_grid.crs.to_epsg() == 28992

# --------------------------------------------------
# Load transport networks
# --------------------------------------------------

walking_graph_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\walking_network.graphml"

cycling_graph_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\cycling_network.graphml"

walking_graph = ox.load_graphml(
    walking_graph_path
)

cycling_graph = ox.load_graphml(
    cycling_graph_path
)

# Restore CRS objects after loading GraphML
walking_graph.graph["crs"] = CRS.from_user_input(
    walking_graph.graph["crs"]
)

cycling_graph.graph["crs"] = CRS.from_user_input(
    cycling_graph.graph["crs"]
)


# Validate network coordinate reference systems
assert walking_graph.graph["crs"].to_epsg() == 28992
assert cycling_graph.graph["crs"].to_epsg() == 28992

# Create target population-cell centroids
target_centroids = target_grid[
    ["grid_id", "geometry"]
].copy()

target_centroids["geometry"] = (
    target_centroids.geometry.centroid
)


# Create reference population-cell centroids
reference_centroids = reference_grid[
    ["grid_id", "geometry"]
].copy()

reference_centroids["geometry"] = (
    reference_centroids.geometry.centroid
)

# Find nearest walking-network node for every target cell
target_walk_nodes, target_walk_distances = (
    ox.distance.nearest_nodes(
        walking_graph,
        X=target_centroids.geometry.x,
        Y=target_centroids.geometry.y,
        return_dist=True
    )
)


# Store nearest node and snapping distance
target_grid["walking_node"] = target_walk_nodes

target_grid["walking_snap_distance_m"] = (
    target_walk_distances
)

# Find nearest cycling-network node for every target cell
target_cycle_nodes, target_cycle_distances = (
    ox.distance.nearest_nodes(
        cycling_graph,
        X=target_centroids.geometry.x,
        Y=target_centroids.geometry.y,
        return_dist=True
    )
)


# Store nearest node and snapping distance
target_grid["cycling_node"] = target_cycle_nodes

target_grid["cycling_snap_distance_m"] = (
    target_cycle_distances
)

# Find nearest walking-network node for every reference cell
reference_walk_nodes, reference_walk_distances = (
    ox.distance.nearest_nodes(
        walking_graph,
        X=reference_centroids.geometry.x,
        Y=reference_centroids.geometry.y,
        return_dist=True
    )
)


# Store nearest node and snapping distance
reference_grid["walking_node"] = reference_walk_nodes

reference_grid["walking_snap_distance_m"] = (
    reference_walk_distances
)

# Find nearest cycling-network node for every reference cell
reference_cycle_nodes, reference_cycle_distances = (
    ox.distance.nearest_nodes(
        cycling_graph,
        X=reference_centroids.geometry.x,
        Y=reference_centroids.geometry.y,
        return_dist=True
    )
)


# Store nearest node and snapping distance
reference_grid["cycling_node"] = reference_cycle_nodes

reference_grid["cycling_snap_distance_m"] = (
    reference_cycle_distances
)

# Validate that every target cell was connected
assert target_grid["walking_node"].notna().all()
assert target_grid["cycling_node"].notna().all()

# Validate that every reference cell was connected
assert reference_grid["walking_node"].notna().all()
assert reference_grid["cycling_node"].notna().all()


# Validate snapping distances
assert (
    target_grid["walking_snap_distance_m"] >= 0
).all()

assert (
    target_grid["cycling_snap_distance_m"] >= 0
).all()

assert (
    reference_grid["walking_snap_distance_m"] >= 0
).all()

assert (
    reference_grid["cycling_snap_distance_m"] >= 0
).all()

# Save target population grid with network connections
target_output_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\target_population_grid_network.gpkg"

target_grid.to_file(
    target_output_path,
    layer="target_population_grid_network",
    driver="GPKG"
)

# Save reference population grid with network connections
reference_output_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\reference_population_grid_network.gpkg"

reference_grid.to_file(
    reference_output_path,
    layer="reference_population_grid_network",
    driver="GPKG"
)

# Reload saved files for validation
saved_target_grid = gpd.read_file(
    target_output_path,
    layer="target_population_grid_network"
)

saved_reference_grid = gpd.read_file(
    reference_output_path,
    layer="reference_population_grid_network"
)


# Validate number of cells
assert len(saved_target_grid) == len(target_grid)
assert len(saved_reference_grid) == len(reference_grid)


# Validate network-node fields
required_network_columns = [
    "walking_node",
    "walking_snap_distance_m",
    "cycling_node",
    "cycling_snap_distance_m"
]

for column in required_network_columns:
    assert column in saved_target_grid.columns
    assert column in saved_reference_grid.columns


print(
    "Target and reference population grids "
    "successfully saved with network connections."
)
        