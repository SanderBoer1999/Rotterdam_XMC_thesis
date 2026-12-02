# -*- coding: utf-8 -*-
"""
Created on Mon Sep 7 16:32:23 2026

@author: sande
"""

import geopandas as gpd
import osmnx as ox


# Use OSMnx cache to avoid unnecessary repeated downloads
ox.settings.use_cache = True


# Load processed study neighborhoods
neighborhood_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\study_neighborhoods.gpkg"

study_neighborhoods = gpd.read_file(
    neighborhood_path,
    layer="study_neighborhoods"
)


# Validate coordinate reference system
assert study_neighborhoods.crs.to_epsg() == 28992


# Create combined target study area
study_area = study_neighborhoods[
    ["geometry"]
].dissolve()


# Create the same 20 km reference area used for I_ref
reference_buffer_distance = 20000  # meters

reference_area = study_area.copy()

reference_area["geometry"] = study_area.geometry.buffer(
    reference_buffer_distance
)

assert reference_area.crs.to_epsg() == 28992


# Convert reference area to WGS84 for OpenStreetMap download
reference_area_wgs84 = reference_area.to_crs(
    epsg=4326
)

reference_polygon = reference_area_wgs84.geometry.iloc[0]


# --------------------------------------------------
# Walking network
# --------------------------------------------------

# Download walking network
walking_graph = ox.graph_from_polygon(
    reference_polygon,
    network_type="walk",
    simplify=True,
    retain_all=True
)


# Project walking network to RD New
walking_graph = ox.project_graph(
    walking_graph,
    to_crs="EPSG:28992"
)


# Validate walking network
assert walking_graph.graph["crs"].to_epsg() == 28992
assert len(walking_graph.nodes) > 0
assert len(walking_graph.edges) > 0


# Save walking network
walking_graph_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\walking_network.graphml"

ox.save_graphml(
    walking_graph,
    filepath=walking_graph_path
)


# --------------------------------------------------
# Cycling network
# --------------------------------------------------

# Download cycling network
cycling_graph = ox.graph_from_polygon(
    reference_polygon,
    network_type="bike",
    simplify=True,
    retain_all=True
)


# Project cycling network to RD New
cycling_graph = ox.project_graph(
    cycling_graph,
    to_crs="EPSG:28992"
)


# Validate cycling network
assert cycling_graph.graph["crs"].to_epsg() == 28992
assert len(cycling_graph.nodes) > 0
assert len(cycling_graph.edges) > 0


# Save cycling network
cycling_graph_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\cycling_network.graphml"

ox.save_graphml(
    cycling_graph,
    filepath=cycling_graph_path
)


print("Walking and cycling networks successfully prepared and saved.")