# -*- coding: utf-8 -*-
"""
Created on Sat Oct  3 15:11:19 2026

@author: sande
"""

from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt

DATA_DIR = Path(r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed")

# Input
STUDY_NEIGHBORHOODS_FILE = DATA_DIR / "study_neighborhoods.gpkg"

# Outputs
TARGET_AREA_FILE = DATA_DIR / "target_study_area.gpkg"
AMENITY_REFERENCE_FILE = DATA_DIR / "amenity_reference_area_10km.gpkg"

# CRS used throughout the spatial analysis
RD_CRS = "EPSG:28992"

# Amenity reference buffer distance
AMENITY_BUFFER_M = 10_000

study_neighborhoods = gpd.read_file(
    STUDY_NEIGHBORHOODS_FILE,
    layer="study_neighborhoods"
)

print("Number of neighborhoods:", len(study_neighborhoods))
print("CRS:", study_neighborhoods.crs)

if study_neighborhoods.crs != RD_CRS:
    study_neighborhoods = study_neighborhoods.to_crs(RD_CRS)

print("CRS used for buffer:", study_neighborhoods.crs)

target_area = study_neighborhoods[["geometry"]].dissolve()

target_area = target_area.reset_index(drop=True)
target_area["area_type"] = "target_study_area"

print("Target geometry type:", target_area.geometry.iloc[0].geom_type)

target_area.to_file(
    TARGET_AREA_FILE,
    layer="target_study_area",
    driver="GPKG"
)

print("Saved:", TARGET_AREA_FILE)

amenity_reference_area = target_area.copy()

amenity_reference_area["geometry"] = (
    amenity_reference_area.geometry.buffer(AMENITY_BUFFER_M)
)

amenity_reference_area["area_type"] = "amenity_reference_area_10km"

amenity_reference_area = amenity_reference_area.dissolve()

amenity_reference_area = amenity_reference_area.reset_index(drop=True)
amenity_reference_area["area_type"] = "amenity_reference_area_10km"

print(
    "Reference-area geometry type:",
    amenity_reference_area.geometry.iloc[0].geom_type
)

amenity_reference_area.to_file(
    AMENITY_REFERENCE_FILE,
    layer="amenity_reference_area_10km",
    driver="GPKG"
)

print("Saved:", AMENITY_REFERENCE_FILE)


fig, ax = plt.subplots(figsize=(10, 10))

amenity_reference_area.plot(
    ax=ax,
    facecolor="none",
    edgecolor="black",
    linewidth=1.5
)

study_neighborhoods.plot(
    ax=ax,
    facecolor="lightgray",
    edgecolor="black",
    linewidth=0.5
)

ax.set_title("10 km Amenity Reference Area")
ax.set_axis_off()

plt.show()