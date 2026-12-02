# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 15:57:26 2026

@author: sande
"""


# -*- coding: utf-8 -*-
"""
25_export_pendrecht_supermarkets.py

Export existing supermarkets and the Pendrecht boundary
as separate GeoPackages for QGIS.

Uses the exact supermarket dataset from the
accessibility analysis.

Run with F5 in Spyder.
"""

from pathlib import Path
import geopandas as gpd


# ============================================================
# 1. PATHS
# ============================================================

DATA = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

AMENITIES_FILE = (
    DATA / "amenities" / "processed"
    / "amenities_snapped_to_networks.gpkg"
)

BOUNDARIES_FILE = DATA / "study_neighborhoods.gpkg"

OUTPUT = (
    DATA / "policy_scenario_analysis"
    / "qgis_layers"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:28992"

# Include existing supermarkets just outside Pendrecht.
BUFFER_M = 500


# ============================================================
# 2. LOAD PENDRECHT BOUNDARY
# ============================================================

boundaries = gpd.read_file(
    BOUNDARIES_FILE,
    layer="study_neighborhoods",
)

boundaries = boundaries.to_crs(CRS)

pendrecht = boundaries.loc[
    boundaries["neighborhood"].astype(str).str.strip()
    == "Pendrecht"
].copy()

if len(pendrecht) != 1:
    raise ValueError(
        "Expected exactly one Pendrecht boundary."
    )

boundary_geometry = pendrecht.geometry.iloc[0]
context_geometry = boundary_geometry.buffer(BUFFER_M)


# ============================================================
# 3. LOAD EXISTING SUPERMARKETS
# ============================================================

amenities = gpd.read_file(
    AMENITIES_FILE,
    layer="amenities_snapped",
)

amenities = amenities.to_crs(CRS)

supermarkets = amenities.loc[
    amenities["amenity_type"] == "supermarket"
].copy()

if supermarkets.empty:
    raise ValueError("No supermarkets found.")

if not supermarkets.geometry.geom_type.eq("Point").all():
    raise ValueError("Supermarket geometries must be points.")


# ============================================================
# 4. SELECT PENDRECHT AND SURROUNDINGS
# ============================================================

selected = supermarkets.loc[
    supermarkets.geometry.intersects(context_geometry)
].copy()

if selected.empty:
    raise ValueError(
        "No supermarkets found near Pendrecht."
    )

selected["location"] = "Nearby Pendrecht"

inside = selected.geometry.intersects(boundary_geometry)

selected.loc[
    inside, "location"
] = "Inside Pendrecht"


# ============================================================
# 5. EXPORT QGIS LAYERS
# ============================================================

supermarket_output = (
    OUTPUT / "existing_supermarkets_pendrecht.gpkg"
)

boundary_output = (
    OUTPUT / "pendrecht_boundary.gpkg"
)

selected.to_file(
    supermarket_output,
    layer="existing_supermarkets",
    driver="GPKG",
)

pendrecht[
    ["neighborhood", "geometry"]
].to_file(
    boundary_output,
    layer="pendrecht_boundary",
    driver="GPKG",
)


# ============================================================
# 6. SUMMARY
# ============================================================

print("\nPENDRECHT SUPERMARKET EXPORT")
print("=" * 55)

print(
    "Existing supermarkets inside Pendrecht:",
    int(inside.sum())
)

print(
    "Existing supermarkets nearby:",
    int((~inside).sum())
)

print(
    "\nSupermarket locations:\n"
)

print(
    selected[
        ["amenity_id", "name", "location"]
    ].to_string(index=False)
)

print("\nSaved supermarket layer:", supermarket_output)
print("Saved boundary layer:", boundary_output)
