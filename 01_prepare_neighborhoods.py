# -*- coding: utf-8 -*-
"""
Created on Thu Sep  3 23:01:22 2026

@author: sande
"""

import geopandas as gpd

path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\wijkenbuurten_2025_v1.gpkg"

# Load CBS neighborhood layer
neighborhoods = gpd.read_file(
    path,
    layer="buurten"
)

# Keep only Rotterdam neighborhoods
rotterdam_neighborhoods = neighborhoods[
    neighborhoods["gemeentenaam"] == "Rotterdam"
].copy()

# Define included neighborhoods
charlois_neighborhoods = [
    "Carnisse",
    "Heijplaat",
    "Oud Charlois",
    "Pendrecht",
    "Tarwewijk",
    "Wielewaal",
    "Zuidplein",
    "Zuidwijk"
]

hs_neighborhoods = [
    "Hillegersberg Noord",
    "Hillegersberg Zuid",
    "Molenlaankwartier",
    "Schiebroek",
    "Terbregge"
]

included_neighborhoods = (
    charlois_neighborhoods
    + hs_neighborhoods
)

# Keep only the 13 neighborhoods included in the study
study_neighborhoods = rotterdam_neighborhoods[
    rotterdam_neighborhoods["buurtnaam"].isin(included_neighborhoods)
].copy()

# Add English analysis columns
study_neighborhoods["neighborhood"] = study_neighborhoods["buurtnaam"]

study_neighborhoods["district"] = study_neighborhoods["neighborhood"].apply(
    lambda name: (
        "Charlois"
        if name in charlois_neighborhoods
        else "Hillegersberg-Schiebroek"
    )
)

# Validate the study area
assert len(study_neighborhoods) == 13

assert set(study_neighborhoods["neighborhood"]) == set(
    included_neighborhoods
)

assert study_neighborhoods.crs.to_epsg() == 28992

output_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\study_neighborhoods.gpkg"

study_neighborhoods.to_file(
    output_path,
    layer="study_neighborhoods",
    driver="GPKG"
)


# ============================================================
# PREPARE EXCLUDED NEIGHBORHOODS FOR VISUALIZATION
# ============================================================

# These neighborhoods belong to Charlois but are excluded
# from the accessibility and equity analyses.

excluded_neighborhood_names = [
    "Zuiderpark",
    "Charlois Zuidrand",
]

# Extract the two polygons from the original CBS dataset.

excluded_neighborhoods = rotterdam_neighborhoods[
    rotterdam_neighborhoods["buurtnaam"].isin(
        excluded_neighborhood_names
    )
].copy()

# Add English analysis columns.

excluded_neighborhoods["neighborhood"] = (
    excluded_neighborhoods["buurtnaam"]
)

excluded_neighborhoods["district"] = "Charlois"

# Validate.

assert len(excluded_neighborhoods) == 2, (
    "Expected exactly two excluded neighborhoods. "
    "Check their names in the original CBS dataset."
)

assert set(excluded_neighborhoods["neighborhood"]) == set(
    excluded_neighborhood_names
)

assert excluded_neighborhoods.crs.to_epsg() == 28992

# Save to a separate GeoPackage.

excluded_output_path = (
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
    r"\excluded_neighborhoods.gpkg"
)

excluded_neighborhoods.to_file(
    excluded_output_path,
    layer="excluded_neighborhoods",
    driver="GPKG",
)

print("\nExcluded neighborhoods saved:")
print(excluded_neighborhoods["neighborhood"].tolist())
print("File:", excluded_output_path)
