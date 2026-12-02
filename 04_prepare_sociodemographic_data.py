# -*- coding: utf-8 -*-
"""
Created on Sat Sep  5 18:52:06 2026

@author: sande
"""

import geopandas as gpd
import numpy as np
import pandas as pd

# Load processed target population grid
target_grid_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\target_population_grid.gpkg"

target_grid = gpd.read_file(
    target_grid_path,
    layer="target_population_grid"
)

# Validate target population grid
assert target_grid["grid_id"].is_unique
assert (target_grid["population"] > 0).all()
assert target_grid.crs.to_epsg() == 28992

# Define sociodemographic variables used in the analysis
age_columns = [
    "aantal_inwoners_0_tot_15_jaar",
    "aantal_inwoners_15_tot_25_jaar",
    "aantal_inwoners_25_tot_45_jaar",
    "aantal_inwoners_45_tot_65_jaar",
    "aantal_inwoners_65_jaar_en_ouder"
]

cultural_background_columns = [
    "percentage_geb_nederland_herkomst_nederland",
    "percentage_geb_nederland_herkomst_overig_europa",
    "percentage_geb_nederland_herkomst_buiten_europa",
    "percentage_geb_buiten_nederland_herkomst_europa",
    "percentage_geb_buiten_nederland_herkmst_buiten_europa"
]

woz_column = "gemiddelde_woz_waarde_woning"

# Create cleaned age-group variables
for column in age_columns:
    clean_column = column + "_clean"

    target_grid[clean_column] = target_grid[column].where(
        target_grid[column] >= 0
    )

# Define cleaned age-group variables
age_group_columns = {
    "age_0_15": "aantal_inwoners_0_tot_15_jaar_clean",
    "age_15_25": "aantal_inwoners_15_tot_25_jaar_clean",
    "age_25_45": "aantal_inwoners_25_tot_45_jaar_clean",
    "age_45_65": "aantal_inwoners_45_tot_65_jaar_clean",
    "age_65_plus": "aantal_inwoners_65_jaar_en_ouder_clean"
}

# Clean cultural-background percentage
target_grid["pct_dutch_background"] = target_grid[
    "percentage_geb_nederland_herkomst_nederland"
].where(
    target_grid[
        "percentage_geb_nederland_herkomst_nederland"
    ] >= 0
)
        
# Calculate percentage with another cultural background
target_grid["pct_other_background"] = (
    100 - target_grid["pct_dutch_background"]
)

# Validate cultural-background percentages
assert (
    target_grid["pct_dutch_background"]
    .dropna()
    .between(0, 100)
    .all()
)

assert (
    target_grid["pct_other_background"]
    .dropna()
    .between(0, 100)
    .all()
)

# Estimate population weights for cultural-background groups
target_grid["dutch_background_population"] = (
    target_grid["population"]
    * target_grid["pct_dutch_background"]
    / 100
)

target_grid["other_background_population"] = (
    target_grid["population"]
    * target_grid["pct_other_background"]
    / 100
)

# Define cultural-background group variables
cultural_background_group_columns = {
    "dutch_background": "dutch_background_population",
    "other_background": "other_background_population"
}

# Clean average residential WOZ value
target_grid["woz_value"] = target_grid[
    woz_column
].where(
    target_grid[woz_column] >= 0
)
        
# Select grid cells with valid WOZ values
valid_woz_grid = target_grid[
    target_grid["woz_value"].notna()
].copy()

# Sort grid cells from lowest to highest WOZ value
valid_woz_grid = valid_woz_grid.sort_values(
    "woz_value"
)

# Calculate cumulative population
valid_woz_grid["cumulative_population"] = (
    valid_woz_grid["population"].cumsum()
)

total_valid_woz_population = valid_woz_grid[
    "population"
].sum()

# Find population-weighted tertile thresholds
lower_tertile_population = total_valid_woz_population / 3
upper_tertile_population = (
    2 * total_valid_woz_population / 3
)

lower_woz_threshold = valid_woz_grid.loc[
    valid_woz_grid["cumulative_population"]
    >= lower_tertile_population,
    "woz_value"
].iloc[0]

upper_woz_threshold = valid_woz_grid.loc[
    valid_woz_grid["cumulative_population"]
    >= upper_tertile_population,
    "woz_value"
].iloc[0]

# Classify grid cells into socioeconomic groups
conditions = [
    target_grid["woz_value"] <= lower_woz_threshold,
    (
        target_grid["woz_value"] > lower_woz_threshold
    )
    & (
        target_grid["woz_value"] <= upper_woz_threshold
    ),
    target_grid["woz_value"] > upper_woz_threshold
]

groups = [
    "low_woz",
    "middle_woz",
    "high_woz"
]

target_grid["woz_group"] = np.select(
    conditions,
    groups,
    default=None
)

# Create population weights for socioeconomic groups
target_grid["low_woz_population"] = np.where(
    target_grid["woz_group"] == "low_woz",
    target_grid["population"],
    0
)

target_grid["middle_woz_population"] = np.where(
    target_grid["woz_group"] == "middle_woz",
    target_grid["population"],
    0
)

target_grid["high_woz_population"] = np.where(
    target_grid["woz_group"] == "high_woz",
    target_grid["population"],
    0
)

# Keep missing WOZ cells missing in the socioeconomic weights
missing_woz = target_grid["woz_value"].isna()

target_grid.loc[
    missing_woz,
    [
        "low_woz_population",
        "middle_woz_population",
        "high_woz_population"
    ]
] = np.nan

# Define socioeconomic group variables
socioeconomic_group_columns = {
    "low_woz": "low_woz_population",
    "middle_woz": "middle_woz_population",
    "high_woz": "high_woz_population"
}

# Validate sociodemographic population weights
for column in age_group_columns.values():
    assert (target_grid[column].dropna() >= 0).all()

for column in cultural_background_group_columns.values():
    assert (target_grid[column].dropna() >= 0).all()

for column in socioeconomic_group_columns.values():
    assert (target_grid[column].dropna() >= 0).all()
    
# Export target grid with sociodemographic variables
output_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\target_population_grid_sociodemographic.gpkg"

target_grid.to_file(
    output_path,
    layer="target_population_grid_sociodemographic",
    driver="GPKG"
)

# Define readable labels for sociodemographic variables
sociodemographic_variables = {
    "Age 0–15": "aantal_inwoners_0_tot_15_jaar",
    "Age 15–25": "aantal_inwoners_15_tot_25_jaar",
    "Age 25–45": "aantal_inwoners_25_tot_45_jaar",
    "Age 45–65": "aantal_inwoners_45_tot_65_jaar",
    "Age 65+": "aantal_inwoners_65_jaar_en_ouder",

    "Born NL, Dutch origin":
        "percentage_geb_nederland_herkomst_nederland",
    "Born NL, other European origin":
        "percentage_geb_nederland_herkomst_overig_europa",
    "Born NL, non-European origin":
        "percentage_geb_nederland_herkomst_buiten_europa",
    "Born abroad, European origin":
        "percentage_geb_buiten_nederland_herkomst_europa",
    "Born abroad, non-European origin":
        "percentage_geb_buiten_nederland_herkmst_buiten_europa",

    "Average WOZ value":
        "gemiddelde_woz_waarde_woning"
}
    
# Calculate data coverage for each sociodemographic variable
coverage_rows = []

total_grid_cells = len(target_grid)
total_population = target_grid["population"].sum()

for label, column in sociodemographic_variables.items():

    valid_mask = (
        target_grid[column].notna()
        & (target_grid[column] >= 0)
    )

    valid_cells = valid_mask.sum()
    missing_cells = (~valid_mask).sum()

    grid_coverage = (
        valid_cells
        / total_grid_cells
        * 100
    )

    population_coverage = (
        target_grid.loc[
            valid_mask,
            "population"
        ].sum()
        / total_population
        * 100
    )

    coverage_rows.append({
        "Variable": label,
        "Valid cells": valid_cells,
        "Missing cells": missing_cells,
        "Grid coverage (%)": grid_coverage,
        "Population coverage (%)": population_coverage
    })

coverage_table = pd.DataFrame(
    coverage_rows
)

# Round percentages for presentation
coverage_table[
    "Grid coverage (%)"
] = coverage_table[
    "Grid coverage (%)"
].round(1)

coverage_table[
    "Population coverage (%)"
] = coverage_table[
    "Population coverage (%)"
].round(1)
    
print(
    coverage_table.to_string(
        index=False
    )
)
