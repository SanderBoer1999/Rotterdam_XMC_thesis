# -*- coding: utf-8 -*-
"""
Created on Fri Oct  9 12:45:59 2026

@author: sande
"""

# ============================================================
# 1. IMPORT LIBRARIES AND DEFINE PATHS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

output_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\accessibility_results"
)


# ============================================================
# 2. LOAD DISTRICT-LEVEL ACCESSIBILITY RESULTS
# ============================================================

walking_district = pd.read_csv(
    output_dir / "walking_accessibility_district_baseline.csv"
)

cycling_district = pd.read_csv(
    output_dir / "cycling_accessibility_district_baseline.csv"
)


print("Walking district results:", walking_district.shape)
print("Cycling district results:", cycling_district.shape)

# ============================================================
# 3. DISTRICT-LEVEL ACCESSIBILITY HEATMAP
# ============================================================

# ------------------------------------------------------------
# DEFINE DISTRICTS AND AMENITY CATEGORIES
# ------------------------------------------------------------

districts = [
    "Charlois",
    "Hillegersberg-Schiebroek",
]

amenity_groups = {
    "Culture & social": [
        "cinema_theatre",
        "community_centre",
        "library",
    ],
    "Education": [
        "kindergarten",
        "primary_school",
        "secondary_school",
    ],
    "Everyday services": [
        "bank_atm",
        "hairdresser",
        "parcel_locker",
    ],
    "Food": [
        "grocery_store",
        "restaurant",
        "supermarket",
    ],
    "Healthcare": [
        "dentist",
        "gp",
        "pharmacy",
        "hospital",
    ],
    "Public transport": [
        "pt_access",
        "train_station",
    ],
    "Recreation & green": [
        "gym",
        "park",
        "playground",
    ],
}

category_display_labels = {
    "Culture & social": "Culture &\nsocial",
    "Education": "Education",
    "Everyday services": "Everyday\nservices",
    "Food": "Food",
    "Healthcare": "Healthcare",
    "Public transport": "Public\ntransport",
    "Recreation & green": "Recreation \n& \ngreen",
}

amenity_display_labels = {
    "cinema_theatre": "Cinema /\ntheatre",
    "community_centre": "Community\ncentre",
    "library": "Library",
    "kindergarten": "Kindergarten",
    "primary_school": "Primary\nschool",
    "secondary_school": "Secondary\nschool",
    "bank_atm": "Bank /\nATM",
    "hairdresser": "Hairdresser",
    "parcel_locker": "Parcel\nlocker",
    "grocery_store": "Grocery\nstore",
    "restaurant": "Restaurant",
    "supermarket": "Supermarket",
    "dentist": "Dentist",
    "gp": "General\npractitioner",
    "pharmacy": "Pharmacy",
    "hospital": "Hospital",
    "pt_access": "Public transport\naccess",
    "train_station": "Train\nstation",
    "gym": "Gym",
    "park": "Park",
    "playground": "Playground",
}

# ------------------------------------------------------------
# ORDER AMENITY TYPES BY CATEGORY
# ------------------------------------------------------------

amenity_types = [
    amenity
    for types in amenity_groups.values()
    for amenity in types
]


# ------------------------------------------------------------
# EXTRACT ACCESSIBILITY SCORES
# ------------------------------------------------------------

walking_scores = (
    walking_district
    .set_index("district")
    .loc[districts, amenity_types]
    .to_numpy()
    .T
)

cycling_scores = (
    cycling_district
    .set_index("district")
    .loc[districts, amenity_types]
    .to_numpy()
    .T
)

heatmap_values = np.column_stack(
    [walking_scores, cycling_scores]
)


# ------------------------------------------------------------
# IMPROVE AMENITY LABELS
# ------------------------------------------------------------

amenity_labels = {
    "gp": "General practitioner",
    "pt_access": "Public transport access",
    "bank_atm": "Bank / ATM",
    "cinema_theatre": "Cinema / theatre",
}

labels = [
    amenity_labels.get(
        amenity,
        amenity.replace("_", " ").capitalize()
    )
    for amenity in amenity_types
]


# ------------------------------------------------------------
# CREATE FIGURE WITH THREE COLUMNS
# ------------------------------------------------------------

fig = plt.figure(figsize=(8, 7))

grid = fig.add_gridspec(
    1,
    3,
    width_ratios=[1.5, 1.9, 3.8],
    wspace=0.02,
)

ax = fig.add_subplot(grid[0, 2])

ax_amenity = fig.add_subplot(
    grid[0, 1],
    sharey=ax,
)

ax_category = fig.add_subplot(
    grid[0, 0],
    sharey=ax,
)


# ------------------------------------------------------------
# DRAW HEATMAP
# ------------------------------------------------------------

image = ax.imshow(
    heatmap_values,
    cmap="cividis_r",
    vmin=0,
    vmax=1,
    aspect="auto",
)

ax.set_yticks([])

ax.set_xticks(range(4))

ax.set_xticklabels(
    [
        "Charlois",
        "Hillegersberg-\nSchiebroek",
        "Charlois",
        "Hillegersberg-\nSchiebroek",
    ],
    fontsize=10,
)


# ------------------------------------------------------------
# WALKING AND CYCLING HEADERS
# ------------------------------------------------------------

ax.text(
    0.5,
    1.03,
    "Walking",
    transform=ax.get_xaxis_transform(),
    ha="center",
    fontsize=11,
    fontweight="bold",
)

ax.text(
    2.5,
    1.03,
    "Cycling",
    transform=ax.get_xaxis_transform(),
    ha="center",
    fontsize=11,
    fontweight="bold",
)

ax.axvline(
    1.5,
    color="white",
    linewidth=4,
)


# ------------------------------------------------------------
# DISPLAY SCORES INSIDE HEATMAP
# ------------------------------------------------------------

for row in range(heatmap_values.shape[0]):
    for col in range(heatmap_values.shape[1]):

        value = heatmap_values[row, col]

        ax.text(
            col,
            row,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=11,
            color="white" if value > 0.45 else "black",
        )


# ------------------------------------------------------------
# ADD AMENITY TYPE COLUMN
# ------------------------------------------------------------

ax_amenity.set_xlim(0, 1)
ax_amenity.axis("off")

for row, label in enumerate(labels):

    ax_amenity.text(
        0.03,
        row,
        label,
        ha="left",
        va="center",
        fontsize=10,
    )


# ------------------------------------------------------------
# ADD AMENITY CATEGORY COLUMN
# ------------------------------------------------------------

ax_category.set_xlim(0, 1)
ax_category.axis("off")

start_row = 0

for category, types in amenity_groups.items():

    end_row = start_row + len(types)

    middle_row = (
        start_row + end_row - 1
    ) / 2

    ax_category.text(
        0.05,
        middle_row,
        category_display_labels[category],
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

    # Separate categories with horizontal lines

    if start_row > 0:

        for axis in [
            ax_category,
            ax_amenity,
            ax,
        ]:

            axis.axhline(
                start_row - 0.5,
                color="lightgray",
                linewidth=1.2,
            )

    start_row = end_row


# ------------------------------------------------------------
# ADD COLUMN HEADERS
# ------------------------------------------------------------

ax_category.text(
    0.05,
    1.03,
    "Category",
    transform=ax_category.transAxes,
    ha="left",
    fontsize=12,
    fontweight="bold",
)

ax_amenity.text(
    0.03,
    1.03,
    "Amenity type",
    transform=ax_amenity.transAxes,
    ha="left",
    fontsize=12,
    fontweight="bold",
)


# ------------------------------------------------------------
# COLORBAR AND LAYOUT
# ------------------------------------------------------------

fig.subplots_adjust(
    left=0.04,
    right=0.87,
    top=0.91,
    bottom=0.12,
)

colorbar_axis = fig.add_axes(
    [0.89, 0.20, 0.02, 0.63]
)

colorbar = fig.colorbar(
    image,
    cax=colorbar_axis,
)

colorbar.set_label(
    "Normalized accessibility score",
    fontsize=9,
)

ax.tick_params(length=0)

plt.show()

# ------------------------------------------------------------
# SAVE FIGURE
# ------------------------------------------------------------

figure_dir = output_dir / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(
    figure_dir / "district_accessibility_heatmap.pdf",
    bbox_inches="tight",
)

fig.savefig(
    figure_dir / "district_accessibility_heatmap.png",
    dpi=300,
    bbox_inches="tight",
)

# ============================================================
# 4. NEIGHBORHOOD-LEVEL ACCESSIBILITY HEATMAPS
# ============================================================

# ------------------------------------------------------------
# LOAD NEIGHBORHOOD ACCESSIBILITY RESULTS
# ------------------------------------------------------------

walking_neighborhood = pd.read_csv(
    output_dir / "walking_accessibility_neighborhood_baseline.csv"
)

cycling_neighborhood = pd.read_csv(
    output_dir / "cycling_accessibility_neighborhood_baseline.csv"
)


# ------------------------------------------------------------
# FUNCTION TO CREATE NEIGHBORHOOD HEATMAPS
# ------------------------------------------------------------

def create_neighborhood_heatmap(
    results,
    district,
    mode,
):

    # Select neighborhoods in alphabetical order

    neighborhood_results = (
        results.loc[
            results["district"] == district
        ].copy()
    )

    neighborhoods = sorted(
        neighborhood_results["neighborhood"].tolist()
    )

    # Extract normalized accessibility scores

    heatmap_values = (
        neighborhood_results
        .set_index("neighborhood")
        .loc[neighborhoods, amenity_types]
        .to_numpy()
        .T
    )

    # Create figure

    fig = plt.figure(figsize=(8.6, 9.2))

    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.2, 1.50, 6.00],
        wspace=0.02,
    )

    ax = fig.add_subplot(grid[0, 2])

    ax_amenity = fig.add_subplot(
        grid[0, 1],
        sharey=ax,
    )

    ax_category = fig.add_subplot(
        grid[0, 0],
        sharey=ax,
    )

    # --------------------------------------------------------
    # DRAW HEATMAP
    # --------------------------------------------------------

    image = ax.imshow(
        heatmap_values,
        cmap="cividis_r",
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax.set_yticks([])

    ax.set_xticks(range(len(neighborhoods)))

    ax.set_xticklabels(
        neighborhoods,
        rotation=65,
        ha="right",
        fontsize=11,
    )

    ax.set_title(
        f"{district} — {mode}",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )

    ax.tick_params(length=0)

    # --------------------------------------------------------
    # DISPLAY ACCESSIBILITY SCORES
    # --------------------------------------------------------

    for row in range(heatmap_values.shape[0]):

        for col in range(heatmap_values.shape[1]):

            value = heatmap_values[row, col]

            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                color=(
                    "white"
                    if value > 0.45
                    else "black"
                ),
            )

    # --------------------------------------------------------
    # AMENITY TYPE LABELS
    # --------------------------------------------------------

    ax_amenity.set_xlim(0, 1)
    ax_amenity.axis("off")

    for row, amenity in enumerate(amenity_types):

        ax_amenity.text(
            0.02,
            row,
            amenity_display_labels[amenity],
            ha="left",
            va="center",
            fontsize=11,
            linespacing=1.0,
        )

    # --------------------------------------------------------
    # AMENITY CATEGORY LABELS
    # --------------------------------------------------------

    ax_category.set_xlim(0, 1)
    ax_category.axis("off")

    start_row = 0

    for category, types in amenity_groups.items():

        end_row = start_row + len(types)

        middle_row = (
            start_row + end_row - 1
        ) / 2

        ax_category.text(
            0.02,
            middle_row,
            category_display_labels[category],
            ha="left",
            va="center",
            fontsize=11,
            fontweight="bold",
            linespacing=1.0,
        )

        # Horizontal separators between categories

        if start_row > 0:

            for axis in [
                ax_category,
                ax_amenity,
                ax,
            ]:

                axis.axhline(
                    start_row - 0.5,
                    color="lightgray",
                    linewidth=1.2,
                )

        start_row = end_row

    # --------------------------------------------------------
    # COLUMN HEADINGS
    # --------------------------------------------------------

    ax_category.text(
        0.02,
        1.02,
        "Category",
        transform=ax_category.transAxes,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )

    ax_amenity.text(
        0.02,
        1.02,
        "Amenity type",
        transform=ax_amenity.transAxes,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )

    # --------------------------------------------------------
    # COLORBAR AND FIGURE LAYOUT
    # --------------------------------------------------------

    fig.subplots_adjust(
        left=0.035,
        right=0.885,
        top=0.91,
        bottom=0.17,
    )

    colorbar_axis = fig.add_axes(
        [0.91, 0.28, 0.018, 0.45]
    )

    colorbar = fig.colorbar(
        image,
        cax=colorbar_axis,
    )

    colorbar.set_label(
        "Normalized accessibility score",
        fontsize=9,
    )

    # --------------------------------------------------------
    # SAVE FIGURE
    # --------------------------------------------------------

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        district.lower()
        .replace("-", "_")
        .replace(" ", "_")
        + "_"
        + mode.lower()
        + "_accessibility_heatmap"
    )

    fig.savefig(
        figure_dir / f"{filename}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        figure_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()


# ============================================================
# 5. GENERATE NEIGHBORHOOD HEATMAPS
# ============================================================

create_neighborhood_heatmap(
    walking_neighborhood,
    "Charlois",
    "Walking",
)

create_neighborhood_heatmap(
    cycling_neighborhood,
    "Charlois",
    "Cycling",
)

create_neighborhood_heatmap(
    walking_neighborhood,
    "Hillegersberg-Schiebroek",
    "Walking",
)

create_neighborhood_heatmap(
    cycling_neighborhood,
    "Hillegersberg-Schiebroek",
    "Cycling",
)

# ============================================================
# 6. PREPARE GRID-CELL ACCESSIBILITY RESULTS
# ============================================================

import geopandas as gpd
from shapely.geometry import box


# ------------------------------------------------------------
# LOAD NORMALIZED GRID-CELL ACCESSIBILITY
# ------------------------------------------------------------

walking_grid = pd.read_csv(
    output_dir / "walking_accessibility_normalized_baseline.csv"
)

cycling_grid = pd.read_csv(
    output_dir / "cycling_accessibility_normalized_baseline.csv"
)


# ------------------------------------------------------------
# RECONSTRUCT 100 x 100 M GRID GEOMETRIES
# ------------------------------------------------------------

grid_coordinates = (
    walking_grid["grid_id"]
    .str.extract(r"^E(\d{4})N(\d{4})$")
)

if grid_coordinates.isna().any().any():
    raise ValueError("Invalid grid_id format.")

grid_coordinates = grid_coordinates.astype(int) * 100

grid_geometry = [
    box(x, y, x + 100, y + 100)
    for x, y in zip(
        grid_coordinates[0],
        grid_coordinates[1],
    )
]


# ------------------------------------------------------------
# CREATE GEODATAFRAMES
# ------------------------------------------------------------

grid_cells = gpd.GeoDataFrame(
    walking_grid[["grid_id"]].copy(),
    geometry=grid_geometry,
    crs="EPSG:28992",
)

walking_grid = grid_cells.merge(
    walking_grid,
    on="grid_id",
    validate="one_to_one",
)

cycling_grid = grid_cells.merge(
    cycling_grid,
    on="grid_id",
    validate="one_to_one",
)


# ------------------------------------------------------------
# CHECK RESULTS
# ------------------------------------------------------------

print("Walking grid cells:", len(walking_grid))
print("Cycling grid cells:", len(cycling_grid))
print("Coordinate system:", walking_grid.crs)
print("Walking geometry missing:", walking_grid.geometry.isna().sum())
print("Cycling geometry missing:", cycling_grid.geometry.isna().sum())

# ============================================================
# 7. ADD DISTRICT AND NEIGHBORHOOD INFORMATION
# ============================================================

# Load prepared target population data

target_info = gpd.read_file(
    output_dir.parent / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
)

# Keep only the information needed for visualization

target_info = target_info[
    ["grid_id", "district", "neighborhood"]
].copy()


# Add district and neighborhood to accessibility results

walking_grid = walking_grid.merge(
    target_info,
    on="grid_id",
    how="left",
    validate="one_to_one",
)

cycling_grid = cycling_grid.merge(
    target_info,
    on="grid_id",
    how="left",
    validate="one_to_one",
)


# Check results

print("Walking grid cells:", len(walking_grid))
print("Cycling grid cells:", len(cycling_grid))

print("Districts:", walking_grid["district"].nunique())
print("Neighborhoods:", walking_grid["neighborhood"].nunique())

print(
    "Missing neighborhood labels:",
    walking_grid["neighborhood"].isna().sum()
)

# ============================================================
# TEMPORARY: EXPLORE GRID-CELL ACCESSIBILITY
# ============================================================

fig, ax = plt.subplots(figsize=(8, 9))

# Plot normalized walking accessibility to supermarkets

cycling_grid.plot(
    column="supermarket",
    ax=ax,
    cmap="cividis_r",
    vmin=0,
    vmax=1,
    linewidth=0,
)

# Map appearance

ax.set_title(
    "Supermarket accessibility — Cycling",
    fontsize=13,
    fontweight="bold",
)

ax.set_aspect("equal")
ax.axis("off")

# Colorbar

colorbar_image = plt.cm.ScalarMappable(
    cmap="cividis_r",
    norm=plt.Normalize(vmin=0, vmax=1),
)

colorbar = fig.colorbar(
    colorbar_image,
    ax=ax,
    fraction=0.035,
    pad=0.03,
)

colorbar.set_label(
    "Normalized accessibility score",
    fontsize=10,
)

plt.tight_layout()
plt.show()

print("target" in globals())


# ============================================================
# 8. LOAD NEIGHBORHOOD BOUNDARIES
# ============================================================

neighborhood_boundaries = gpd.read_file(
    output_dir.parent / "study_neighborhoods.gpkg"
)

print("Number of features:", len(neighborhood_boundaries))
print("Columns:", neighborhood_boundaries.columns.tolist())
print("Coordinate system:", neighborhood_boundaries.crs)
print("Geometry types:")
print(neighborhood_boundaries.geometry.geom_type.value_counts())

# ============================================================
# CHARLOIS SUPERMARKET ACCESSIBILITY MAPS
# WITH NEIGHBORHOOD BOUNDARIES
# ============================================================

# Select grid cells in Charlois

charlois_walking = walking_grid[
    walking_grid["district"] == "Charlois"
].copy()

charlois_cycling = cycling_grid[
    cycling_grid["district"] == "Charlois"
].copy()

# Select Charlois neighborhood boundaries

charlois_boundaries = neighborhood_boundaries[
    neighborhood_boundaries["district"] == "Charlois"
].copy()

# ------------------------------------------------------------
# CREATE SIDE-BY-SIDE MAPS
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 6),
    sharex=True,
    sharey=True,
)

for ax, data, mode in zip(
    axes,
    [charlois_walking, charlois_cycling],
    ["Walking", "Cycling"],
):

    # Plot accessibility grid cells

    data.plot(
        column="supermarket",
        ax=ax,
        cmap="cividis_r",
        vmin=0,
        vmax=1,
        linewidth=0,
    )

    # Overlay neighborhood boundaries

    charlois_boundaries.boundary.plot(
        ax=ax,
        color="black",
        linewidth=0.8,
    )

    ax.set_title(
        mode,
        fontsize=13,
        fontweight="bold",
    )

    ax.set_aspect("equal")
    ax.axis("off")

# ------------------------------------------------------------
# USE IDENTICAL MAP EXTENTS
# ------------------------------------------------------------

xmin, ymin, xmax, ymax = charlois_boundaries.total_bounds

padding = 200

for ax in axes:
    ax.set_xlim(xmin - padding, xmax + padding)
    ax.set_ylim(ymin - padding, ymax + padding)

# ------------------------------------------------------------
# COLORBAR AND LAYOUT
# ------------------------------------------------------------

fig.suptitle(
    "Supermarket accessibility — Charlois",
    fontsize=15,
    fontweight="bold",
)

fig.subplots_adjust(
    left=0.02,
    right=0.88,
    top=0.88,
    bottom=0.06,
    wspace=0.05,
)

colorbar_axis = fig.add_axes(
    [0.90, 0.25, 0.018, 0.50]
)

colorbar_image = plt.cm.ScalarMappable(
    cmap="cividis_r",
    norm=plt.Normalize(vmin=0, vmax=1),
)

colorbar = fig.colorbar(
    colorbar_image,
    cax=colorbar_axis,
)

colorbar.set_label(
    "Normalized accessibility score",
    fontsize=10,
)

plt.show()

# ------------------------------------------------------------
# SAVE FIGURE
# ------------------------------------------------------------

fig.savefig(
    figure_dir / "charlois_supermarket_grid_accessibility.pdf",
    bbox_inches="tight",
)

fig.savefig(
    figure_dir / "charlois_supermarket_grid_accessibility.png",
    dpi=300,
    bbox_inches="tight",
)

# ============================================================
# TEMPORARY: HILLEGERSBERG-SCHIEBROEK PRIMARY-SCHOOL
# ACCESSIBILITY MAPS WITH NEIGHBORHOOD BOUNDARIES
# ============================================================

# Select grid cells in Hillegersberg-Schiebroek

hs_walking = walking_grid[
    walking_grid["district"] == "Hillegersberg-Schiebroek"
].copy()

hs_cycling = cycling_grid[
    cycling_grid["district"] == "Hillegersberg-Schiebroek"
].copy()

# Select neighborhood boundaries

hs_boundaries = neighborhood_boundaries[
    neighborhood_boundaries["district"] == "Hillegersberg-Schiebroek"
].copy()

# ------------------------------------------------------------
# CREATE SIDE-BY-SIDE MAPS
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 6),
    sharex=True,
    sharey=True,
)

for ax, data, mode in zip(
    axes,
    [hs_walking, hs_cycling],
    ["Walking", "Cycling"],
):

    # Plot accessibility grid cells

    data.plot(
        column="primary_school",
        ax=ax,
        cmap="cividis_r",
        vmin=0,
        vmax=1,
        linewidth=0,
    )

    # Overlay neighborhood boundaries

    hs_boundaries.boundary.plot(
        ax=ax,
        color="black",
        linewidth=0.8,
    )

    ax.set_title(
        mode,
        fontsize=13,
        fontweight="bold",
    )

    ax.set_aspect("equal")
    ax.axis("off")

# ------------------------------------------------------------
# USE IDENTICAL MAP EXTENTS
# ------------------------------------------------------------

xmin, ymin, xmax, ymax = hs_boundaries.total_bounds

padding = 200

for ax in axes:
    ax.set_xlim(xmin - padding, xmax + padding)
    ax.set_ylim(ymin - padding, ymax + padding)

# ------------------------------------------------------------
# COLORBAR AND LAYOUT
# ------------------------------------------------------------

fig.suptitle(
    "Primary-school accessibility — Hillegersberg-Schiebroek",
    fontsize=15,
    fontweight="bold",
)

fig.subplots_adjust(
    left=0.02,
    right=0.88,
    top=0.88,
    bottom=0.06,
    wspace=0.05,
)

colorbar_axis = fig.add_axes(
    [0.90, 0.25, 0.018, 0.50]
)

colorbar_image = plt.cm.ScalarMappable(
    cmap="cividis_r",
    norm=plt.Normalize(vmin=0, vmax=1),
)

colorbar = fig.colorbar(
    colorbar_image,
    cax=colorbar_axis,
)

colorbar.set_label(
    "Normalized accessibility score",
    fontsize=10,
)

# ------------------------------------------------------------
# SAVE FIGURE
# ------------------------------------------------------------

fig.savefig(
    figure_dir / "hs_primary_school_grid_accessibility.pdf",
    bbox_inches="tight",
)

fig.savefig(
    figure_dir / "hs_primary_school_grid_accessibility.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# ============================================================
# 9. GENERATE GRID-CELL ACCESSIBILITY MAPS FOR APPENDIX C
# ============================================================

# Create output folder

appendix_dir = figure_dir / "appendix_c"
appendix_dir.mkdir(parents=True, exist_ok=True)

# District names and filename abbreviations

districts = [
    ("Charlois", "charlois"),
    ("Hillegersberg-Schiebroek", "hs"),
]

# All 21 amenity types

appendix_amenities = list(amenity_types)

assert len(appendix_amenities) == 21
assert len(set(appendix_amenities)) == 21

# ------------------------------------------------------------
# GENERATE FIGURES
# ------------------------------------------------------------

figure_count = 0

for district, district_short in districts:

    # Select district data

    district_walking = walking_grid[
        walking_grid["district"] == district
    ].copy()

    district_cycling = cycling_grid[
        cycling_grid["district"] == district
    ].copy()

    district_boundaries = neighborhood_boundaries[
        neighborhood_boundaries["district"] == district
    ].copy()

    if (district_walking.empty
        or district_cycling.empty
        or district_boundaries.empty):
        raise ValueError(f"Missing data for {district}")

    # Determine map extent

    xmin, ymin, xmax, ymax = district_boundaries.total_bounds
    padding = 200

    for amenity in appendix_amenities:

        # Create paired figure

        fig, axes = plt.subplots(
            1, 2,
            figsize=(12, 6),
            sharex=True,
            sharey=True,
        )

        for ax, data, mode in zip(
            axes,
            [district_walking, district_cycling],
            ["Walking", "Cycling"],
        ):

            # Plot accessibility scores

            data.plot(
                column=amenity,
                ax=ax,
                cmap="cividis_r",
                vmin=0,
                vmax=1,
                linewidth=0,
            )

            # Overlay neighborhood boundaries

            district_boundaries.boundary.plot(
                ax=ax,
                color="black",
                linewidth=0.8,
            )

            ax.set_title(
                mode,
                fontsize=13,
                fontweight="bold",
            )

            ax.set_aspect("equal")
            ax.axis("off")

            ax.set_xlim(xmin - padding, xmax + padding)
            ax.set_ylim(ymin - padding, ymax + padding)

        # Figure title

        amenity_name = amenity.replace("_", " ").title()

        fig.suptitle(
            f"{amenity_name} accessibility — {district}",
            fontsize=15,
            fontweight="bold",
        )

        # Layout

        fig.subplots_adjust(
            left=0.02,
            right=0.88,
            top=0.88,
            bottom=0.06,
            wspace=0.05,
        )

        # Shared colorbar

        colorbar_axis = fig.add_axes(
            [0.90, 0.25, 0.018, 0.50]
        )

        colorbar_image = plt.cm.ScalarMappable(
            cmap="cividis_r",
            norm=plt.Normalize(vmin=0, vmax=1),
        )

        colorbar = fig.colorbar(
            colorbar_image,
            cax=colorbar_axis,
        )

        colorbar.set_label(
            "Normalized accessibility score",
            fontsize=10,
        )

        # Save PDF

        filename = (
            f"{district_short}_{amenity}"
            "_grid_accessibility.pdf"
        )

        fig.savefig(
            appendix_dir / filename,
            bbox_inches="tight",
        )

        # Close figure to avoid opening 42 windows

        plt.close(fig)

        figure_count += 1

    print(f"Finished: {district}")

print(f"\nTotal paired figures created: {figure_count}")
print(f"Total individual maps: {figure_count * 2}")
print(f"Saved to: {appendix_dir}")


# ============================================================
# 10. GENERATE LATEX FILE FOR APPENDIX C
# ============================================================

latex_lines = []

for amenity in amenity_types:

    amenity_name = amenity.replace("_", " ").title()

    latex_lines.extend([
        r"\begin{figure}[p]",
        r"    \centering",

        f"    \\includegraphics[width=\\textwidth]"
        f"{{figures/appendix_c/charlois_{amenity}_grid_accessibility.pdf}}",

        r"    \vspace{0.4cm}",

        f"    \\includegraphics[width=\\textwidth]"
        f"{{figures/appendix_c/hs_{amenity}_grid_accessibility.pdf}}",

        f"    \\caption{{Grid-cell-level {amenity_name.lower()} "
        f"accessibility in Charlois (top) and Hillegersberg-Schiebroek "
        f"(bottom), for walking and cycling.}}",

        f"    \\label{{fig:appendix_c_{amenity}}}",
        r"\end{figure}",
        r"\clearpage",
        "",
    ])

# Save LaTeX file

latex_file = appendix_dir / "appendix_c_grid_maps.tex"

latex_file.write_text(
    "\n".join(latex_lines),
    encoding="utf-8",
)

print(f"LaTeX file saved: {latex_file}")
print(f"Number of appendix figures: {len(amenity_types)}")


# ============================================================
# 11. AMENITY DIVERSITY VISUALIZATIONS
# ============================================================

# Create output folder

diversity_dir = figure_dir / "amenity_diversity"
diversity_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 11.1 LOAD SAVED SHANNON RESULTS
# ------------------------------------------------------------

walking_shannon_district = pd.read_csv(
    output_dir / "walking_shannon_district_baseline.csv"
)

cycling_shannon_district = pd.read_csv(
    output_dir / "cycling_shannon_district_baseline.csv"
)

walking_shannon_neighborhood = pd.read_csv(
    output_dir / "walking_shannon_neighborhood_baseline.csv"
)

cycling_shannon_neighborhood = pd.read_csv(
    output_dir / "cycling_shannon_neighborhood_baseline.csv"
)

walking_shannon_grid = pd.read_csv(
    output_dir / "walking_shannon_diversity_baseline.csv"
)

cycling_shannon_grid = pd.read_csv(
    output_dir / "cycling_shannon_diversity_baseline.csv"
)

# ------------------------------------------------------------
# 11.2 DISTRICT-LEVEL DIVERSITY
# ------------------------------------------------------------

district_diversity = (
    walking_shannon_district[
        ["district", "shannon_diversity"]
    ]
    .merge(
        cycling_shannon_district[
            ["district", "shannon_diversity"]
        ],
        on="district",
        validate="one_to_one",
        suffixes=("_walking", "_cycling"),
    )
    .sort_values("district")
    .reset_index(drop=True)
)

district_diversity = district_diversity.rename(
    columns={
        "shannon_diversity_walking": "Walking",
        "shannon_diversity_cycling": "Cycling",
    }
)

print("\nDISTRICT-LEVEL AMENITY DIVERSITY")
print(district_diversity.to_string(index=False))

district_diversity.to_csv(
    diversity_dir / "district_amenity_diversity.csv",
    index=False,
)

# Create district table

fig, ax = plt.subplots(figsize=(9, 2.2))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

ax.text(0.03, 0.82, "District", weight="bold", fontsize=12)
ax.text(0.75, 0.82, "Walking", ha="center", weight="bold", fontsize=12)
ax.text(0.92, 0.82, "Cycling", ha="center", weight="bold", fontsize=12)

ax.hlines(0.73, 0.02, 0.98, color="black", linewidth=0.8)

for i, row in district_diversity.iterrows():
    y = 0.57 - i * 0.25

    ax.text(0.03, y, row["district"], fontsize=11, va="center")
    ax.text(0.75, y, f'{row["Walking"]:.3f}',
            fontsize=11, ha="center", va="center")
    ax.text(0.92, y, f'{row["Cycling"]:.3f}',
            fontsize=11, ha="center", va="center")

ax.hlines(0.15, 0.02, 0.98, color="black", linewidth=0.8)

fig.savefig(
    diversity_dir / "district_amenity_diversity.pdf",
    bbox_inches="tight",
)
plt.close(fig)

# ------------------------------------------------------------
# 11.3 NEIGHBORHOOD-LEVEL DIVERSITY
# ------------------------------------------------------------

neighborhood_diversity = (
    walking_shannon_neighborhood[
        ["district", "neighborhood", "shannon_diversity"]
    ]
    .merge(
        cycling_shannon_neighborhood[
            ["district", "neighborhood", "shannon_diversity"]
        ],
        on=["district", "neighborhood"],
        validate="one_to_one",
        suffixes=("_walking", "_cycling"),
    )
    .sort_values(["district", "neighborhood"])
    .reset_index(drop=True)
)

neighborhood_diversity = neighborhood_diversity.rename(
    columns={
        "shannon_diversity_walking": "Walking",
        "shannon_diversity_cycling": "Cycling",
    }
)

print("\nNEIGHBORHOOD-LEVEL AMENITY DIVERSITY")
print(neighborhood_diversity.to_string(index=False))

neighborhood_diversity.to_csv(
    diversity_dir / "neighborhood_amenity_diversity.csv",
    index=False,
)

# Prepare heatmap

values = neighborhood_diversity[
    ["Walking", "Cycling"]
].to_numpy()

labels = [
    ("Charlois — " if district == "Charlois" else "H-S — ")
    + neighborhood
    for district, neighborhood in zip(
        neighborhood_diversity["district"],
        neighborhood_diversity["neighborhood"],
    )
]

fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(
    values,
    cmap="cividis_r",
    vmin=0,
    vmax=1,
    aspect="auto",
)

ax.set_xticks([0, 1])
ax.set_xticklabels(["Walking", "Cycling"], fontsize=11)

ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=10)

ax.xaxis.tick_top()
ax.tick_params(length=0)

# Display numerical scores inside cells

for i in range(len(values)):
    for j in range(2):

        value = values[i, j]

        rgba = plt.get_cmap("cividis_r")(value)
        brightness = (
            0.2126 * rgba[0]
            + 0.7152 * rgba[1]
            + 0.0722 * rgba[2]
        )

        text_color = "white" if brightness < 0.45 else "black"

        ax.text(
            j, i,
            f"{value:.3f}",
            ha="center",
            va="center",
            fontsize=10,
            color=text_color,
        )

# Separate districts visually

charlois_count = (
    neighborhood_diversity["district"] == "Charlois"
).sum()

ax.axhline(
    charlois_count - 0.5,
    color="black",
    linewidth=2,
)

colorbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
colorbar.set_label("Normalized Shannon diversity", fontsize=10)

ax.set_title(
    "Neighborhood-level amenity diversity",
    fontsize=14,
    fontweight="bold",
    pad=35,
)

fig.tight_layout()

fig.savefig(
    diversity_dir / "neighborhood_amenity_diversity_heatmap.pdf",
    bbox_inches="tight",
)

fig.savefig(
    diversity_dir / "neighborhood_amenity_diversity_heatmap.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

# ------------------------------------------------------------
# 11.4 GRID-CELL-LEVEL DIVERSITY
# ------------------------------------------------------------

# Combine saved scores with existing grid geometries

walking_diversity_map = walking_grid[
    ["grid_id", "district", "geometry"]
].merge(
    walking_shannon_grid[
        ["grid_id", "shannon_diversity"]
    ],
    on="grid_id",
    how="left",
    validate="one_to_one",
)

cycling_diversity_map = cycling_grid[
    ["grid_id", "district", "geometry"]
].merge(
    cycling_shannon_grid[
        ["grid_id", "shannon_diversity"]
    ],
    on="grid_id",
    how="left",
    validate="one_to_one",
)

if (
    walking_diversity_map["shannon_diversity"].isna().any()
    or cycling_diversity_map["shannon_diversity"].isna().any()
):
    raise ValueError("Missing grid-cell Shannon diversity scores.")

# Export all grid-cell scores in one CSV

grid_diversity = walking_diversity_map[
    ["grid_id", "district", "shannon_diversity"]
].merge(
    cycling_diversity_map[
        ["grid_id", "shannon_diversity"]
    ],
    on="grid_id",
    validate="one_to_one",
    suffixes=("_walking", "_cycling"),
)

grid_diversity.to_csv(
    diversity_dir / "grid_cell_amenity_diversity.csv",
    index=False,
)

# ------------------------------------------------------------
# CREATE TWO PAIRED MAP FIGURES
# ------------------------------------------------------------

districts = [
    ("Charlois", "charlois"),
    ("Hillegersberg-Schiebroek", "hs"),
]

for district, district_short in districts:

    district_walking = walking_diversity_map[
        walking_diversity_map["district"] == district
    ].copy()

    district_cycling = cycling_diversity_map[
        cycling_diversity_map["district"] == district
    ].copy()

    district_boundaries = neighborhood_boundaries[
        neighborhood_boundaries["district"] == district
    ].copy()

    if (
        district_walking.empty
        or district_cycling.empty
        or district_boundaries.empty
    ):
        raise ValueError(f"Missing spatial data for {district}")

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 6),
        sharex=True,
        sharey=True,
    )

    for ax, data, mode in zip(
        axes,
        [district_walking, district_cycling],
        ["Walking", "Cycling"],
    ):

        data.plot(
            column="shannon_diversity",
            ax=ax,
            cmap="cividis_r",
            vmin=0,
            vmax=1,
            linewidth=0,
        )

        district_boundaries.boundary.plot(
            ax=ax,
            color="black",
            linewidth=0.8,
        )

        ax.set_title(mode, fontsize=13, fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")

    # Identical geographical extent for both maps

    xmin, ymin, xmax, ymax = district_boundaries.total_bounds
    padding = 200

    for ax in axes:
        ax.set_xlim(xmin - padding, xmax + padding)
        ax.set_ylim(ymin - padding, ymax + padding)

    fig.suptitle(
        f"Amenity diversity — {district}",
        fontsize=15,
        fontweight="bold",
    )

    fig.subplots_adjust(
        left=0.02,
        right=0.88,
        top=0.88,
        bottom=0.06,
        wspace=0.05,
    )

    colorbar_axis = fig.add_axes([0.90, 0.25, 0.018, 0.50])

    colorbar_image = plt.cm.ScalarMappable(
        cmap="cividis_r",
        norm=plt.Normalize(vmin=0, vmax=1),
    )

    colorbar = fig.colorbar(
        colorbar_image,
        cax=colorbar_axis,
    )

    colorbar.set_label(
        "Normalized Shannon diversity",
        fontsize=10,
    )

    fig.savefig(
        diversity_dir / f"{district_short}_amenity_diversity_maps.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        diversity_dir / f"{district_short}_amenity_diversity_maps.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved diversity maps: {district}")

print("\nALL AMENITY DIVERSITY VISUALIZATIONS COMPLETE")
print("Output folder:", diversity_dir)
