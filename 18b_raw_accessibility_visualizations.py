# -*- coding: utf-8 -*-
"""
ADDITION TO ACCESSIBILITY VISUALIZATIONS

Run as a STANDALONE script after 17b_raw_accessibility_aggregation.py,
OR paste at the very END of your accessibility-visualizations script and
run ONLY this section in Spyder (select + F9).

Creates:
 - District RAW E2SFCA heatmap (matching original district layout)
 - Four neighborhood RAW E2SFCA heatmaps (matching original layout)
 - Two paired RAW grid-cell maps (Charlois supermarkets; HS primary schools)
 - Refreshes two paired NORMALIZED maps (same original filenames)
 - Refreshes normalized appendix maps for all 21 amenity types
 - Optionally refreshes two existing amenity diversity maps

NOTE ON RAW HEATMAPS: cell annotations and colorbar are displayed as
raw E2SFCA x 1,000 for readability, NOT normalized scores.
This is only a change of units. All raw CSV values remain unmodified.

A SHARED LINEAR RAW COLOR SCALE is used across the raw district and
neighborhood heatmaps. Each paired raw map uses the same raw scale
for walking and cycling for that amenity. Raw scales are NOT fixed 0-1.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ============================================================
# SHARED HEATMAP FORMATTING
# ============================================================

def standardize_heatmap(fig):
    """
    Standardize 21-amenity heatmaps without modifying data.

    Applies consistent:
    - figure dimensions
    - font sizes
    - amenity and category labels
    - alignment and spacing
    - colorbar formatting
    """

    axes = fig.axes

    # Leave maps and other figures unchanged.
    if len(axes) < 4 or not axes[0].images:
        return

    ax = axes[0]
    ax_amenity = axes[1]
    ax_category = axes[2]
    colorbar_ax = axes[3]

    values = ax.images[0].get_array()

    if values.ndim != 2 or values.shape[0] != 21:
        return

    ncols = values.shape[1]

    
    # --------------------------------------------------------
    # COMMON FIGURE DIMENSIONS
    # --------------------------------------------------------

    fig.set_size_inches(10.5, 9.2, forward=True)

    bottom = 0.15 if ncols == 4 else 0.22
    top = 0.85 if ncols >= 8 else 0.87
    height = top - bottom

    # Narrow category column.
    ax_category.set_position(
        [0.030, bottom, 0.120, height]
    )

    # Narrow amenity-type column.
    ax_amenity.set_position(
        [0.158, bottom, 0.180, height]
    )

    # Expand heatmap to use the freed space.
    ax.set_position(
        [0.347, bottom, 0.533, height]
    )

    # Colorbar remains in its original position.
    colorbar_ax.set_position(
        [0.91, bottom + 0.12, 0.02, height - 0.24]
    )


    # --------------------------------------------------------
    # UNIFORM FONTS
    # --------------------------------------------------------

    font_size = 10.5
    header_size = 11

    ax.tick_params(
        axis="x",
        labelsize=font_size,
        length=0
    )

    for item in ax.texts:
        item.set_fontsize(
            header_size
            if item.get_fontweight() == "bold"
            else font_size
        )

    for item in fig.texts:
        item.set_fontsize(12)

    colorbar_ax.tick_params(
        axis="y",
        labelsize=10
    )

    colorbar_ax.yaxis.label.set_fontsize(11)

    # Remove the old amenity/category text.
    # Existing horizontal separator lines are preserved.

    for item in list(ax_amenity.texts):
        item.remove()

    for item in list(ax_category.texts):
        item.remove()

    # --------------------------------------------------------
    # CONSISTENT AMENITY LABELS
    # --------------------------------------------------------

    labels = [
        "Cinema/theater",
        "Community center",
        "Library",
        "Kindergarten",
        "Primary school",
        "Secondary school",
        "Bank/ATM",
        "Hairdresser",
        "Parcel locker",
        "Grocery store",
        "Restaurant",
        "Supermarket",
        "Dentist",
        "General practitioner",
        "Pharmacy",
        "Hospital",
        "Bus/tram/metro stops",
        "Train station",
        "Gym",
        "Park",
        "Playground",
    ]

    for row, label in enumerate(labels):

        ax_amenity.text(
            0.02,
            row,
            label,
            ha="left",
            va="center",
            fontsize=font_size,
        )

    # --------------------------------------------------------
    # CONSISTENT CATEGORY LABELS
    # --------------------------------------------------------

    categories = [
        ("Culture &\nsocial", 3),
        ("Education", 3),
        ("Everyday\nservices", 3),
        ("Food", 3),
        ("Healthcare", 4),
        ("Public\ntransport", 2),
        ("Recreation &\ngreen", 3),
    ]

    start_row = 0

    for label, count in categories:

        midpoint = start_row + (count - 1) / 2

        ax_category.text(
            0.02,
            midpoint,
            label,
            ha="left",
            va="center",
            fontsize=font_size,
            fontweight="bold",
            linespacing=1.0,
        )

        start_row += count

    # --------------------------------------------------------
    # HEADERS
    # --------------------------------------------------------

    ax_category.text(
        0.02,
        1.035,
        "Category",
        transform=ax_category.transAxes,
        ha="left",
        fontsize=header_size,
        fontweight="bold",
    )

    ax_amenity.text(
        0.02,
        1.035,
        "Amenity type",
        transform=ax_amenity.transAxes,
        ha="left",
        fontsize=header_size,
        fontweight="bold",
    )

    # --------------------------------------------------------
    # ACCESSIBILITY COLORBAR TERMINOLOGY
    # --------------------------------------------------------

    current_label = colorbar_ax.get_ylabel()

    if "Raw E2SFCA" in current_label:
        colorbar_ax.set_ylabel(
            current_label.replace(
                "Raw E2SFCA", "Accessibility"
            ),
            fontsize=11,
        )


data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)
output_dir = data_dir / "accessibility_results"
figure_dir = output_dir / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

# If excluded areas are missing from study_neighborhoods.gpkg,
# export their TWO polygons from CBS Wijk- en Buurtkaart 2025 (in QGIS)
# to this location. They must be polygons, not points or grid cells.
excluded_file = data_dir / "excluded_neighborhoods.gpkg"

# Update *all* normalized appendix maps (42 paired district/amenity PDFs)
refresh_appendix_maps = True
# Also correct the two existing Shannon-diversity paired maps if CSVs exist.
refresh_diversity_maps = True

district_names = ["Charlois", "Hillegersberg-Schiebroek"]
district_short_names = {"Charlois": "charlois",
                        "Hillegersberg-Schiebroek": "hs"}

amenity_groups = {
    "Culture & social": ["cinema_theatre", "community_centre", "library"],
    "Education": ["kindergarten", "primary_school", "secondary_school"],
    "Everyday services": ["bank_atm", "hairdresser", "parcel_locker"],
    "Food": ["grocery_store", "restaurant", "supermarket"],
    "Healthcare": ["dentist", "gp", "pharmacy", "hospital"],
    "Public transport": ["pt_access", "train_station"],
    "Recreation & green": ["gym", "park", "playground"],
}
amenity_types = [a for group in amenity_groups.values() for a in group]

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
    "pt_access": "Bus / tram /\nmetro stops",
    "train_station": "Train\nstation",
    "gym": "Gym",
    "park": "Park",
    "playground": "Playground",
}

# ------------------------------------------------------------
# LOAD SCORES: two transport modes, raw and normalized
# ------------------------------------------------------------

mode_data = {}
for mode in ("walking", "cycling"):
    raw_district = pd.read_csv(
        output_dir / f"{mode}_accessibility_district_raw_baseline.csv")
    raw_neighborhood = pd.read_csv(
        output_dir / f"{mode}_accessibility_neighborhood_raw_baseline.csv")
    raw_grid = pd.read_csv(
        output_dir / f"{mode}_accessibility_raw_baseline.csv",
        dtype={"grid_id": str},
    )
    normalized_grid = pd.read_csv(
        output_dir / f"{mode}_accessibility_normalized_baseline.csv",
        dtype={"grid_id": str},
    )
    for df in (raw_district, raw_neighborhood, raw_grid, normalized_grid):
        if not set(amenity_types).issubset(df.columns):
            raise ValueError(f"Missing amenity columns in {mode} scores.")
    mode_data[mode] = {
        "district": raw_district,
        "neighborhood": raw_neighborhood,
        "raw_grid": raw_grid,
        "normalized_grid": normalized_grid,
    }

raw_max = max(
    max(df[amenity_types].to_numpy(dtype=float).max()
        for df in (mode_data[m]["district"], mode_data[m]["neighborhood"]))
    for m in ("walking", "cycling")
)
if not np.isfinite(raw_max) or raw_max <= 0:
    raise ValueError("No positive raw accessibility results.")
# The raw heatmaps use one shared linear scale across both geographic levels.
raw_heatmap_max = raw_max * 1000.0


def annotate_and_label_rows(fig, ax, ax_amenity, ax_category, values,
                            cell_fontsize, label_fontsize,
                            color_max, header_fontsize=12):
    """Reuse original category/amenity columns, separator placement."""
    ax.set_yticks([])
    ax.tick_params(length=0)

    # Each displayed number = raw E2SFCA x 1,000, two decimal places.
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            v = values[r, c]
            ax.text(
                c, r, f"{v:.2f}", ha="center", va="center",
                fontsize=cell_fontsize,
                color="white" if v > color_max * 0.45 else "black",
            )

    ax_amenity.set_xlim(0, 1)
    ax_amenity.axis("off")
    for r, amenity in enumerate(amenity_types):
        ax_amenity.text(
            0.02, r, amenity_display_labels[amenity],
            ha="left", va="center", fontsize=label_fontsize,
            linespacing=1.0,
        )

    ax_category.set_xlim(0, 1)
    ax_category.axis("off")
    first_row = 0
    for category, members in amenity_groups.items():
        last_row = first_row + len(members)
        mid = (first_row + last_row - 1) / 2
        ax_category.text(
            0.02, mid, category_display_labels[category],
            ha="left", va="center", fontsize=label_fontsize,
            fontweight="bold", linespacing=1.0,
        )
        if first_row:
            for a in (ax_category, ax_amenity, ax):
                a.axhline(first_row - 0.5, color="lightgray",
                          linewidth=1.2)
        first_row = last_row

    for a, title in ((ax_category, "Category"),
                     (ax_amenity, "Amenity type")):
        a.text(
            0.03, 1.03, title, transform=a.transAxes,
            ha="left", fontsize=header_fontsize, fontweight="bold",
        )


def save_figure(fig, name, folder=figure_dir):
    standardize_heatmap(fig)
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf")


# ============================================================
# A. DISTRICT-LEVEL RAW HEATMAP — original 8 x 7 size
# ============================================================

walk = mode_data["walking"]["district"].set_index("district")
cycle = mode_data["cycling"]["district"].set_index("district")
values = np.column_stack((
    walk.loc[district_names, amenity_types].to_numpy(dtype=float).T,
    cycle.loc[district_names, amenity_types].to_numpy(dtype=float).T,
)) * 1000.0

fig = plt.figure(figsize=(8, 7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.9, 3.8], wspace=0.02)
ax = fig.add_subplot(gs[0, 2])
ax_amenity = fig.add_subplot(gs[0, 1], sharey=ax)
ax_category = fig.add_subplot(gs[0, 0], sharey=ax)

im = ax.imshow(values, cmap="cividis_r",
               vmin=0, vmax=raw_heatmap_max, aspect="auto")
ax.set_xticks(range(4))
ax.set_xticklabels([
    "Charlois", "Hillegersberg-\nSchiebroek",
    "Charlois", "Hillegersberg-\nSchiebroek",
], fontsize=10)
ax.text(0.5, 1.03, "Walking", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=11, fontweight="bold")
ax.text(2.5, 1.03, "Cycling", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=11, fontweight="bold")
ax.axvline(1.5, color="white", linewidth=4)

annotate_and_label_rows(fig, ax, ax_amenity, ax_category,
                        values, 11, 10, raw_heatmap_max, 12)
fig.subplots_adjust(left=0.04, right=0.87, top=0.91, bottom=0.12)
cax = fig.add_axes([0.89, 0.20, 0.02, 0.63])
cb = fig.colorbar(im, cax=cax)
cb.set_label("Raw E2SFCA score (× 1,000)", fontsize=9)
save_figure(fig, "district_accessibility_raw_heatmap")


# ============================================================
# B. NEIGHBORHOOD RAW HEATMAPS — original 8.6 x 9.2 size
# ============================================================

for district in district_names:
    for mode in ("walking", "cycling"):
        df = mode_data[mode]["neighborhood"]
        df = df.loc[df.district == district].copy()
        neighborhoods = sorted(df.neighborhood.tolist())
        values = df.set_index("neighborhood").loc[
            neighborhoods, amenity_types
        ].to_numpy(dtype=float).T * 1000.0

        fig = plt.figure(figsize=(8.6, 9.2))
        gs = fig.add_gridspec(
            1, 3, width_ratios=[1.2, 1.50, 6.00], wspace=0.02
        )
        ax = fig.add_subplot(gs[0, 2])
        ax_amenity = fig.add_subplot(gs[0, 1], sharey=ax)
        ax_category = fig.add_subplot(gs[0, 0], sharey=ax)
        im = ax.imshow(
            values, cmap="cividis_r", vmin=0,
            vmax=raw_heatmap_max, aspect="auto",
        )
        ax.set_xticks(range(len(neighborhoods)))
        ax.set_xticklabels(
            neighborhoods, rotation=65, ha="right", fontsize=11
        )
        ax.set_title(
            f"{district} — {mode.capitalize()}",
            fontsize=12, fontweight="bold", pad=15,
        )

        annotate_and_label_rows(
            fig, ax, ax_amenity, ax_category, values, 11, 11,
            raw_heatmap_max, 11
        )
        # Same general spacing and right-hand colorbar as original.
        fig.subplots_adjust(
            left=0.035, right=0.885, top=0.91, bottom=0.17
        )
        cax = fig.add_axes([0.91, 0.28, 0.018, 0.45])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Raw E2SFCA score (× 1,000)", fontsize=9)

        short = district_short_names[district]
        save_figure(fig, f"{district.lower().replace('-', '_').replace(' ', '_')}_"
            f"{mode}_accessibility_raw_heatmap")



# ============================================================
# B2. REFRESH EXISTING NORMALIZED HEATMAPS (SAME NAMES/FORMAT)
#     Updates the "bus/tram/metro stops" labels consistently too.
# ============================================================

normalized_mode_data = {}
for mode in ("walking", "cycling"):
    normalized_mode_data[mode] = {
        "district": pd.read_csv(
            output_dir / f"{mode}_accessibility_district_baseline.csv"
        ),
        "neighborhood": pd.read_csv(
            output_dir / f"{mode}_accessibility_neighborhood_baseline.csv"
        ),
    }

walk = normalized_mode_data["walking"]["district"].set_index("district")
cycle = normalized_mode_data["cycling"]["district"].set_index("district")
normalized_values = np.column_stack((
    walk.loc[district_names, amenity_types].to_numpy(dtype=float).T,
    cycle.loc[district_names, amenity_types].to_numpy(dtype=float).T,
))

fig = plt.figure(figsize=(8, 7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.9, 3.8], wspace=0.02)
ax = fig.add_subplot(gs[0, 2])
ax_amenity = fig.add_subplot(gs[0, 1], sharey=ax)
ax_category = fig.add_subplot(gs[0, 0], sharey=ax)

im = ax.imshow(
    normalized_values, cmap="cividis_r", vmin=0, vmax=1, aspect="auto"
)
ax.set_xticks(range(4))
ax.set_xticklabels([
    "Charlois", "Hillegersberg-\nSchiebroek",
    "Charlois", "Hillegersberg-\nSchiebroek",
], fontsize=10)
ax.text(0.5, 1.03, "Walking", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=11, fontweight="bold")
ax.text(2.5, 1.03, "Cycling", transform=ax.get_xaxis_transform(),
        ha="center", fontsize=11, fontweight="bold")
ax.axvline(1.5, color="white", linewidth=4)

annotate_and_label_rows(
    fig, ax, ax_amenity, ax_category,
    normalized_values, 11, 10, 1.0, 12
)
fig.subplots_adjust(left=0.04, right=0.87, top=0.91, bottom=0.12)
cax = fig.add_axes([0.89, 0.20, 0.02, 0.63])
cb = fig.colorbar(im, cax=cax)
cb.set_label("Normalized accessibility score", fontsize=9)
save_figure(fig, "district_accessibility_heatmap")

for district in district_names:
    for mode in ("walking", "cycling"):
        df = normalized_mode_data[mode]["neighborhood"]
        df = df.loc[df.district == district]
        neighborhoods = sorted(df.neighborhood.tolist())
        values = df.set_index("neighborhood").loc[
            neighborhoods, amenity_types
        ].to_numpy(dtype=float).T

        fig = plt.figure(figsize=(8.6, 9.2))
        gs = fig.add_gridspec(
            1, 3, width_ratios=[1.2, 1.50, 6.00], wspace=0.02
        )
        ax = fig.add_subplot(gs[0, 2])
        ax_amenity = fig.add_subplot(gs[0, 1], sharey=ax)
        ax_category = fig.add_subplot(gs[0, 0], sharey=ax)
        im = ax.imshow(
            values, cmap="cividis_r", vmin=0, vmax=1, aspect="auto"
        )
        ax.set_xticks(range(len(neighborhoods)))
        ax.set_xticklabels(
            neighborhoods, rotation=65, ha="right", fontsize=11
        )
        ax.set_title(
            f"{district} — {mode.capitalize()}",
            fontsize=12, fontweight="bold", pad=15,
        )
        annotate_and_label_rows(
            fig, ax, ax_amenity, ax_category, values, 11, 11, 1.0, 11
        )
        fig.subplots_adjust(
            left=0.035, right=0.885, top=0.91, bottom=0.17
        )
        cax = fig.add_axes([0.91, 0.28, 0.018, 0.45])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Normalized accessibility score", fontsize=9)

        base = district.lower().replace("-", "_").replace(" ", "_")
        save_figure(fig, f"{base}_{mode}_accessibility_heatmap")


# ============================================================
# C. LOAD GEOMETRIES & EXCLUDED NEIGHBORHOODS
# ============================================================

target_grid = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
)[["grid_id", "district", "neighborhood", "geometry"]].copy()
target_grid["grid_id"] = target_grid.grid_id.astype(str)
if target_grid.grid_id.duplicated().any():
    raise ValueError("Duplicate grid geometry IDs.")

boundaries = gpd.read_file(data_dir / "study_neighborhoods.gpkg")
if "district" not in boundaries.columns:
    raise ValueError("study_neighborhoods.gpkg must have 'district'.")
if boundaries.crs != target_grid.crs:
    boundaries = boundaries.to_crs(target_grid.crs)

included = boundaries.loc[
    boundaries.district.isin(district_names)
].copy()

# Accept both names typically seen in CBS source.
possible_name_columns = [
    c for c in ("neighborhood", "buurtnaam", "BU_NAAM", "name")
    if c in included.columns
]
excluded = included.iloc[0:0].copy()
if possible_name_columns:
    names = included[possible_name_columns[0]].astype(str)
    excluded = included.loc[
        names.str.contains("zuiderpark|zuidrand", case=False, regex=True)
    ].copy()
    included = included.drop(excluded.index)

if len(excluded) != 2:
    if not excluded_file.exists():
        raise FileNotFoundError(
            "The included neighborhood file does not contain BOTH "
            "Zuiderpark and Charlois Zuidrand. In QGIS, export the two "
            "CBS 2025 neighborhood polygons to:\\n"
            f"{excluded_file}\\n"
            "The output must contain precisely these two polygons. "
            "They will only be used as grey map backgrounds."
        )
    excluded = gpd.read_file(excluded_file)
    if len(excluded) != 2:
        raise ValueError(
            f"{excluded_file} must contain exactly TWO polygons."
        )
    if excluded.crs is None:
        raise ValueError("Excluded polygons need a defined CRS.")
    excluded = excluded.to_crs(target_grid.crs)

if not all(excluded.geometry.geom_type.isin(["Polygon", "MultiPolygon"])):
    raise ValueError("Excluded neighborhoods must be polygon geometries.")
if excluded.geometry.is_empty.any() or excluded.geometry.isna().any():
    raise ValueError("Excluded polygons have empty/missing geometries.")

# Merge all raw and normalized grid scores, keeping original geometry.
grid_scores = {}
for mode in ("walking", "cycling"):
    grid_scores[mode] = {}
    for scale, key in (
        ("raw", "raw_grid"),
        ("normalized", "normalized_grid"),
    ):
        df = mode_data[mode][key]
        gdf = target_grid.merge(
            df, on="grid_id", how="left", validate="one_to_one"
        )
        if gdf[amenity_types].isna().any().any():
            raise ValueError(f"Missing {scale} grid cells for {mode}.")
        grid_scores[mode][scale] = gdf


def render_paired_maps(district, amenity, scale, output_path,
                       legend_title=None):
    """Same 12 x 6 layout as original, common scale for both modes."""
    short = district_short_names[district]
    b = included.loc[included.district == district]
    if b.empty:
        raise ValueError(f"No included boundaries for {district}.")

    walk = grid_scores["walking"][scale].loc[
        grid_scores["walking"][scale].district == district
    ]
    cycle = grid_scores["cycling"][scale].loc[
        grid_scores["cycling"][scale].district == district
    ]

    
    # --------------------------------------------------------
    # ROBUST ACCESSIBILITY COLOR SCALING
    # --------------------------------------------------------

    if scale == "raw":

        multiplier = 1000.0

        # Combine both transport modes and both districts.
        # All four maps of an amenity use one common scale.
        all_values = np.concatenate([
            grid_scores[mode]["raw"][amenity].to_numpy(
                dtype=float
            )
            for mode in ("walking", "cycling")
        ])

        # Exclude zeros and invalid values when determining
        # the upper color limit.
        positive_values = all_values[
            np.isfinite(all_values) & (all_values > 0)
        ]

        if len(positive_values) > 0:

            # Upper 5% receive the maximum color.
            max_value = (
                np.percentile(positive_values, 95)
                * multiplier
            )

        else:
            max_value = 1.0

    else:

        multiplier = 1.0
        max_value = 1.0

    max_value = max(float(max_value), 1e-12)

    # Scores above the maximum receive the darkest blue.
    norm = Normalize(
        vmin=0.0,
        vmax=max_value,
        clip=True,
    )


    # Charlois extent includes two grey but excluded neighborhoods.
    background = (
        pd.concat([b, excluded], ignore_index=True)
        if district == "Charlois" else b
    )
    xmin, ymin, xmax, ymax = gpd.GeoDataFrame(
        background, geometry="geometry", crs=b.crs
    ).total_bounds

    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 5.8), sharex=True, sharey=True
    )

    for ax, data, mode in zip(
        axes, (walk, cycle), ("Walking", "Cycling")
    ):
        if district == "Charlois":
            excluded.plot(
                ax=ax, facecolor="#d8d8d8", edgecolor="black",
                linewidth=0.8, zorder=1,
            )

        colored_data = data.copy()
        colored_data["_display"] = (
            colored_data[amenity].astype(float) * multiplier
        )
        colored_data.plot(
            column="_display", ax=ax, cmap="cividis_r",
            norm=norm, linewidth=0, zorder=2,
        )

        b.boundary.plot(
            ax=ax, color="black", linewidth=0.8, zorder=3
        )
        if district == "Charlois":
            excluded.boundary.plot(
                ax=ax, color="black", linewidth=0.8, zorder=3
            )

        ax.set_title(mode, fontsize=13, fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(xmin - 200, xmax + 200)
        ax.set_ylim(ymin - 200, ymax + 200)

    if amenity == "shannon_diversity":
        figure_title = f"Amenity diversity — {district}"
    elif amenity == "pt_access":
        figure_title = f"Bus/tram/metro stops accessibility — {district}"
    else:
        figure_title = (
            f"{amenity.replace('_', ' ').title()} accessibility — {district}"
        )
    fig.suptitle(figure_title, fontsize=15, fontweight="bold")
    fig.subplots_adjust(
        left=0.02, right=0.88, top=0.88, bottom=0.06, wspace=0.05
    )

    # Visible separation in the whitespace BETWEEN the two panels.
    p0 = axes[0].get_position()
    p1 = axes[1].get_position()
    divider_x = (p0.x1 + p1.x0) / 2.0
    fig.add_artist(Line2D(
        [divider_x, divider_x], [0.12, 0.86],
        transform=fig.transFigure, color="#444444",
        linewidth=1.5, zorder=15,
    ))

    cax = fig.add_axes([0.90, 0.25, 0.018, 0.50])
    sm = plt.cm.ScalarMappable(norm=norm, cmap="cividis_r")
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(
        legend_title or (
            "Accessibility score (× 1,000)"
            if scale == "raw"
            else "Normalized accessibility score"
        ),
        fontsize=12,
    )
    
    # Indicate that the upper color limit represents
    # the 95th percentile, not the maximum observed score.

    if scale == "raw":

        ticks = np.linspace(0, max_value, 6)

        if max_value < 0.1:
            number_format = "{:.3f}"
        elif max_value < 1:
            number_format = "{:.2f}"
        elif max_value < 10:
            number_format = "{:.1f}"
        else:
            number_format = "{:.0f}"

        tick_labels = [
            number_format.format(value)
            for value in ticks
        ]

        tick_labels[-1] = "≥" + tick_labels[-1]

        cb.set_ticks(ticks)
        cb.set_ticklabels(tick_labels)


    cb.ax.tick_params(labelsize=11)

    if district == "Charlois":
        fig.legend(
            handles=[Patch(facecolor="#d8d8d8", edgecolor="black",
                           label="Excluded: Zuiderpark and Charlois Zuidrand")],
            loc="lower center", bbox_to_anchor=(0.44, 0.005),
            frameon=False, fontsize=11,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    # Main and diversity figures: PDF and PNG.
    # Appendix: PDF only, matching the original source script.
    if output_path.parent != figure_dir / "appendix_c":
        fig.savefig(output_path.with_suffix(".png"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path.name}")


# ============================================================
# D. MAIN GRID-CELL MAPS (2 RAW + 2 UPDATED NORMALIZED)
# ============================================================

map_cases = [
    ("Charlois", "supermarket", "charlois_supermarket"),
    ("Hillegersberg-Schiebroek", "primary_school", "hs_primary_school"),
]
for district, amenity, stem in map_cases:
    render_paired_maps(
        district, amenity, "raw",
        figure_dir / f"{stem}_grid_accessibility_raw.pdf",
    )
    # Same filenames as your EXISTING normalized main maps,
    # so your Overleaf includegraphics commands still work.
    render_paired_maps(
        district, amenity, "normalized",
        figure_dir / f"{stem}_grid_accessibility.pdf",
    )


# ============================================================
# E. OPTIONAL: UPDATE ALL 42 NORMALIZED APPENDIX MAPS
# ============================================================

if refresh_appendix_maps:
    appendix_dir = figure_dir / "appendix_c"
    for district in district_names:
        short = district_short_names[district]
        for amenity in amenity_types:
            render_paired_maps(
                district, amenity, "raw",
                appendix_dir / f"{short}_{amenity}_grid_accessibility.pdf",
            )
    print("All 42 appendix figures updated.")


# ============================================================
# F. OPTIONAL: UPDATE BOTH AMENITY-DIVERSITY PAIRED MAPS
# ============================================================

if refresh_diversity_maps:
    diversity_dir = figure_dir / "amenity_diversity"
    walk_shannon_file = output_dir / "walking_shannon_diversity_baseline.csv"
    cycle_shannon_file = output_dir / "cycling_shannon_diversity_baseline.csv"
    if walk_shannon_file.exists() and cycle_shannon_file.exists():
        for mode, source in (
            ("walking", walk_shannon_file),
            ("cycling", cycle_shannon_file),
        ):
            shannon = pd.read_csv(source, dtype={"grid_id": str})
            diversity = target_grid.merge(
                shannon[["grid_id", "shannon_diversity"]],
                on="grid_id", how="left", validate="one_to_one",
            )
            if diversity.shannon_diversity.isna().any():
                raise ValueError(f"Missing {mode} Shannon grid scores.")
            grid_scores[mode]["diversity"] = diversity
        for district in district_names:
            b = included.loc[included.district == district]
            for mode in ("walking", "cycling"):
                # Reuse map renderer; only display a precomputed
                # normalized Shannon score instead of an amenity.
                grid_scores[mode]["normalized"] = (
                    grid_scores[mode]["normalized"].copy()
                )
                grid_scores[mode]["normalized"]["shannon_diversity"] = (
                    grid_scores[mode]["diversity"]["shannon_diversity"]
                )
            render_paired_maps(
                district, "shannon_diversity", "normalized",
                diversity_dir / (
                    f"{district_short_names[district]}_amenity_diversity_maps.pdf"
                ),
                legend_title="Normalized Shannon diversity",
            )
    else:
        print("Shannon grid CSVs not found; diversity maps unchanged.")

print("\nADDITIONAL ACCESSIBILITY FIGURES COMPLETE.")
