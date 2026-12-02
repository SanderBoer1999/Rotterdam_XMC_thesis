
# -*- coding: utf-8 -*-
"""
21_15mc_coverage.py

15-minute city coverage per amenity type and transport mode.

Grid-cell coverage: 0 = no amenity reachable; 1 = reachable.
Neighborhood/district coverage: population-weighted share (0-1).

Uses saved RAW E2SFCA results. No network recalculation.
Run the entire script with F5 in Spyder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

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



# ============================================================
# 1. DIRECTORIES AND SETTINGS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

output_dir = data_dir / "accessibility_results"
coverage_dir = output_dir / "15mc_coverage"
figure_dir = output_dir / "figures"

coverage_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)

modes = ["walking", "cycling"]

districts = [
    "Charlois",
    "Hillegersberg-Schiebroek",
]

district_filenames = {
    "Charlois": "charlois",
    "Hillegersberg-Schiebroek": "hillegersberg_schiebroek",
}

amenity_groups = {
    "Culture & social": [
        "cinema_theatre", "community_centre", "library"
    ],
    "Education": [
        "kindergarten", "primary_school", "secondary_school"
    ],
    "Everyday services": [
        "bank_atm", "hairdresser", "parcel_locker"
    ],
    "Food": [
        "grocery_store", "restaurant", "supermarket"
    ],
    "Healthcare": [
        "dentist", "gp", "pharmacy", "hospital"
    ],
    "Public transport": [
        "pt_access", "train_station"
    ],
    "Recreation & green": [
        "gym", "park", "playground"
    ],
}

amenity_types = [
    amenity
    for members in amenity_groups.values()
    for amenity in members
]

category_labels = {
    "Culture & social": "Culture &\nsocial",
    "Education": "Education",
    "Everyday services": "Everyday\nservices",
    "Food": "Food",
    "Healthcare": "Healthcare",
    "Public transport": "Public\ntransport",
    "Recreation & green": "Recreation\n& green",
}

amenity_labels = {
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

# Same color convention as previous accessibility figures.
cmap = "cividis_r"
yellow = plt.get_cmap(cmap)(0.0)
blue = plt.get_cmap(cmap)(1.0)
grey = "#d8d8d8"


def save_figure(fig, filename):
    standardize_heatmap(fig)
    fig.savefig(
        figure_dir / f"{filename}.pdf",
        bbox_inches="tight"
    )
    fig.savefig(
        figure_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Saved figure: {filename}")


# ============================================================
# 2. LOAD TARGET POPULATION
# ============================================================

target = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network"
)

target = target[
    [
        "grid_id",
        "district",
        "neighborhood",
        "population",
        "geometry",
    ]
].copy()

target["grid_id"] = target["grid_id"].astype(str)

if target["grid_id"].duplicated().any():
    raise ValueError("Duplicate target grid IDs.")

if not (target["population"] > 0).all():
    raise ValueError("Target grid must contain positive population.")

print("Target grid cells:", len(target))
print("Target population:", target["population"].sum())


# ============================================================
# 3. CALCULATE BINARY GRID-CELL COVERAGE
# ============================================================

grid_coverage = {}

for mode in modes:

    raw = pd.read_csv(
        output_dir / f"{mode}_accessibility_raw_baseline.csv",
        dtype={"grid_id": str}
    )

    if not set(amenity_types).issubset(raw.columns):
        raise ValueError(
            f"Missing amenity columns in {mode} raw results."
        )

    if raw["grid_id"].duplicated().any():
        raise ValueError(f"Duplicate {mode} raw grid IDs.")

    df = target[
        ["grid_id", "district", "neighborhood", "population"]
    ].merge(
        raw[["grid_id"] + amenity_types],
        on="grid_id",
        how="left",
        validate="one_to_one"
    )

    values = df[amenity_types].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"Missing/nonfinite {mode} raw scores.")

    if (values < 0).any():
        raise ValueError(f"Negative {mode} raw scores.")

    # Verified equivalence:
    # Raw E2SFCA > 0 means >= 1 facility within 15 minutes.
    # Never use normalized accessibility for this calculation.
    df[amenity_types] = (values > 0).astype(int)

    grid_coverage[mode] = df

    df.to_csv(
        coverage_dir / f"{mode}_15mc_grid_coverage.csv",
        index=False
    )

    print(f"{mode.capitalize()} binary coverage calculated.")


# ============================================================
# 4. POPULATION-WEIGHTED AGGREGATION
# ============================================================

def aggregate_coverage(df, group_columns):

    weighted = df[amenity_types].multiply(
        df["population"], axis=0
    )

    weighted[group_columns] = df[group_columns]

    sums = weighted.groupby(
        group_columns, as_index=False
    )[amenity_types].sum()

    populations = df.groupby(
        group_columns, as_index=False
    )["population"].sum()

    result = sums.merge(
        populations,
        on=group_columns,
        validate="one_to_one"
    )

    result[amenity_types] = result[amenity_types].div(
        result["population"], axis=0
    )

    if not result[amenity_types].ge(0).all().all():
        raise ValueError("Negative coverage value.")

    if not result[amenity_types].le(1).all().all():
        raise ValueError("Coverage exceeds 1.")

    return result[
        group_columns + ["population"] + amenity_types
    ]


neighborhood_coverage = {}
district_coverage = {}

for mode in modes:

    neighborhood_coverage[mode] = aggregate_coverage(
        grid_coverage[mode],
        ["district", "neighborhood"]
    )

    district_coverage[mode] = aggregate_coverage(
        grid_coverage[mode],
        ["district"]
    )

    neighborhood_coverage[mode].to_csv(
        coverage_dir / f"{mode}_15mc_neighborhood_coverage.csv",
        index=False
    )

    district_coverage[mode].to_csv(
        coverage_dir / f"{mode}_15mc_district_coverage.csv",
        index=False
    )

print("District and neighborhood coverage calculated.")


# ============================================================
# 5. COMMON HEATMAP FUNCTION
# ============================================================

def plot_heatmap(
    values, xlabels, filename,
    title=None, district_level=False
):

    if district_level:
        figsize = (8, 7)
        widths = [1.5, 1.9, 3.8]
        fontsize = 10
    else:
        figsize = (8.6, 9.2)
        widths = [1.2, 1.5, 6.0]
        fontsize = 11

    fig = plt.figure(figsize=figsize)

    gs = fig.add_gridspec(
        1, 3,
        width_ratios=widths,
        wspace=0.02
    )

    ax = fig.add_subplot(gs[0, 2])
    ax_amenity = fig.add_subplot(gs[0, 1], sharey=ax)
    ax_category = fig.add_subplot(gs[0, 0], sharey=ax)

    im = ax.imshow(
        values,
        cmap=cmap,
        vmin=0,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(len(xlabels)))

    ax.set_xticklabels(
        xlabels,
        rotation=0 if district_level else 65,
        ha="center" if district_level else "right",
        fontsize=fontsize
    )

    ax.set_yticks([])
    ax.tick_params(length=0)

    # Two-decimal coverage annotations.
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):

            value = values[row, col]

            ax.text(
                col, row, f"{value:.2f}",
                ha="center", va="center",
                fontsize=fontsize,
                color="white" if value > 0.48 else "black"
            )

    # Amenity labels.
    ax_amenity.axis("off")
    ax_amenity.set_xlim(0, 1)

    for row, amenity in enumerate(amenity_types):
        ax_amenity.text(
            0.02, row,
            amenity_labels[amenity],
            ha="left", va="center",
            fontsize=fontsize
        )

    # Amenity category labels.
    ax_category.axis("off")
    ax_category.set_xlim(0, 1)

    first_row = 0

    for category, members in amenity_groups.items():

        middle = first_row + (len(members) - 1) / 2

        ax_category.text(
            0.02, middle,
            category_labels[category],
            ha="left", va="center",
            fontsize=fontsize,
            fontweight="bold"
        )

        if first_row > 0:
            for axis in [ax, ax_amenity, ax_category]:
                axis.axhline(
                    first_row - 0.5,
                    color="lightgray",
                    linewidth=1.2
                )

        first_row += len(members)

    for axis, heading in [
        (ax_category, "Category"),
        (ax_amenity, "Amenity type")
    ]:
        axis.text(
            0.03, 1.03,
            heading,
            transform=axis.transAxes,
            ha="left",
            fontsize=11,
            fontweight="bold"
        )

    if district_level:

        ax.axvline(
            1.5,
            color="white",
            linewidth=4
        )

        ax.text(
            0.5, 1.03, "Walking",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=11,
            fontweight="bold"
        )

        ax.text(
            2.5, 1.03, "Cycling",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=11,
            fontweight="bold"
        )

        fig.subplots_adjust(
            left=0.04, right=0.87,
            top=0.91, bottom=0.12
        )

        cax = fig.add_axes(
            [0.89, 0.20, 0.02, 0.63]
        )

    else:

        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=15
        )

        fig.subplots_adjust(
            left=0.035, right=0.885,
            top=0.91, bottom=0.17
        )

        cax = fig.add_axes(
            [0.91, 0.28, 0.018, 0.45]
        )

    cb = fig.colorbar(
        im,
        cax=cax,
        ticks=np.linspace(0, 1, 6)
    )

    cb.set_label(
        "15MC population coverage (0–1)",
        fontsize=10
    )

    save_figure(fig, filename)


# ============================================================
# 6. DISTRICT-LEVEL COVERAGE HEATMAP
# ============================================================

walk = district_coverage["walking"].set_index("district")
cycle = district_coverage["cycling"].set_index("district")

walking_values = walk.loc[
    districts, amenity_types
].to_numpy(dtype=float).T

cycling_values = cycle.loc[
    districts, amenity_types
].to_numpy(dtype=float).T

district_values = np.column_stack(
    [walking_values, cycling_values]
)

plot_heatmap(
    values=district_values,
    xlabels=[
        "Charlois",
        "Hillegersberg-\nSchiebroek",
        "Charlois",
        "Hillegersberg-\nSchiebroek"
    ],
    filename="district_15mc_coverage_heatmap",
    district_level=True
)


# ============================================================
# 7. NEIGHBORHOOD-LEVEL COVERAGE HEATMAPS
# ============================================================

for district in districts:

    for mode in modes:

        df = neighborhood_coverage[mode]

        df = df.loc[
            df["district"] == district
        ].copy()

        neighborhoods = sorted(
            df["neighborhood"].tolist()
        )

        values = (
            df.set_index("neighborhood")
            .loc[neighborhoods, amenity_types]
            .to_numpy(dtype=float)
            .T
        )

        filename = (
            f"{district_filenames[district]}_"
            f"{mode}_15mc_coverage_heatmap"
        )

        plot_heatmap(
            values=values,
            xlabels=neighborhoods,
            filename=filename,
            title=f"{district} — {mode.capitalize()}"
        )


# ============================================================
# 8. PREPARE GRID-CELL MAPS
# ============================================================

boundaries = gpd.read_file(
    data_dir / "study_neighborhoods.gpkg"
)

boundaries = boundaries.to_crs(target.crs)

excluded = gpd.read_file(
    data_dir / "excluded_neighborhoods.gpkg"
)

excluded = excluded.to_crs(target.crs)

if len(excluded) != 2:
    raise ValueError(
        "Expected two excluded neighborhoods: "
        "Zuiderpark and Charlois Zuidrand."
    )

# Prevent accidentally plotting excluded study areas.
name_col = next(
    (
        c for c in ["neighborhood", "buurtnaam"]
        if c in boundaries.columns
    ),
    None
)

if name_col is not None:
    boundaries = boundaries.loc[
        ~boundaries[name_col].astype(str).str.contains(
            "zuiderpark|zuidrand",
            case=False,
            regex=True
        )
    ].copy()

grid_maps = {}

for mode in modes:

    grid_maps[mode] = target[
        ["grid_id", "district", "geometry"]
    ].merge(
        grid_coverage[mode][["grid_id"] + amenity_types],
        on="grid_id",
        how="left",
        validate="one_to_one"
    )


# ============================================================
# 9. BINARY GRID-CELL MAP FUNCTION
# ============================================================

def plot_binary_map(district, amenity, filename):

    district_boundaries = boundaries.loc[
        boundaries["district"] == district
    ].copy()

    if district_boundaries.empty:
        raise ValueError(
            f"No boundaries found for {district}."
        )

    # Include excluded polygons in the Charlois map extent.
    if district == "Charlois":
        extent_geometry = gpd.GeoDataFrame(
            pd.concat(
                [district_boundaries, excluded],
                ignore_index=True
            ),
            geometry="geometry",
            crs=target.crs
        )
    else:
        extent_geometry = district_boundaries

    xmin, ymin, xmax, ymax = extent_geometry.total_bounds

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10.5, 5.8),
        sharex=True,
        sharey=True
    )

    for ax, mode in zip(axes, modes):

        # Grey, excluded Charlois neighborhoods.
        if district == "Charlois":
            excluded.plot(
                ax=ax,
                facecolor=grey,
                edgecolor="black",
                linewidth=0.8,
                zorder=1
            )

        cells = grid_maps[mode]

        cells = cells.loc[
            cells["district"] == district
        ]

        # 0 = no facility reachable.
        inaccessible = cells.loc[
            cells[amenity] == 0
        ]

        if not inaccessible.empty:
            inaccessible.plot(
                ax=ax,
                facecolor=yellow,
                edgecolor="none",
                zorder=2
            )

        # 1 = at least one facility reachable.
        accessible = cells.loc[
            cells[amenity] == 1
        ]

        if not accessible.empty:
            accessible.plot(
                ax=ax,
                facecolor=blue,
                edgecolor="none",
                zorder=2
            )

        district_boundaries.boundary.plot(
            ax=ax,
            color="black",
            linewidth=0.8,
            zorder=3
        )

        if district == "Charlois":
            excluded.boundary.plot(
                ax=ax,
                color="black",
                linewidth=0.8,
                zorder=3
            )

        ax.set_xlim(xmin - 200, xmax + 200)
        ax.set_ylim(ymin - 200, ymax + 200)

        ax.set_aspect("equal")
        ax.axis("off")

        ax.set_title(
            mode.capitalize(),
            fontsize=13,
            fontweight="bold"
        )

    amenity_title = (
        "Primary school"
        if amenity == "primary_school"
        else amenity.replace("_", " ").capitalize()
    )

    fig.suptitle(
        f"{amenity_title} 15MC coverage — {district}",
        fontsize=15,
        fontweight="bold"
    )

    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.88,
        bottom=0.19,
        wspace=0.05
    )

    # Divider between walking and cycling.
    left_position = axes[0].get_position()
    right_position = axes[1].get_position()

    divider_x = (
        left_position.x1 + right_position.x0
    ) / 2

    fig.add_artist(
        Line2D(
            [divider_x, divider_x],
            [0.16, 0.86],
            transform=fig.transFigure,
            color="#444444",
            linewidth=1.5
        )
    )

    legend_items = [
        Patch(
            facecolor=yellow,
            edgecolor="black",
            label="0 — No amenity reachable within 15 min"
        ),
        Patch(
            facecolor=blue,
            edgecolor="black",
            label="1 — At least one amenity reachable within 15 min"
        )
    ]

    if district == "Charlois":
        legend_items.append(
            Patch(
                facecolor=grey,
                edgecolor="black",
                label="Excluded: Zuiderpark and Charlois Zuidrand"
            )
        )

    fig.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=1.5,
        handleheight=1.2,
        columnspacing=1.5,
    )

    save_figure(fig, filename)


# ============================================================
# 10. CREATE TWO ILLUSTRATIVE GRID-CELL FIGURES
# ============================================================

plot_binary_map(
    district="Charlois",
    amenity="supermarket",
    filename="charlois_supermarket_grid_15mc_coverage"
)

plot_binary_map(
    district="Hillegersberg-Schiebroek",
    amenity="primary_school",
    filename="hs_primary_school_grid_15mc_coverage"
)

print()
print("15MC COVERAGE ANALYSIS COMPLETE.")
print("6 CSV files and 7 figures generated.")
print("Existing E2SFCA results were not modified.")
