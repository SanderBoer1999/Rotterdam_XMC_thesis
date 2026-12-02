# -*- coding: utf-8 -*-
"""
Created on Tue Oct 27 17:09:08 2026

@author: sande
"""


# -*- coding: utf-8 -*-
"""
24_pendrecht_screening.py

Pendrecht neighborhood profile:
Accessibility and equity screening.

Creates one combined figure containing:
1. Population 15MC coverage
2. Population-weighted raw E2SFCA accessibility
3. Within-neighborhood Gini coefficient
4. Accessibility Fairness Index (AFI)

Each indicator shows walking and cycling results
for all 21 amenity types.

Uses SAVED baseline results only.
No network loading or accessibility recalculation.

Run with F5 in Spyder.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# ============================================================
# 1. FILE LOCATIONS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

accessibility_dir = data_dir / "accessibility_results"
coverage_dir = accessibility_dir / "15mc_coverage"
equity_dir = data_dir / "equity_results"

figure_dir = (
    data_dir
    / "policy_scenario_analysis"
    / "figures"
)

figure_dir.mkdir(
    parents=True,
    exist_ok=True
)

district = "Charlois"
neighborhood = "Pendrecht"

modes = ["walking", "cycling"]

SHOW_VALUES = True

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


# ============================================================
# 2. AMENITY TYPES AND CATEGORIES
# ============================================================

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

amenity_types = [
    amenity
    for group in amenity_groups.values()
    for amenity in group
]

assert len(amenity_types) == 21

amenity_labels = {
    "cinema_theatre": "Cinema/theater",
    "community_centre": "Community center",
    "library": "Library",
    "kindergarten": "Kindergarten",
    "primary_school": "Primary school",
    "secondary_school": "Secondary school",
    "bank_atm": "Bank/ATM",
    "hairdresser": "Hairdresser",
    "parcel_locker": "Parcel locker",
    "grocery_store": "Grocery store",
    "restaurant": "Restaurant",
    "supermarket": "Supermarket",
    "dentist": "Dentist",
    "gp": "General practitioner",
    "pharmacy": "Pharmacy",
    "hospital": "Hospital",
    "pt_access": "Bus/tram/metro stops",
    "train_station": "Train station",
    "gym": "Gym",
    "park": "Park",
    "playground": "Playground",
}


# ============================================================
# 3. DATA LOADING AND VALIDATION FUNCTIONS
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required results file is missing:\n{path}"
        )

    return pd.read_csv(path)


def select_neighborhood_row(frame):

    rows = frame.loc[
        (frame["district"] == district)
        & (frame["neighborhood"] == neighborhood)
    ]

    if len(rows) != 1:
        raise ValueError(
            "Expected exactly one neighborhood row, "
            f"found {len(rows)}."
        )

    missing = set(amenity_types) - set(rows.columns)

    if missing:
        raise ValueError(
            f"Missing amenity columns: {sorted(missing)}"
        )

    values = rows.iloc[0][amenity_types]

    return values.to_numpy(dtype=float)


def select_equity_values(
    frame,
    mode,
    column,
    afi_fraction=None,
):

    rows = frame.loc[
        (frame["district"] == district)
        & (frame["neighborhood"] == neighborhood)
        & (frame["mode"] == mode)
    ].copy()

    if afi_fraction is not None:

        rows = rows.loc[
            np.isclose(
                rows["reference_fraction"],
                afi_fraction
            )
        ]

    if rows["amenity_type"].duplicated().any():
        raise ValueError(
            f"Duplicate {column} records for {mode}."
        )

    rows = rows.set_index("amenity_type")

    missing = (
        set(amenity_types)
        - set(rows.index)
    )

    if missing:
        raise ValueError(
            f"Missing {column} amenities: {sorted(missing)}"
        )

    return rows.loc[
        amenity_types, column
    ].to_numpy(dtype=float)


# ============================================================
# 4. LOAD BASELINE EQUITY RESULTS
# ============================================================

within_gini = load_csv(
    equity_dir / "gini_within_neighborhood_raw.csv"
)

neighborhood_afi = load_csv(
    equity_dir / "afi_neighborhood_raw.csv"
)


# ============================================================
# 5. LOAD ALL FOUR MEASURES
# ============================================================

coverage_values = []
accessibility_values = []
gini_values = []
afi_values = []

for mode in modes:

    # 15MC coverage: population-weighted neighborhood result
    coverage = load_csv(
        coverage_dir
        / f"{mode}_15mc_neighborhood_coverage.csv"
    )

    coverage_values.append(
        select_neighborhood_row(coverage)
    )

    # Raw E2SFCA: population-weighted neighborhood result
    accessibility = load_csv(
        accessibility_dir
        / f"{mode}_accessibility_neighborhood_raw_baseline.csv"
    )

    accessibility_values.append(
        select_neighborhood_row(accessibility)
        * 1000.0
    )

    # Within-neighborhood Gini
    gini_values.append(
        select_equity_values(
            within_gini,
            mode,
            "gini"
        )
    )

    # AFI: 100% of study-area mean baseline
    afi_values.append(
        select_equity_values(
            neighborhood_afi,
            mode,
            "afi",
            afi_fraction=1.00,
        )
    )


coverage_values = np.array(coverage_values)
accessibility_values = np.array(accessibility_values)
gini_values = np.array(gini_values)
afi_values = np.array(afi_values)

indicator_values = [
    coverage_values,
    accessibility_values,
    gini_values,
    afi_values,
]

indicator_names = [
    "15MC coverage",
    "E2SFCA accessibility",
    "Within-neighborhood Gini",
    "AFI",
]


# ============================================================
# 6. VALIDATE INDICATORS
# ============================================================

for values, name in zip(
    indicator_values,
    indicator_names
):

    if values.shape != (2, 21):
        raise ValueError(
            f"Unexpected shape for {name}: {values.shape}"
        )

    if name != "Within-neighborhood Gini":

        if not np.isfinite(values).all():
            raise ValueError(
                f"Missing or invalid {name} scores."
            )

    elif np.isinf(values).any():
        raise ValueError("Infinite Gini coefficients.")

    if np.any(values[np.isfinite(values)] < 0):
        raise ValueError(
            f"Negative scores found for {name}."
        )

for values, name in [
    (coverage_values, "Coverage"),
    (gini_values, "Gini"),
    (afi_values, "AFI"),
]:

    finite = values[np.isfinite(values)]

    if np.any(finite > 1 + 1e-9):
        raise ValueError(
            f"{name} values exceed 1."
        )


# ============================================================
# 7. ACCESSIBILITY COLOR-SCALE REFERENCE
# ============================================================

# Match the shared raw accessibility color scale
# used in the Chapter 6 district and neighborhood
# heatmaps, rather than rescaling Pendrecht alone.

raw_max = 0.0

for mode in modes:

    for level in ["district", "neighborhood"]:

        path = (
            accessibility_dir
            / f"{mode}_accessibility_{level}_raw_baseline.csv"
        )

        frame = load_csv(path)

        maximum = frame[
            amenity_types
        ].to_numpy(dtype=float).max()

        raw_max = max(
            raw_max,
            float(maximum)
        )

raw_heatmap_max = raw_max * 1000.0

if raw_heatmap_max <= 0:
    raise ValueError("Invalid raw accessibility scale.")


# ============================================================
# 8. VISUAL SETTINGS
# ============================================================

# Identical color conventions to Chapter 6.
indicator_settings = [
    {
        "name": "15MC coverage",
        "cmap": "cividis_r",
        "vmin": 0.0,
        "vmax": 1.0,
        "legend": "Coverage (0–1)",
    },
    {
        "name": "E2SFCA accessibility",
        "cmap": "cividis_r",
        "vmin": 0.0,
        "vmax": raw_heatmap_max,
        "legend": "Score (× 1,000)",
    },
    {
        "name": "Within-neighborhood Gini",
        "cmap": "cividis",
        "vmin": 0.0,
        "vmax": 1.0,
        "legend": "Gini (0–1)",
    },
    {
        "name": "AFI",
        "cmap": "cividis",
        "vmin": 0.0,
        "vmax": 1.0,
        "legend": "AFI (0–1)",
    },
]


def annotation_color(cmap, norm, value):

    r, g, b, _ = cmap(norm(value))

    luminance = (
        0.2126 * r
        + 0.7152 * g
        + 0.0722 * b
    )

    return (
        "white"
        if luminance < 0.47
        else "black"
    )


# ============================================================
# 9. CREATE COMBINED SCREENING FIGURE
# ============================================================

fig = plt.figure(
    figsize=(19, 8.5),
    facecolor="white",
)

# Horizontal layout:
# 21 amenity columns × 8 indicator/mode rows.

heatmap_left = 0.145
heatmap_width = 0.755

colorbar_left = 0.922
colorbar_width = 0.012

panel_height = 0.11

panel_bottoms = [
    0.730,
    0.565,
    0.400,
    0.235,
]

n_amenities = len(amenity_types)

panels = []

for index, (
    values,
    settings,
    bottom
) in enumerate(zip(
    indicator_values,
    indicator_settings,
    panel_bottoms,
)):

    ax = fig.add_axes([
        heatmap_left,
        bottom,
        heatmap_width,
        panel_height,
    ])

    cmap = plt.get_cmap(
        settings["cmap"]
    ).copy()

    # Undefined Gini values are grey, not zero.
    cmap.set_bad("#d8d8d8")

    norm = Normalize(
        vmin=settings["vmin"],
        vmax=settings["vmax"],
    )

    masked = np.ma.masked_invalid(values)

    im = ax.imshow(
        masked,
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        aspect="auto",
    )

    panels.append(ax)

    # --------------------------------------------------------
    # WALKING / CYCLING LABELS
    # --------------------------------------------------------

    ax.set_yticks([0, 1])

    ax.set_yticklabels(
        ["Walking", "Cycling"],
        fontsize=10.5,
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=9,
    )

    # Indicator label on the left.
    # Indicator label on the left.
    display_name = {
        "15MC coverage": "15MC coverage",
        "E2SFCA accessibility": "E2SFCA\naccessibility",
        "Within-neighborhood Gini": "Within-\nneighborhood\nGini",
        "AFI": "AFI",
    }[settings["name"]]

    fig.text(
        0.012,
        bottom + panel_height / 2,
        display_name,
        fontsize=11.5,
        fontweight="bold",
        va="center",
        ha="left",
        linespacing=1.1,
    )

    # --------------------------------------------------------
    # CELL BORDERS
    # --------------------------------------------------------

    ax.set_xticks(
        np.arange(-0.5, n_amenities, 1),
        minor=True,
    )

    ax.set_yticks(
        [-0.5, 0.5, 1.5],
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=0.65,
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    # --------------------------------------------------------
    # CATEGORY SEPARATORS
    # --------------------------------------------------------

    boundary = 0

    for category, amenities in amenity_groups.items():

        boundary += len(amenities)

        if boundary < n_amenities:

            ax.axvline(
                boundary - 0.5,
                color="#555555",
                linewidth=1.5,
            )

    # --------------------------------------------------------
    # NUMERICAL CELL LABELS
    # --------------------------------------------------------

    if SHOW_VALUES:

        for row in range(2):

            for col in range(n_amenities):

                value = values[row, col]

                if not np.isfinite(value):

                    label = "—"
                    label_color = "black"

                else:

                    label = f"{value:.2f}"

                    label_color = annotation_color(
                        cmap,
                        norm,
                        value,
                    )

                ax.text(
                    col,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8.1,
                    color=label_color,
                )

    # --------------------------------------------------------
    # X AXIS LABELS
    # --------------------------------------------------------

    ax.set_xticks(
        range(n_amenities)
    )

    if index == 3:

        ax.set_xticklabels(
            [
                amenity_labels[a]
                for a in amenity_types
            ],
            rotation=65,
            ha="right",
            rotation_mode="anchor",
            fontsize=9.3,
        )

        ax.tick_params(
            axis="x",
            length=0,
            pad=5,
        )

    else:

        ax.set_xticklabels([])

        ax.tick_params(
            axis="x",
            length=0,
        )

    # --------------------------------------------------------
    # COLORBAR FOR THIS INDICATOR
    # --------------------------------------------------------

    cax = fig.add_axes([
        colorbar_left,
        bottom,
        colorbar_width,
        panel_height,
    ])

    cb = fig.colorbar(
        im,
        cax=cax,
    )

    cb.set_label(
        settings["legend"],
        fontsize=9,
        labelpad=6,
    )

    cb.ax.tick_params(
        labelsize=8,
        length=2,
    )

    if index != 1:

        cb.set_ticks(
            [0, 0.5, 1.0]
        )

    else:

        cb.set_ticks([
            0,
            raw_heatmap_max / 2,
            raw_heatmap_max,
        ])


# ============================================================
# 10. AMENITY CATEGORY HEADERS
# ============================================================

fig.text(
    heatmap_left + heatmap_width / 2,
    0.957,
    "Amenity types",
    ha="center",
    va="center",
    fontsize=13,
    fontweight="bold",
)

category_header_labels = {
    "Culture & social": "Culture & social",
    "Education": "Education",
    "Everyday services": "Everyday services",
    "Food": "Food",
    "Healthcare": "Healthcare",
    "Public transport": "Public transport",
    "Recreation & green": "Recreation & green",
}

start = 0

for category, amenities in amenity_groups.items():

    count = len(amenities)

    midpoint = start + count / 2

    x_position = (
        heatmap_left
        + heatmap_width * midpoint / n_amenities
    )

    fig.text(
        x_position,
        0.895,
        category_header_labels[category],
        ha="center",
        va="center",
        fontsize=9,
        fontweight="medium",
    )

    start += count


# ============================================================
# 11. SAVE FIGURE
# ============================================================

filename = "pendrecht_accessibility_equity_screening"

pdf_file = figure_dir / f"{filename}.pdf"
png_file = figure_dir / f"{filename}.png"

fig.savefig(
    pdf_file,
    bbox_inches="tight",
    pad_inches=0.18,
)

fig.savefig(
    png_file,
    bbox_inches="tight",
    pad_inches=0.18,
    dpi=300,
)

plt.show()

print("\n" + "=" * 60)
print("PENDRECHT SCREENING COMPLETE")
print("=" * 60)

print("PDF:", pdf_file)
print("PNG:", png_file)

print("\nBaseline indicators:")
print("1. 15MC coverage")
print("2. Raw E2SFCA accessibility (x 1,000)")
print("3. Within-neighborhood Gini")
print("4. AFI (100% reference)")

print("\nNo existing results were modified.")
