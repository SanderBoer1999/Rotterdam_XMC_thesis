
# -*- coding: utf-8 -*-
"""
23b_pendrecht_screening_portrait.py

Pendrecht neighborhood accessibility and equity screening.

21 amenity types x 4 indicators x 2 transport modes.

Uses SAVED baseline results only.
Does not recalculate accessibility or equity.

Run with F5 in Spyder.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# ============================================================
# 1. PATHS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

acc_dir = data_dir / "accessibility_results"
coverage_dir = acc_dir / "15mc_coverage"
equity_dir = data_dir / "equity_results"

figure_dir = (
    data_dir / "policy_scenario_analysis" / "figures"
)

figure_dir.mkdir(parents=True, exist_ok=True)

DISTRICT = "Charlois"
NEIGHBORHOOD = "Pendrecht"
MODES = ["walking", "cycling"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


# ============================================================
# 2. AMENITY TYPES
# ============================================================

groups = {
    "Culture &\nsocial": [
        "cinema_theatre",
        "community_centre",
        "library",
    ],
    "Education": [
        "kindergarten",
        "primary_school",
        "secondary_school",
    ],
    "Everyday\nservices": [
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
    "Public\ntransport": [
        "pt_access",
        "train_station",
    ],
    "Recreation &\ngreen": [
        "gym",
        "park",
        "playground",
    ],
}

amenities = [
    a for members in groups.values() for a in members
]

assert len(amenities) == 21
assert amenities[-1] == "playground"

labels = {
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
# 3. LOAD SAVED RESULTS
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    return pd.read_csv(path)


def get_wide_values(path):

    df = load_csv(path)

    selected = df.loc[
        (df["district"] == DISTRICT)
        & (df["neighborhood"] == NEIGHBORHOOD)
    ]

    if len(selected) != 1:
        raise ValueError(
            f"Expected one Pendrecht row in {path.name}; "
            f"found {len(selected)}."
        )

    missing = set(amenities) - set(selected.columns)

    if missing:
        raise ValueError(
            f"Missing amenity columns: {missing}"
        )

    return selected.iloc[0][amenities].to_numpy(
        dtype=float
    )


def get_equity_values(
    df, mode, column, reference_fraction=None
):

    selected = df.loc[
        (df["district"] == DISTRICT)
        & (df["neighborhood"] == NEIGHBORHOOD)
        & (df["mode"] == mode)
    ].copy()

    if reference_fraction is not None:

        selected = selected.loc[
            np.isclose(
                selected["reference_fraction"],
                reference_fraction,
            )
        ]

    if selected["amenity_type"].duplicated().any():
        raise ValueError(
            f"Duplicate {column} records for {mode}."
        )

    selected = selected.set_index("amenity_type")

    missing = set(amenities) - set(selected.index)

    if missing:
        raise ValueError(
            f"Missing equity values: {missing}"
        )

    return selected.loc[
        amenities, column
    ].to_numpy(dtype=float)


gini_df = load_csv(
    equity_dir / "gini_within_neighborhood_raw.csv"
)

afi_df = load_csv(
    equity_dir / "afi_neighborhood_raw.csv"
)


# ============================================================
# 4. COLLECT FOUR INDICATORS
# ============================================================

coverage = []
accessibility = []
gini = []
afi = []

for mode in MODES:

    coverage.append(
        get_wide_values(
            coverage_dir
            / f"{mode}_15mc_neighborhood_coverage.csv"
        )
    )

    accessibility.append(
        get_wide_values(
            acc_dir
            / f"{mode}_accessibility_neighborhood_raw_baseline.csv"
        ) * 1000.0
    )

    gini.append(
        get_equity_values(
            gini_df, mode, "gini"
        )
    )

    afi.append(
        get_equity_values(
            afi_df,
            mode,
            "afi",
            reference_fraction=1.00,
        )
    )


# 21 rows x 2 columns.
matrices = [
    np.column_stack(values)
    for values in [
        coverage,
        accessibility,
        gini,
        afi,
    ]
]

names = [
    "Coverage",
    "Accessibility",
    "Gini",
    "AFI",
]

for name, values in zip(names, matrices):

    if values.shape != (21, 2):
        raise ValueError(
            f"Incorrect dimensions for {name}."
        )

    if np.isinf(values).any():
        raise ValueError(
            f"Infinite values in {name}."
        )

    if name != "Gini" and not np.isfinite(values).all():
        raise ValueError(
            f"Missing values in {name}."
        )

    valid = values[np.isfinite(values)]

    if (valid < 0).any():
        raise ValueError(
            f"Negative values in {name}."
        )

    if name != "Accessibility":

        if (valid > 1 + 1e-9).any():
            raise ValueError(
                f"{name} values exceed 1."
            )


# ============================================================
# 5. ACCESSIBILITY COLOR SCALE
# ============================================================

# The maximum E2SFCA score within Pendrecht
# becomes the darkest blue on the accessibility scale.
#
# Both walking and cycling use the same maximum.
# Numerical values are NOT normalized or modified.

acc_max = float(np.nanmax(matrices[1]))

if not np.isfinite(acc_max) or acc_max <= 0:
    raise ValueError(
        "Invalid maximum E2SFCA score."
    )

print(
    "Pendrecht E2SFCA color-scale maximum:",
    f"{acc_max:.4f}"
)


# ============================================================
# 6. LAYOUT SETTINGS
# ============================================================

FIG_WIDTH = 7.7
FIG_HEIGHT = 9.8

DATA_BOTTOM = 0.165
DATA_TOP = 0.845
DATA_HEIGHT = DATA_TOP - DATA_BOTTOM

# Left columns are narrower than before,
# reducing unused space before the heatmaps.

CATEGORY_LEFT = 0.018
CATEGORY_WIDTH = 0.115

NAME_LEFT = 0.140
NAME_WIDTH = 0.205

# Heatmaps begin further left and are wider.
# Small gaps are retained between indicators.

PANEL_LEFTS = [
    0.360,
    0.515,
    0.670,
    0.825,
]

PANEL_WIDTH = 0.147

# Four colorbars directly below their heatmaps.

LEGEND_BOTTOM = 0.130
LEGEND_HEIGHT = 0.015

styles = [
    {
        "title": "15MC\ncoverage",
        "cmap": "cividis_r",
        "vmax": 1.0,
    },
    {
        "title": "E2SFCA\nAccessibility\n(× 1,000)",
        "cmap": "cividis_r",
        "vmax": acc_max,
    },
    {
        "title": "Gini",
        "cmap": "cividis",
        "vmax": 1.0,
    },
    {
        "title": "AFI",
        "cmap": "cividis",
        "vmax": 1.0,
    },
]


def get_text_color(cmap, norm, value):

    r, g, b, _ = cmap(norm(value))

    brightness = (
        0.2126 * r
        + 0.7152 * g
        + 0.0722 * b
    )

    return (
        "white"
        if brightness < 0.47
        else "black"
    )


# ============================================================
# 7. CREATE FIGURE
# ============================================================

fig = plt.figure(
    figsize=(FIG_WIDTH, FIG_HEIGHT),
    facecolor="white",
)

# ------------------------------------------------------------
# CATEGORY LABEL AXIS
# ------------------------------------------------------------

ax_category = fig.add_axes([
    CATEGORY_LEFT,
    DATA_BOTTOM,
    CATEGORY_WIDTH,
    DATA_HEIGHT,
])

ax_category.set_xlim(0, 1)
ax_category.set_ylim(20.5, -0.5)
ax_category.axis("off")


# ------------------------------------------------------------
# AMENITY LABEL AXIS
# ------------------------------------------------------------

ax_names = fig.add_axes([
    NAME_LEFT,
    DATA_BOTTOM,
    NAME_WIDTH,
    DATA_HEIGHT,
])

ax_names.set_xlim(0, 1)
ax_names.set_ylim(20.5, -0.5)
ax_names.axis("off")

for row, amenity in enumerate(amenities):

    ax_names.text(
        0.02,
        row,
        labels[amenity],
        ha="left",
        va="center",
        fontsize=9.0,
    )


# ============================================================
# 8. CATEGORIES AND SEPARATORS
# ============================================================

start = 0
boundaries = []

for category, members in groups.items():

    end = start + len(members)

    middle = (start + end - 1) / 2

    ax_category.text(
        0.02,
        middle,
        category,
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        linespacing=1.05,
    )

    if end < 21:
        boundaries.append(end - 0.5)

    start = end

for axis in [ax_category, ax_names]:

    for boundary in boundaries:

        axis.axhline(
            boundary,
            color="#cccccc",
            linewidth=0.7,
        )


# ============================================================
# 9. HEATMAPS
# ============================================================

heatmap_axes = []

for index, (values, style) in enumerate(
    zip(matrices, styles)
):

    left = PANEL_LEFTS[index]

    ax = fig.add_axes([
        left,
        DATA_BOTTOM,
        PANEL_WIDTH,
        DATA_HEIGHT,
    ])

    heatmap_axes.append(ax)

    cmap = plt.get_cmap(
        style["cmap"]
    ).copy()

    # Undefined Gini values are grey.
    cmap.set_bad("#d8d8d8")

    norm = Normalize(
        vmin=0,
        vmax=style["vmax"],
    )

    image = ax.imshow(
        np.ma.masked_invalid(values),
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        aspect="auto",
    )

    # Walking/cycling labels.
    ax.set_xticks([0, 1])

    ax.set_xticklabels(
        ["W", "C"],
        fontsize=9.5,
        fontweight="bold",
    )

    ax.xaxis.tick_top()

    ax.tick_params(
        axis="x",
        length=0,
        pad=5,
    )

    ax.set_yticks([])

    # Cell borders.
    ax.set_xticks(
        [-0.5, 0.5, 1.5],
        minor=True,
    )

    ax.set_yticks(
        np.arange(-0.5, 21.0, 1.0),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=0.7,
    )

    ax.tick_params(
        which="minor",
        left=False,
        bottom=False,
        top=False,
    )

    # Amenity category separators.
    for boundary in boundaries:

        ax.axhline(
            boundary,
            color="#555555",
            linewidth=1.1,
        )

    # Numerical values.
    for row in range(21):

        for col in range(2):

            value = values[row, col]

            if np.isfinite(value):

                label = f"{value:.2f}"

                text_color = get_text_color(
                    cmap,
                    norm,
                    value,
                )

            else:

                label = "—"
                text_color = "black"

            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                fontsize=8.5,
                color=text_color,
            )

    # Fix exactly 21 rows and 2 columns.
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(20.5, -0.5)

    # --------------------------------------------------------
    # INDICATOR TITLE
    # --------------------------------------------------------

    center_x = left + PANEL_WIDTH / 2

    fig.text(
        center_x,
        0.930,
        style["title"],
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        linespacing=1.12,
    )

    # --------------------------------------------------------
    # COLORBAR BELOW THE HEATMAP
    # --------------------------------------------------------

    cax = fig.add_axes([
        left + 0.004,
        LEGEND_BOTTOM,
        PANEL_WIDTH - 0.008,
        LEGEND_HEIGHT,
    ])

    cb = fig.colorbar(
        image,
        cax=cax,
        orientation="horizontal",
    )

    vmax = style["vmax"]

    cb.set_ticks([
        0,
        vmax / 2,
        vmax,
    ])

    if index != 1:

        cb.set_ticklabels([
            "0",
            "0.5",
            "1",
        ])

    else:

        cb.set_ticklabels([
            "0",
            f"{vmax / 2:.2f}",
            f"{vmax:.2f}",
        ])

    cb.ax.tick_params(
        labelsize=7.5,
        length=2,
        pad=3,
    )


# ============================================================
# 10. LABEL COLUMN HEADERS
# ============================================================

fig.text(
    CATEGORY_LEFT,
    0.865,
    "Category",
    ha="left",
    fontsize=9.3,
    fontweight="bold",
)

fig.text(
    NAME_LEFT,
    0.865,
    "Amenity type",
    ha="left",
    fontsize=9.3,
    fontweight="bold",
)


# ============================================================
# 11. CHECK ALIGNMENT
# ============================================================

all_axes = [
    ax_category,
    ax_names,
] + heatmap_axes

assert len(all_axes) == 6
assert len(amenities) == 21

for axis in all_axes:

    bottom, top = axis.get_ylim()

    assert np.isclose(bottom, 20.5)
    assert np.isclose(top, -0.5)


# ============================================================
# 12. SAVE FIGURE
# ============================================================

filename = (
    "pendrecht_accessibility_equity_screening_portrait"
)

pdf_path = figure_dir / f"{filename}.pdf"
png_path = figure_dir / f"{filename}.png"

fig.savefig(
    pdf_path,
    bbox_inches="tight",
    pad_inches=0.08,
)

fig.savefig(
    png_path,
    bbox_inches="tight",
    pad_inches=0.08,
    dpi=300,
)

plt.show()


# ============================================================
# 13. VERIFICATION
# ============================================================

verification = pd.DataFrame({
    "amenity": amenities,
    "coverage_w": matrices[0][:, 0],
    "coverage_c": matrices[0][:, 1],
    "e2sfca_w": matrices[1][:, 0],
    "e2sfca_c": matrices[1][:, 1],
    "gini_w": matrices[2][:, 0],
    "gini_c": matrices[2][:, 1],
    "afi_w": matrices[3][:, 0],
    "afi_c": matrices[3][:, 1],
})

print("\nPENDRECHT SCREENING")
print("=" * 70)

print(
    verification.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}",
    )
)

print("\nAmenities:", len(verification))
print("Last amenity:", verification.iloc[-1]["amenity"])
print("E2SFCA scale maximum:", round(acc_max, 4))

print("\nPDF:", pdf_path)
print("PNG:", png_path)

print("\nComplete. Original results unchanged.")
