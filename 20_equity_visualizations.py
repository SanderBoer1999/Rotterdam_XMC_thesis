from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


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
# 1. PATHS AND FIGURE SETTINGS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)
accessibility_dir = data_dir / "accessibility_results"
equity_dir = data_dir / "equity_results"
figure_dir = equity_dir / "visualizations"
figure_dir.mkdir(parents=True, exist_ok=True)

modes = ["walking", "cycling"]
districts = ["Charlois", "Hillegersberg-Schiebroek"]
fractions = [1.00, 0.50]  # 1.00 = PROVISIONAL main; 0.50 = comparison

# The two case-study amenities match the grid-cell accessibility maps.
cases = [
    ("Charlois", "supermarket", "charlois_supermarket"),
    ("Hillegersberg-Schiebroek", "primary_school", "hs_primary_school"),
]

plt.rcParams.update({
    "pdf.fonttype": 42,
    "savefig.dpi": 250,
})

# ============================================================
# 2. LOAD EXISTING OUTPUTS
# ============================================================

within = pd.read_csv(equity_dir / "gini_within_neighborhood_raw.csv")
between = pd.read_csv(equity_dir / "gini_between_neighborhood_raw.csv")
afi_neighborhood = pd.read_csv(equity_dir / "afi_neighborhood_raw.csv")
afi_district = pd.read_csv(equity_dir / "afi_district_raw.csv")
references = pd.read_csv(equity_dir / "afi_reference_thresholds_raw.csv")

target = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
)[["grid_id", "district", "neighborhood", "population", "geometry"]].copy()
target["grid_id"] = target["grid_id"].astype("string")

boundaries = gpd.read_file(data_dir / "study_neighborhoods.gpkg")
if boundaries.crs != target.crs:
    boundaries = boundaries.to_crs(target.crs)

raw = {}
for mode in modes:
    scores = pd.read_csv(
        accessibility_dir / f"{mode}_accessibility_raw_baseline.csv",
        dtype={"grid_id": "string"},
    )
    if scores["grid_id"].duplicated().any():
        raise ValueError(f"Duplicate raw grid IDs for {mode}.")
    raw[mode] = scores

amenities = [name for name in raw["walking"].columns if name != "grid_id"]
if len(amenities) != 21 or set(amenities) != set(raw["cycling"].columns) - {"grid_id"}:
    raise ValueError("Raw walking/cycling amenity columns do not match the expected 21.")

if len(target) != 1185 or target["grid_id"].duplicated().any():
    raise ValueError("Check grid count and IDs in target population data.")

# Neighborhood order follows the existing geographic grouping, not Gini rank.
order = {
    district: sorted(target.loc[target["district"] == district, "neighborhood"].unique())
    for district in districts
}

# Sanity checks: figures must be based on complete indicator tables.
if len(between) != 2 * 2 * 21 or len(within) != 2 * 13 * 21:
    raise ValueError("Unexpected number of Gini rows. Run 19_equity_analysis.py first.")
if len(afi_district) != 2 * 2 * 21 * 2 or len(afi_neighborhood) != 2 * 13 * 21 * 2:
    raise ValueError("Unexpected number of AFI rows. Run 19_equity_analysis.py first.")

# ============================================================
# 3. HEATMAPS: EXACT LAYOUT/SIZING FROM 18_ACCESSIBILITY_VISUALIZATIONS
# ============================================================

# Keep the same amenity order, formatting, category column, font sizes,
# figure sizes, gridspec ratios, margins, and colorbar placement as Chapter 6.
amenity_groups = {
    "Culture & social": ["cinema_theatre", "community_centre", "library"],
    "Education": ["kindergarten", "primary_school", "secondary_school"],
    "Everyday services": ["bank_atm", "hairdresser", "parcel_locker"],
    "Food": ["grocery_store", "restaurant", "supermarket"],
    "Healthcare": ["dentist", "gp", "pharmacy", "hospital"],
    "Public transport": ["pt_access", "train_station"],
    "Recreation & green": ["gym", "park", "playground"],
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

ordered_amenities = [
    amenity for names in amenity_groups.values() for amenity in names
]
if len(ordered_amenities) != 21 or set(ordered_amenities) != set(amenities):
    raise ValueError("Amenity categories don't match raw accessibility data.")


def pivot_values(frame, row_name, value_name, row_order):
    """Spatial units as rows; amenity types as columns before transposing."""
    if frame.duplicated([row_name, "amenity_type"]).any():
        raise ValueError("Repeated indicator rows in heatmap.")
    table = frame.pivot(
        index=row_name, columns="amenity_type", values=value_name,
    ).reindex(index=row_order, columns=ordered_amenities)
    if table.isna().all(axis=0).any() and value_name != "gini":
        raise ValueError("Missing indicator columns in heatmap.")
    return table


def fraction_rows(frame, fraction):
    return frame.loc[np.isclose(frame["reference_fraction"], fraction)].copy()


def save_heatmap(table, title, filename, indicator):
    """Draw an equity heatmap with EXACT Chapter 6 accessibility dimensions."""
    values = table.to_numpy(dtype=float).T
    ncols = len(table.index)
    is_district = ncols == 4

    # The existing accessibility heatmaps have different, fixed layouts
    # for district (four columns) and neighborhood (five/eight columns).
    if is_district:
        fig = plt.figure(figsize=(8, 7))
        grid_spec = fig.add_gridspec(
            1, 3, width_ratios=[1.5, 1.9, 3.8], wspace=0.02,
        )
    else:
        fig = plt.figure(figsize=(8.6, 9.2))
        grid_spec = fig.add_gridspec(
            1, 3, width_ratios=[1.2, 1.50, 6.00], wspace=0.02,
        )

    ax = fig.add_subplot(grid_spec[0, 2])
    ax_amenity = fig.add_subplot(grid_spec[0, 1], sharey=ax)
    ax_category = fig.add_subplot(grid_spec[0, 0], sharey=ax)

    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad("#dddddd")  # NaN Gini: undefined, NOT zero.
    image = ax.imshow(
        np.ma.masked_invalid(values),
        cmap=cmap, vmin=0, vmax=1, aspect="auto",
    )
    ax.set_yticks([])
    ax.set_xticks(range(ncols))

    if is_district:
        # Exact order used by district accessibility: 2 walking, 2 cycling.
        ax.set_xticklabels(
            ["Charlois", "Hillegersberg-\nSchiebroek",
             "Charlois", "Hillegersberg-\nSchiebroek"],
            fontsize=10,
        )
        ax.text(0.5, 1.03, "Walking", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=11, fontweight="bold")
        ax.text(2.5, 1.03, "Cycling", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=11, fontweight="bold")
        ax.axvline(1.5, color="white", linewidth=4)
    else:
        ax.set_xticklabels(
            table.index.tolist(), rotation=65, ha="right", fontsize=11,
        )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=15)

    ax.tick_params(length=0)

    # Numerical scores at same text size as Chapter 6.
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            label = f"{value:.2f}" if np.isfinite(value) else "–"
            ax.text(
                col, row, label, ha="center", va="center",
                fontsize=11,
                color="white" if np.isfinite(value) and value < 0.45
                else "black",
            )

    ax_amenity.set_xlim(0, 1)
    ax_amenity.axis("off")
    ax_category.set_xlim(0, 1)
    ax_category.axis("off")

    if is_district:
        district_display_labels = {
            "gp": "General practitioner",
            "pt_access": "Public transport access",
            "bank_atm": "Bank / ATM",
            "cinema_theatre": "Cinema / theatre",
        }
        for row, amenity in enumerate(ordered_amenities):
            label = district_display_labels.get(
                amenity, amenity.replace("_", " ").capitalize(),
            )
            ax_amenity.text(
                0.03, row, label, ha="left", va="center", fontsize=10,
            )
    else:
        for row, amenity in enumerate(ordered_amenities):
            ax_amenity.text(
                0.02, row, amenity_display_labels[amenity],
                ha="left", va="center", fontsize=11, linespacing=1.0,
            )

    first_row = 0
    for category, types in amenity_groups.items():
        end_row = first_row + len(types)
        midpoint = (first_row + end_row - 1) / 2
        x_label = 0.05 if is_district else 0.02
        ax_category.text(
            x_label, midpoint, category_display_labels[category],
            ha="left", va="center",
            fontsize=10 if is_district else 11,
            fontweight="bold",
            **({} if is_district else {"linespacing": 1.0}),
        )
        if first_row > 0:
            for axis in [ax_category, ax_amenity, ax]:
                axis.axhline(
                    first_row - 0.5, color="lightgray", linewidth=1.2,
                )
        first_row = end_row

    header_x = 0.05 if is_district else 0.02
    header_y = 1.03 if is_district else 1.02
    header_size = 12 if is_district else 11
    ax_category.text(
        header_x, header_y, "Category", transform=ax_category.transAxes,
        ha="left", fontsize=header_size, fontweight="bold",
    )
    ax_amenity.text(
        0.03 if is_district else 0.02,
        header_y, "Amenity type", transform=ax_amenity.transAxes,
        ha="left", fontsize=header_size, fontweight="bold",
    )

    # EXACT existing Chapter 6 figure margins and colorbar placement.
    if is_district:
        fig.subplots_adjust(
            left=0.04, right=0.87, top=0.91, bottom=0.12,
        )
        colorbar_axis = fig.add_axes([0.89, 0.20, 0.02, 0.63])
    else:
        fig.subplots_adjust(
            left=0.035, right=0.885, top=0.91, bottom=0.17,
        )
        colorbar_axis = fig.add_axes([0.91, 0.28, 0.018, 0.45])

    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label(
        "Gini coefficient" if indicator == "gini" else "AFI score",
        fontsize=9,
    )
    standardize_heatmap(fig)
    fig.savefig(figure_dir / filename, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", filename)


# ============================================================
# 4. DISTRICT-LEVEL HEATMAPS
# ============================================================

# Gini compares population-weighted NEIGHBORHOOD MEANS within each district.
row_order = [f"{mode.capitalize()} | {district}" for mode in modes for district in districts]

district_between = between.copy()
district_between["row_label"] = (
    district_between["mode"].str.capitalize() + " | " + district_between["district"]
)
save_heatmap(
    pivot_values(district_between, "row_label", "gini", row_order),
    "Between-neighborhood Gini | Raw E2SFCA",
    "district_between_neighborhood_gini.pdf",
    "gini",
)

for fraction in fractions:
    afi_rows = fraction_rows(afi_district, fraction)
    afi_rows["row_label"] = (
        afi_rows["mode"].str.capitalize() + " | " + afi_rows["district"]
    )
    suffix = f"ref{int(fraction * 100)}"
    save_heatmap(
        pivot_values(afi_rows, "row_label", "afi", row_order),
        f"District AFI | {int(fraction * 100)}% of mean raw accessibility",
        f"district_afi_{suffix}.pdf",
        "afi",
    )

# ============================================================
# 5. NEIGHBORHOOD-LEVEL HEATMAPS
# ============================================================

for district in districts:
    district_short = "charlois" if district == "Charlois" else "hs"
    for mode in modes:
        selector = (
            (within["district"] == district) & (within["mode"] == mode)
        )
        save_heatmap(
            pivot_values(within.loc[selector], "neighborhood", "gini", order[district]),
            f"{district} — {mode.capitalize()}",
            f"{district_short}_{mode}_within_neighborhood_gini.pdf",
            "gini",
        )

        for fraction in fractions:
            selected = fraction_rows(afi_neighborhood, fraction)
            selected = selected.loc[
                (selected["district"] == district) & (selected["mode"] == mode)
            ]
            suffix = f"ref{int(fraction * 100)}"
            save_heatmap(
                pivot_values(selected, "neighborhood", "afi", order[district]),
                f"{district} — {mode.capitalize()}",
                f"{district_short}_{mode}_neighborhood_afi_{suffix}.pdf",
                "afi",
            )

# ============================================================
# 6. GRID-CELL SHORTFALL MAPS: TWO DISTRICTS, TWO MODES EACH
# ============================================================

# Important: these are GRID-CELL SQUARED SHORTFALLS, not grid-cell Gini
# and not neighborhood/district AFI. Population weighting is applied
# later when these cell values are aggregated to AFI.

for district, amenity, short_name in cases:
    parts = []
    for mode in modes:
        joined = target.merge(raw[mode][["grid_id", amenity]], on="grid_id",
                              how="left", validate="one_to_one")
        joined = gpd.GeoDataFrame(joined, geometry="geometry", crs=target.crs)
        selected = joined.loc[joined["district"] == district].copy()
        if selected[amenity].isna().any():
            raise ValueError(f"Missing {amenity} raw scores for {district}, {mode}.")

        threshold_rows = references.loc[
            (references["mode"] == mode)
            & (references["amenity_type"] == amenity)
            & np.isclose(references["reference_fraction"], 1.00)
        ]
        if len(threshold_rows) != 1:
            raise ValueError(f"Missing/duplicate AFI reference: {mode}, {amenity}.")
        tau = float(threshold_rows.iloc[0]["threshold_raw"])
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError(f"Undefined AFI threshold for {mode}, {amenity}.")

        selected["shortfall"] = np.maximum(
            0.0, (tau - selected[amenity].to_numpy(dtype=float)) / tau,
        ) ** 2
        parts.append((mode, selected))

    # Match paired grid-cell accessibility map sizes/spacing/colors.
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 8), sharex=True, sharey=True,
    )
    outline = boundaries.loc[boundaries["district"] == district]
    if outline.empty:
        raise ValueError(f"Missing district boundaries for {district}.")

    xmin, ymin, xmax, ymax = outline.total_bounds
    padding = 200

    for ax, (mode, selected) in zip(axes, parts):
        selected.plot(
            column="shortfall", cmap="cividis", vmin=0, vmax=1,
            ax=ax, linewidth=0, legend=False,
        )
        outline.boundary.plot(ax=ax, color="black", linewidth=0.8)
        ax.set_title(mode.capitalize(), fontsize=13, fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(xmin - padding, xmax + padding)
        ax.set_ylim(ymin - padding, ymax + padding)

    amenity_display = (
        "Primary-school" if amenity == "primary_school"
        else amenity.replace("_", " ").capitalize()
    )
    fig.suptitle(
        f"{amenity_display} accessibility shortfall — {district}",
        fontsize=15, fontweight="bold",
    )
    fig.subplots_adjust(
        left=0.02, right=0.88, top=0.88, bottom=0.06, wspace=0.05,
    )

    color_axis = fig.add_axes([0.90, 0.25, 0.018, 0.50])
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=1), cmap="cividis")
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=color_axis)
    cbar.set_label("Squared relative accessibility shortfall", fontsize=12)
    cbar.ax.tick_params(labelsize=11)
    
    filename = f"{short_name}_grid_shortfall_ref100.pdf"
    fig.savefig(figure_dir / filename, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", filename)

# ============================================================
# 7. TWO LORENZ FIGURES: BETWEEN NEIGHBORHOODS IN EACH DISTRICT
# ============================================================

def lorenz_curve(values, weights):
    """Population-weighted Lorenz data for neighborhood mean accessibility."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ordering = np.argsort(values, kind="stable")
    values, weights = values[ordering], weights[ordering]
    total = np.sum(values * weights)
    if total <= 0:
        return None, None, np.nan
    x = np.r_[0.0, np.cumsum(weights) / weights.sum()]
    y = np.r_[0.0, np.cumsum(values * weights) / total]
    gini = float(1.0 - np.sum(np.diff(x) * (y[1:] + y[:-1])))
    return x, y, gini


for district, amenity, short_name in cases:
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "--", color="0.35", label="Perfect equality")

    for mode in modes:
        joined = target[["grid_id", "district", "neighborhood", "population"]].merge(
            raw[mode][["grid_id", amenity]], on="grid_id", how="left",
            validate="one_to_one",
        )
        selected = joined.loc[joined["district"] == district]
        if selected[amenity].isna().any():
            raise ValueError(f"Missing Lorenz scores: {district}, {amenity}, {mode}.")

        summary = selected.groupby("neighborhood", sort=True).apply(
            lambda group: pd.Series({
                "population": group["population"].sum(),
                "mean_access": np.average(
                    group[amenity], weights=group["population"]
                ),
            }),
            include_groups=False,
        )
        x, y, gini = lorenz_curve(summary["mean_access"], summary["population"])
        if x is None:
            print(f"Warning: Lorenz undefined for {district}, {amenity}, {mode}.")
            continue

        expected = between.loc[
            (between["district"] == district)
            & (between["mode"] == mode)
            & (between["amenity_type"] == amenity), "gini"
        ]
        if len(expected) != 1 or not np.isclose(gini, expected.iloc[0], atol=1e-7):
            raise ValueError("Lorenz Gini does not match saved between-neighborhood Gini.")

        ax.plot(x, y, marker="o", markersize=3, linewidth=2,
                label=f"{mode.capitalize()} (Gini = {gini:.3f})")

    ax.set(xlim=(0, 1), ylim=(0, 1),
           xlabel="Cumulative share of district population",
           ylabel="Cumulative share of modeled accessibility")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"Between-neighborhood Lorenz curves\n{district}: "
        f"{amenity.replace('_', ' ')}",
        fontweight="bold",
    )
    fig.tight_layout()
    filename = f"{short_name}_between_neighborhood_lorenz.pdf"
    fig.savefig(figure_dir / filename, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", filename)


# ============================================================
# 8. GROUP-SPECIFIC ACCESSIBILITY FIGURES
# ============================================================

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

scores_group = pd.read_csv(
    equity_dir / "group_specific_accessibility_scores.csv"
)

# Multiply by 1,000 for readability, consistent with
# the earlier accessibility heatmaps.
scores_group["accessibility_display"] = (
    scores_group["accessibility_raw"] * 1000
)

differences_group = pd.read_csv(
    equity_dir / "group_specific_accessibility_differences.csv"
)

differences_group["difference_display"] = (
    differences_group["difference_raw"] * 1000
)

difference_limit = np.ceil(
    np.nanmax(
        np.abs(differences_group["difference_display"])
    ) * 100
) / 100

# ============================================================
# RAW-BASED GROUP ACCESSIBILITY COMPARISONS
# ============================================================

# Calculate district-level mean raw accessibility for each
# amenity and transport mode.

district_mean_rows = []

for mode in modes:

    joined = target[
        ["grid_id", "district", "population"]
    ].merge(
        raw[mode],
        on="grid_id",
        how="left",
        validate="one_to_one",
    )

    for district, group in joined.groupby("district"):

        weights = group["population"].to_numpy(dtype=float)

        for amenity in ordered_amenities:

            mean_raw = np.average(
                group[amenity].to_numpy(dtype=float),
                weights=weights,
            )

            district_mean_rows.append({
                "mode": mode,
                "district": district,
                "amenity_type": amenity,
                "district_mean_raw": mean_raw,
            })

district_means = pd.DataFrame(district_mean_rows)

# Attach the appropriate district mean to both datasets.

comparison_keys = ["mode", "district", "amenity_type"]

scores_group = scores_group.merge(
    district_means,
    on=comparison_keys,
    how="left",
    validate="many_to_one",
)

differences_group = differences_group.merge(
    district_means,
    on=comparison_keys,
    how="left",
    validate="many_to_one",
)

# Zero district mean: percentage comparisons are undefined.

scores_reference = scores_group[
    "district_mean_raw"
].where(scores_group["district_mean_raw"] > 0)

differences_reference = differences_group[
    "district_mean_raw"
].where(differences_group["district_mean_raw"] > 0)

# Appendix: group accessibility as % of district mean.

scores_group["accessibility_pct"] = (
    100 * scores_group["accessibility_raw"] / scores_reference
)

# Main text: signed difference as % of district mean.

differences_group["difference_pct"] = (
    100 * differences_group["difference_raw"]
    / differences_reference
)

# Shared color scales across all figures.

# Absolute accessibility differences, multiplied by 1,000.
differences_group["difference_display"] = (
    differences_group["difference_raw"] * 1000
)

# Shared symmetric color scale for all three figures.
max_difference = np.nanmax(
    np.abs(differences_group["difference_display"])
)

difference_limit = max(
    0.05,
    np.ceil(max_difference / 0.05) * 0.05
)

score_limit = max(
    100.0,
    np.ceil(
        np.nanmax(scores_group["accessibility_pct"]) / 50
    ) * 50,
)

print("Difference color scale:", -difference_limit, difference_limit)
print("Appendix color scale:", 0, score_limit)


# Colorblind-friendly diverging palette:
# Negative = orange, zero = white, positive = blue.
difference_cmap = LinearSegmentedColormap.from_list(
    "group_difference",
    ["#D55E00", "#F7F7F7", "#0072B2"],
    N=256,
)

# Appendix: same colors as the accessibility analysis.
score_cmap = plt.get_cmap("cividis_r").copy()


# ============================================================
# 8.1 FUNCTIONS
# ============================================================

def group_table(frame, column_order, score_column):
    """Create a table with 21 amenity rows and ordered columns."""

    if frame.duplicated(["amenity_type", "panel"]).any():
        raise ValueError("Duplicate group-specific figure entries.")

    table = frame.pivot(
        index="amenity_type",
        columns="panel",
        values=score_column,
    ).reindex(
        index=ordered_amenities,
        columns=column_order,
    )

    if table.isna().all(axis=0).any():
        raise ValueError("Missing group-specific figure columns.")

    return table


def save_group_figure(
    table, xlabels, headings, title, filename, difference=False
):
    """Save group-specific accessibility heatmap."""

    values = table.to_numpy(dtype=float)
    ncols = values.shape[1]

    if len(xlabels) != ncols:
        raise ValueError("Column labels do not match the data.")

    if difference:

        limit = difference_limit

        norm = TwoSlopeNorm(
            vmin=-limit,
            vcenter=0,
            vmax=limit,
        )

        cmap = difference_cmap.copy()
        colorbar_label = "Accessibility score difference (× 1,000)"

    else:

        maximum = float(np.nanmax(values))
        norm = Normalize(vmin=0, vmax=maximum if maximum > 0 else 1)
        cmap = score_cmap.copy()
        colorbar_label = "Accessibility score (× 1,000)"

    cmap.set_bad("#dddddd")

    figure_width = {
        4: 8.5,
        5: 9.2,
        6: 10.4,
        8: 12.3,
    }[ncols]

    fig = plt.figure(figsize=(figure_width, 8.0))

    grid_spec = fig.add_gridspec(
        1, 3,
        width_ratios=[1.55, 1.85, ncols * 1.0],
        wspace=0.02,
    )

    ax = fig.add_subplot(grid_spec[0, 2])
    ax_amenity = fig.add_subplot(grid_spec[0, 1], sharey=ax)
    ax_category = fig.add_subplot(grid_spec[0, 0], sharey=ax)

    heatmap = ax.imshow(
        np.ma.masked_invalid(values),
        cmap=cmap,
        norm=norm,
        aspect="auto",
    )

    ax.set_xticks(range(ncols))
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_yticks([])
    ax.tick_params(axis="both", length=0)

    # Values in cells.
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):

            value = values[row, col]

            if not np.isfinite(value):
                label = "–"
                label_color = "black"

            else:
                if difference:
                    label = "0.00" if abs(value) < 0.005 else f"{value:+.2f}"
                else:
                    label = f"{value:.2f}"

                red, green, blue, _ = cmap(norm(value))

                luminance = (
                    0.2126 * red
                    + 0.7152 * green
                    + 0.0722 * blue
                )

                label_color = (
                    "white" if luminance < 0.54 else "black"
                )

            ax.text(
                col, row, label,
                ha="center",
                va="center",
                fontsize=9.3 if ncols >= 6 else 10,
                color=label_color,
            )

    ax_amenity.set_xlim(0, 1)
    ax_amenity.axis("off")

    ax_category.set_xlim(0, 1)
    ax_category.axis("off")

    # Category and amenity labels.
    offset = 0

    for category, category_amenities in amenity_groups.items():

        centre = offset + (len(category_amenities) - 1) / 2

        ax_category.text(
            0.02, centre,
            category_display_labels[category],
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            linespacing=1.0,
        )

        for index, amenity in enumerate(category_amenities):

            ax_amenity.text(
                0.02,
                offset + index,
                amenity_display_labels[amenity],
                ha="left",
                va="center",
                fontsize=10.5,
                linespacing=1.0,
            )

        offset += len(category_amenities)

        if offset < len(ordered_amenities):

            for axis in [ax, ax_amenity, ax_category]:
                axis.axhline(
                    offset - 0.5,
                    color="lightgray",
                    linewidth=1.1,
                )

    ax_category.text(
        0.02, 1.035, "Category",
        transform=ax_category.transAxes,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )

    ax_amenity.text(
        0.02, 1.035, "Amenity type",
        transform=ax_amenity.transAxes,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )

    # Column group headings.
    for start, end, heading in headings:

        x = (start + end + 1) / (2 * ncols)

        ax.text(
            x, 1.035, heading,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

        if start > 0:
            ax.axvline(
                start - 0.5,
                color="white",
                linewidth=3,
            )

    fig.suptitle(
        title,
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )

    fig.subplots_adjust(
        left=0.025,
        right=0.88,
        top=0.85,
        bottom=0.12,
    )

    colorbar_axis = fig.add_axes(
        [0.90, 0.21, 0.019, 0.59]
    )

    colorbar = fig.colorbar(
        heatmap,
        cax=colorbar_axis,
    )

    colorbar.set_label(
        colorbar_label,
        fontsize=9,
    )

    if difference:
        colorbar.set_ticks([
            -limit,
            -limit / 2,
            0,
            limit / 2,
            limit,
        ])
    standardize_heatmap(fig)
    fig.savefig(
        figure_dir / filename,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", filename)


# ============================================================
# 8.2 MAIN TEXT: THREE GROUP-DIFFERENCE HEATMAPS
# ============================================================

# Differences:
# Age: 65+ minus 0-15
# Cultural background: Dutch minus non-Dutch origin
# WOZ: high minus low

comparison_types = [
    ("Age", "age", "65+ minus 0–15"),
    (
        "Cultural background",
        "cultural_background",
        "Dutch origin minus non-Dutch origin",
    ),
    ("WOZ", "woz", "high WOZ minus low WOZ"),
]

panels = [
    (mode, district)
    for mode in modes
    for district in districts
]

panel_names = [
    f"{mode}|{district}"
    for mode, district in panels
]

main_xlabels = [
    "Charlois",
    "Hillegersberg-\nSchiebroek",
    "Charlois",
    "Hillegersberg-\nSchiebroek",
]

main_headings = [
    (0, 1, "Walking"),
    (2, 3, "Cycling"),
]

for dimension, short_name, direction in comparison_types:

    selected = differences_group.loc[
        differences_group["dimension"] == dimension
    ].copy()

    selected["panel"] = (
        selected["mode"] + "|" + selected["district"]
    )

    table = group_table(
        selected,
        panel_names,
        "difference_display",
    )

    save_group_figure(
        table,
        main_xlabels,
        main_headings,
        f"Group accessibility difference: {direction}",
        f"group_difference_{short_name}.pdf",
        difference=True,
    )


# ============================================================
# 8.3 APPENDIX C: AGE ACCESSIBILITY
# ============================================================

# Four figures:
# Walking Charlois, walking HS,
# cycling Charlois, cycling HS.

age_order = [
    "0-15",
    "15-25",
    "25-45",
    "45-65",
    "65+",
]

for mode in modes:

    for district in districts:

        selected = scores_group.loc[
            (scores_group["dimension"] == "Age")
            & (scores_group["mode"] == mode)
            & (scores_group["district"] == district)
        ].copy()

        selected["panel"] = selected["group"]

        short_district = (
            "charlois"
            if district == "Charlois"
            else "hs"
        )

        table = group_table(
            selected,
            age_order,
            "accessibility_display",
        )

        save_group_figure(
            table,
            ["0–15", "15–25", "25–45", "45–65", "65+"],
            [(0, 4, f"{district} — {mode.capitalize()}")],
            f"Group-specific accessibility: age — {district}, {mode}",
            f"appendix_age_{mode}_{short_district}.pdf",
        )


# ============================================================
# 8.4 APPENDIX C: CULTURAL BACKGROUND ACCESSIBILITY
# ============================================================

# One figure:
# Two population groups for each district and transport mode.

culture_groups = [
    "Dutch origin",
    "Non-Dutch origin",
]

selected = scores_group.loc[
    scores_group["dimension"] == "Cultural background"
].copy()

selected["panel"] = (
    selected["mode"]
    + "|"
    + selected["district"]
    + "|"
    + selected["group"]
)

culture_panels = [
    f"{mode}|{district}|{group}"
    for mode, district in panels
    for group in culture_groups
]

culture_headings = [
    (
        2 * index,
        2 * index + 1,
        f"{mode.capitalize()}\n"
        + (
            "Charlois"
            if district == "Charlois"
            else "Hillegersberg-\nSchiebroek"
        ),
    )
    for index, (mode, district) in enumerate(panels)
]

save_group_figure(
    group_table(
        selected,
        culture_panels,
        "accessibility_display",
    ),
    ["Dutch", "Non-Dutch"] * 4,
    culture_headings,
    "Group-specific accessibility: cultural background",
    "appendix_cultural_background_all.pdf",
)


# ============================================================
# 8.5 APPENDIX C: WOZ ACCESSIBILITY
# ============================================================

# Two figures: walking and cycling.

woz_groups = [
    "Low WOZ",
    "Middle WOZ",
    "High WOZ",
]

for mode in modes:

    selected = scores_group.loc[
        (scores_group["dimension"] == "WOZ")
        & (scores_group["mode"] == mode)
    ].copy()

    selected["panel"] = (
        selected["district"] + "|" + selected["group"]
    )

    woz_panels = [
        f"{district}|{group}"
        for district in districts
        for group in woz_groups
    ]

    save_group_figure(
        group_table(
            selected,
            woz_panels,
            "accessibility_display",
        ),
        ["Low", "Middle", "High"] * 2,
        [
            (0, 2, "Charlois"),
            (3, 5, "Hillegersberg-Schiebroek"),
        ],
        f"Group-specific accessibility: WOZ — {mode}",
        f"appendix_woz_{mode}.pdf",
    )


print("\nVISUALIZATIONS COMPLETE")
print("PDF figures saved to:", figure_dir)
print("AFI 100% = provisional main figures; AFI 50% = sensitivity alternatives.")
