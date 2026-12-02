# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 13:28:24 2026

@author: sande
"""


# -*- coding: utf-8 -*-
"""
25_pendrecht_supermarket_5mc.py

Five-minute walking accessibility to supermarkets.

Recalculates:
- 5MC population coverage
- 5MC raw E2SFCA accessibility
- 5MC within-neighborhood Gini
- 5MC AFI (study-area reference, fraction 1.00)

Compares results against existing 15MC supermarket baseline.

Creates:
1. 15MC vs 5MC comparison figure
2. Pendrecht 5MC grid-cell maps
3. CSV results for later intervention scenarios

Run the entire script with F5 in Spyder.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.patches import Patch


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

DATA = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

ACC = DATA / "accessibility_results"
EQUITY = DATA / "equity_results"

OUTPUT = DATA / "policy_scenario_analysis"
FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DISTRICT = "Charlois"
NEIGHBORHOOD = "Pendrecht"
AMENITY = "supermarket"

SPEED_KMH = 4.8
TIME_5MC = 5.0
TIME_15MC = 15.0
EPSILON = 0.01

MAX_DISTANCE_M = SPEED_KMH * 1000 / 60 * TIME_5MC

# Same Gaussian formulation as the original model.
BETA = -(TIME_5MC ** 2) / np.log(EPSILON)

# Reference fraction used in the original AFI analysis.
AFI_REFERENCE_FRACTION = 1.00

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


# ============================================================
# 2. LOAD POPULATION AND SUPERMARKETS
# ============================================================

target = gpd.read_file(
    DATA / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
)

reference = gpd.read_file(
    DATA / "reference_population_grid_network.gpkg",
    layer="reference_population_grid_network",
)

amenities = gpd.read_file(
    DATA / "amenities" / "processed"
    / "amenities_snapped_to_networks.gpkg",
    layer="amenities_snapped",
)

supermarkets = amenities.loc[
    amenities["amenity_type"] == AMENITY
].copy().reset_index(drop=True)

target = target.reset_index(drop=True)

for frame in [target, reference]:

    frame["grid_id"] = frame["grid_id"].astype("string")

    if frame["grid_id"].duplicated().any():
        raise ValueError("Duplicate grid IDs.")

    if not (frame["population"] > 0).all():
        raise ValueError("Invalid population values.")

    required = [
        "walking_node",
        "walking_snap_distance_m",
    ]

    if frame[required].isna().any().any():
        raise ValueError("Missing population network connections.")

if supermarkets.empty:
    raise ValueError("No supermarkets found.")

if supermarkets[["walk_node", "walk_snap_m"]].isna().any().any():
    raise ValueError("Some supermarkets lack walking connections.")

if target.crs != reference.crs:
    raise ValueError("Population CRS mismatch.")

print("Target cells:", len(target))
print("Reference cells:", len(reference))
print("Supermarkets:", len(supermarkets))
print("5MC maximum walking distance:", MAX_DISTANCE_M, "m")


# ============================================================
# 3. LOAD WALKING NETWORK
# ============================================================

print("\nLoading walking network...")

G = ox.load_graphml(
    DATA / "walking_network.graphml"
)

# In the original model, the graph is reversed when
# calculating population-to-supermarket demand.
G_reverse = G.reverse(copy=False)

print("Walking network loaded.")


# ============================================================
# 4. DISTANCE DECAY
# ============================================================

def decay_from_distance(distance_m):

    time_min = (
        distance_m / 1000.0
        / SPEED_KMH * 60.0
    )

    return np.exp(-(time_min ** 2) / BETA)


# ============================================================
# 5. REFERENCE POPULATION BY NETWORK NODE
# ============================================================

reference_by_node = {}

for node, group in reference.groupby("walking_node"):

    reference_by_node[int(node)] = {
        "population": group["population"].to_numpy(
            dtype=float
        ),
        "snap": group[
            "walking_snap_distance_m"
        ].to_numpy(dtype=float),
    }


# ============================================================
# 6. FIVE-MINUTE E2SFCA STEP 1
# ============================================================

# Recalculate supermarket provider-to-population ratios.
#
# Supply S_j = 1.
# Demand includes reference population reachable within
# five minutes, weighted by Gaussian decay.
#
# Existing 15MC PPR values must NOT be reused.

ppr_values = []
demand_values = []

print("\nCalculating 5MC supermarket PPRs...")

for i, supermarket in supermarkets.iterrows():

    amenity_node = int(supermarket["walk_node"])
    amenity_snap = float(supermarket["walk_snap_m"])

    remaining = MAX_DISTANCE_M - amenity_snap

    weighted_demand = 0.0

    if remaining > 0:

        distances = nx.single_source_dijkstra_path_length(
            G_reverse,
            source=amenity_node,
            cutoff=remaining,
            weight="length",
        )

        for node, network_distance in distances.items():

            data = reference_by_node.get(int(node))

            if data is None:
                continue

            total_distances = (
                data["snap"]
                + network_distance
                + amenity_snap
            )

            reachable = total_distances <= MAX_DISTANCE_M

            if not np.any(reachable):
                continue

            weights = decay_from_distance(
                total_distances[reachable]
            )

            weighted_demand += np.sum(
                data["population"][reachable] * weights
            )

    ppr = (
        1.0 / weighted_demand
        if weighted_demand > 0
        else 0.0
    )

    ppr_values.append(ppr)
    demand_values.append(weighted_demand)

    if (i + 1) % 100 == 0 or i + 1 == len(supermarkets):
        print(f"  {i + 1}/{len(supermarkets)}")

supermarkets["ppr_5mc"] = ppr_values
supermarkets["weighted_demand_5mc"] = demand_values

supermarkets[
    [
        "amenity_id",
        "amenity_type",
        "ppr_5mc",
        "weighted_demand_5mc",
    ]
].to_csv(
    OUTPUT / "5mc_supermarket_ppr_baseline.csv",
    index=False,
)


# ============================================================
# 7. GROUP SUPERMARKETS BY NETWORK NODE
# ============================================================

supermarkets_by_node = {}

for node, group in supermarkets.groupby("walk_node"):

    supermarkets_by_node[int(node)] = {
        "snap": group["walk_snap_m"].to_numpy(
            dtype=float
        ),
        "ppr": group["ppr_5mc"].to_numpy(
            dtype=float
        ),
    }


# ============================================================
# 8. FIVE-MINUTE E2SFCA STEP 2 + COVERAGE
# ============================================================

# Use all target cells across both study districts.
# This is necessary to calculate the AFI study-area mean.
#
# Coverage is calculated independently from E2SFCA
# to avoid confusing zero PPR with no reachable facility.

scores_5mc = np.zeros(len(target), dtype=float)
covered_5mc = np.zeros(len(target), dtype=bool)

print("\nCalculating 5MC grid-cell accessibility...")

for i, cell in target.iterrows():

    origin_node = int(cell["walking_node"])
    origin_snap = float(
        cell["walking_snap_distance_m"]
    )

    remaining = MAX_DISTANCE_M - origin_snap

    if remaining <= 0:
        continue

    distances = nx.single_source_dijkstra_path_length(
        G,
        source=origin_node,
        cutoff=remaining,
        weight="length",
    )

    score = 0.0
    covered = False

    for node, network_distance in distances.items():

        data = supermarkets_by_node.get(int(node))

        if data is None:
            continue

        total_distances = (
            origin_snap
            + network_distance
            + data["snap"]
        )

        reachable = total_distances <= MAX_DISTANCE_M

        if not np.any(reachable):
            continue

        covered = True

        weights = decay_from_distance(
            total_distances[reachable]
        )

        score += np.sum(
            data["ppr"][reachable] * weights
        )

    scores_5mc[i] = score
    covered_5mc[i] = covered

    if (i + 1) % 250 == 0 or i + 1 == len(target):
        print(f"  {i + 1}/{len(target)}")

target["supermarket_5mc_raw"] = scores_5mc
target["supermarket_5mc_coverage"] = (
    covered_5mc.astype(int)
)

if (
    not np.isfinite(scores_5mc).all()
    or (scores_5mc < 0).any()
):
    raise ValueError("Invalid 5MC accessibility scores.")

print("\n5MC accessibility calculated.")

n_reachable_zero_score = int(
    np.sum(covered_5mc & (scores_5mc == 0))
)

print(
    "Reachable cells with zero E2SFCA score:",
    n_reachable_zero_score,
)


# ============================================================
# 9. LOAD EXISTING 15MC RAW ACCESSIBILITY
# ============================================================

raw_15 = pd.read_csv(
    ACC / "walking_accessibility_raw_baseline.csv",
    dtype={"grid_id": "string"},
)

if raw_15["grid_id"].duplicated().any():
    raise ValueError("Duplicate IDs in 15MC raw results.")

if AMENITY not in raw_15.columns:
    raise ValueError("Supermarket column is missing.")

raw_lookup = raw_15.set_index("grid_id")[AMENITY]

target["supermarket_15mc_raw"] = (
    target["grid_id"].map(raw_lookup)
)

if target["supermarket_15mc_raw"].isna().any():
    raise ValueError("Missing 15MC grid-cell scores.")

target["supermarket_15mc_coverage"] = (
    target["supermarket_15mc_raw"] > 0
).astype(int)


# ============================================================
# 10. ORIGINAL WEIGHTED GINI FUNCTION
# ============================================================

def calculate_gini(accessibility, population):

    accessibility = np.asarray(
        accessibility, dtype=float
    )

    population = np.asarray(
        population, dtype=float
    )

    order = np.argsort(
        accessibility,
        kind="stable",
    )

    accessibility = accessibility[order]
    population = population[order]

    weighted_accessibility = (
        accessibility * population
    )

    weighted_total = weighted_accessibility.sum()

    if weighted_total == 0:
        return np.nan

    cumulative_population = np.concatenate((
        [0.0],
        np.cumsum(population) / population.sum(),
    ))

    cumulative_accessibility = np.concatenate((
        [0.0],
        np.cumsum(
            weighted_accessibility
        ) / weighted_total,
    ))

    twice_lorenz_area = np.sum(
        np.diff(cumulative_population)
        * (
            cumulative_accessibility[1:]
            + cumulative_accessibility[:-1]
        )
    )

    return float(
        np.clip(
            1.0 - twice_lorenz_area,
            0.0,
            1.0,
        )
    )


# ============================================================
# 11. ORIGINAL AFI FUNCTION
# ============================================================

def calculate_afi(accessibility, population, threshold):

    accessibility = np.asarray(
        accessibility, dtype=float
    )

    population = np.asarray(
        population, dtype=float
    )

    if threshold <= 0 or not np.isfinite(threshold):
        return np.nan

    relative_shortfall_squared = (
        np.maximum(
            0.0,
            (threshold - accessibility) / threshold,
        ) ** 2
    )

    return float(
        np.average(
            relative_shortfall_squared,
            weights=population,
        )
    )


# ============================================================
# 12. AFI REFERENCE THRESHOLDS
# ============================================================

# Match original method:
# study-area population-weighted mean raw accessibility.
#
# 15MC and 5MC have different reference means.
# The 5MC baseline reference must later be kept fixed
# for all hypothetical supermarket interventions.

all_population = target[
    "population"
].to_numpy(dtype=float)

reference_15mc = np.average(
    target["supermarket_15mc_raw"],
    weights=all_population,
) * AFI_REFERENCE_FRACTION

reference_5mc = np.average(
    target["supermarket_5mc_raw"],
    weights=all_population,
) * AFI_REFERENCE_FRACTION

if reference_5mc <= 0:
    raise ValueError(
        "5MC reference accessibility is zero."
    )

pd.DataFrame([
    {
        "mode": "walking",
        "amenity_type": AMENITY,
        "threshold_minutes": TIME_15MC,
        "reference_fraction": 1.00,
        "threshold_raw": reference_15mc,
    },
    {
        "mode": "walking",
        "amenity_type": AMENITY,
        "threshold_minutes": TIME_5MC,
        "reference_fraction": 1.00,
        "threshold_raw": reference_5mc,
    },
]).to_csv(
    OUTPUT / "supermarket_afi_reference_thresholds.csv",
    index=False,
)


# ============================================================
# 13. CALCULATE INDICATORS FOR PENDRECHT
# ============================================================

pendrecht = target.loc[
    (target["district"] == DISTRICT)
    & (target["neighborhood"] == NEIGHBORHOOD)
].copy()

if pendrecht.empty:
    raise ValueError("Pendrecht not found.")

population = pendrecht[
    "population"
].to_numpy(dtype=float)


def summarize(group, minutes, reference_threshold):

    pop = group["population"].to_numpy(dtype=float)

    score = group[
        f"supermarket_{minutes}mc_raw"
    ].to_numpy(dtype=float)

    coverage = group[
        f"supermarket_{minutes}mc_coverage"
    ].to_numpy(dtype=float)

    return {
        "coverage": np.average(
            coverage, weights=pop
        ),
        "accessibility": np.average(
            score, weights=pop
        ),
        "gini": calculate_gini(score, pop),
        "afi": calculate_afi(
            score, pop, reference_threshold
        ),
    }


result_15 = summarize(
    pendrecht, 15, reference_15mc
)

result_5 = summarize(
    pendrecht, 5, reference_5mc
)


# ============================================================
# 14. VALIDATE 15MC AGAINST EXISTING RESULTS
# ============================================================

# Check that the 15MC values agree with the saved
# neighborhood coverage and equity results.

coverage_old = pd.read_csv(
    ACC / "15mc_coverage"
    / "walking_15mc_neighborhood_coverage.csv"
)

gini_old = pd.read_csv(
    EQUITY / "gini_within_neighborhood_raw.csv"
)

afi_old = pd.read_csv(
    EQUITY / "afi_neighborhood_raw.csv"
)

old_cov_row = coverage_old.loc[
    (coverage_old["district"] == DISTRICT)
    & (coverage_old["neighborhood"] == NEIGHBORHOOD)
]

old_gini_row = gini_old.loc[
    (gini_old["mode"] == "walking")
    & (gini_old["district"] == DISTRICT)
    & (gini_old["neighborhood"] == NEIGHBORHOOD)
    & (gini_old["amenity_type"] == AMENITY)
]

old_afi_row = afi_old.loc[
    (afi_old["mode"] == "walking")
    & (afi_old["district"] == DISTRICT)
    & (afi_old["neighborhood"] == NEIGHBORHOOD)
    & (afi_old["amenity_type"] == AMENITY)
    & np.isclose(
        afi_old["reference_fraction"], 1.00
    )
]

for name, row in [
    ("Coverage", old_cov_row),
    ("Gini", old_gini_row),
    ("AFI", old_afi_row),
]:
    if len(row) != 1:
        raise ValueError(
            f"Expected exactly one saved {name} result."
        )

checks = [
    (
        "Coverage",
        result_15["coverage"],
        float(old_cov_row.iloc[0][AMENITY]),
    ),
    (
        "Gini",
        result_15["gini"],
        float(old_gini_row.iloc[0]["gini"]),
    ),
    (
        "AFI",
        result_15["afi"],
        float(old_afi_row.iloc[0]["afi"]),
    ),
]

for name, calculated, saved in checks:

    if not np.isclose(
        calculated, saved, atol=1e-8, rtol=1e-7
    ):
        raise ValueError(
            f"15MC {name} does not match saved results: "
            f"{calculated} vs {saved}"
        )

print("\n15MC validation passed.")


# ============================================================
# 15. EXPORT GRID AND NEIGHBORHOOD RESULTS
# ============================================================

columns = [
    "grid_id",
    "district",
    "neighborhood",
    "population",
    "supermarket_5mc_coverage",
    "supermarket_5mc_raw",
    "supermarket_15mc_coverage",
    "supermarket_15mc_raw",
]

target[columns].to_csv(
    OUTPUT / "supermarket_walking_5mc_grid_baseline.csv",
    index=False,
)

# Also export all neighborhoods, because the five-minute
# AFI reference covers the full study area.

neighborhood_rows = []

for (district, neighborhood), group in target.groupby(
    ["district", "neighborhood"]
):

    indicators = summarize(
        group, 5, reference_5mc
    )

    neighborhood_rows.append({
        "district": district,
        "neighborhood": neighborhood,
        "population": group["population"].sum(),
        **indicators,
    })

pd.DataFrame(neighborhood_rows).to_csv(
    OUTPUT / "supermarket_walking_5mc_neighborhood_baseline.csv",
    index=False,
)

comparison = pd.DataFrame([
    {
        "threshold": "15MC",
        **result_15,
    },
    {
        "threshold": "5MC",
        **result_5,
    },
])

comparison.to_csv(
    OUTPUT / "pendrecht_supermarket_15mc_vs_5mc.csv",
    index=False,
)


# ============================================================
# 16. PRINT EIGHT VALUES
# ============================================================

print("\n" + "=" * 60)
print("PENDRECHT — SUPERMARKET WALKING ACCESSIBILITY")
print("=" * 60)

print(
    f"{'Indicator':<27}"
    f"{'15MC':>12}"
    f"{'5MC':>12}"
)

print("-" * 51)

print(
    f"{'Coverage':<27}"
    f"{result_15['coverage'] * 100:>11.2f}%"
    f"{result_5['coverage'] * 100:>11.2f}%"
)

print(
    f"{'E2SFCA (x1000)':<27}"
    f"{result_15['accessibility'] * 1000:>12.4f}"
    f"{result_5['accessibility'] * 1000:>12.4f}"
)

print(
    f"{'Gini':<27}"
    f"{result_15['gini']:>12.4f}"
    f"{result_5['gini']:>12.4f}"
)

print(
    f"{'AFI':<27}"
    f"{result_15['afi']:>12.4f}"
    f"{result_5['afi']:>12.4f}"
)

print("\n5MC AFI reference:", reference_5mc)
print("15MC AFI reference:", reference_15mc)

if abs(result_5["coverage"] * 100 - 18.87) > 0.05:
    print(
        "\nWARNING: New 5MC coverage differs from "
        "the previously reported 18.87%."
    )
    print(
        "Check the earlier 5MC calculation before "
        "using these results in the thesis."
    )


# ============================================================
# 17. COMPARISON TABLE FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.4, 2.8)
)

ax.axis("off")

rows = [
    [
        "Walking coverage",
        f"{result_15['coverage'] * 100:.2f}%",
        f"{result_5['coverage'] * 100:.2f}%",
    ],
    [
        "E2SFCA accessibility (×1,000)",
        f"{result_15['accessibility'] * 1000:.3f}",
        f"{result_5['accessibility'] * 1000:.3f}",
    ],
    [
        "Within-neighborhood Gini",
        f"{result_15['gini']:.3f}",
        f"{result_5['gini']:.3f}",
    ],
    [
        "AFI",
        f"{result_15['afi']:.3f}",
        f"{result_5['afi']:.3f}",
    ],
]

table = ax.table(
    cellText=rows,
    colLabels=[
        "Indicator",
        "15MC",
        "5MC",
    ],
    colWidths=[0.52, 0.24, 0.24],
    cellLoc="center",
    bbox=[0.02, 0.06, 0.96, 0.85],
)

table.auto_set_font_size(False)
table.set_fontsize(10)

for (row, col), cell in table.get_celld().items():

    cell.set_edgecolor("#c7cbd0")
    cell.set_linewidth(0.6)

    if row == 0:
        cell.set_facecolor("#dfe8ee")
        cell.get_text().set_fontweight("bold")

    elif row % 2 == 0:
        cell.set_facecolor("#f4f6f7")

    if col == 0:
        cell.get_text().set_ha("left")
        cell.PAD = 0.045

fig.savefig(
    FIGURES / "pendrecht_supermarket_15mc_vs_5mc.pdf",
    bbox_inches="tight",
    pad_inches=0.10,
)

fig.savefig(
    FIGURES / "pendrecht_supermarket_15mc_vs_5mc.png",
    bbox_inches="tight",
    pad_inches=0.10,
    dpi=300,
)

plt.close(fig)


# ============================================================
# 18. FIVE-MINUTE GRID-CELL MAPS
# ============================================================

boundaries = gpd.read_file(
    DATA / "study_neighborhoods.gpkg"
)

boundaries = boundaries.to_crs(target.crs)

name_col = next(
    (
        c for c in ["neighborhood", "buurtnaam"]
        if c in boundaries.columns
    ),
    None,
)

if name_col is None:
    raise ValueError(
        "Neighborhood name field missing from boundaries."
    )

pendrecht_boundary = boundaries.loc[
    boundaries[name_col].astype(str).str.casefold()
    == NEIGHBORHOOD.casefold()
].copy()

if pendrecht_boundary.empty:
    raise ValueError("Pendrecht boundary not found.")

pendrecht = gpd.GeoDataFrame(
    pendrecht,
    geometry="geometry",
    crs=target.crs,
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(10.5, 5.1),
)

# ------------------------------------------------------------
# LEFT: BINARY 5MC COVERAGE
# ------------------------------------------------------------

covered = pendrecht.loc[
    pendrecht["supermarket_5mc_coverage"] == 1
]

uncovered = pendrecht.loc[
    pendrecht["supermarket_5mc_coverage"] == 0
]

if not uncovered.empty:
    uncovered.plot(
        ax=axes[0],
        color="#e1bb59",
        edgecolor="none",
    )

if not covered.empty:
    covered.plot(
        ax=axes[0],
        color="#245175",
        edgecolor="none",
    )

axes[0].legend(
    handles=[
        Patch(
            facecolor="#245175",
            label="Within 5 minutes",
        ),
        Patch(
            facecolor="#e1bb59",
            label="Beyond 5 minutes",
        ),
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.08),
    frameon=False,
    fontsize=9,
)

axes[0].set_title(
    "5MC supermarket coverage",
    fontsize=11,
    fontweight="bold",
)

# ------------------------------------------------------------
# RIGHT: RAW FIVE-MINUTE E2SFCA
# ------------------------------------------------------------

pendrecht["e2sfca_plot"] = (
    pendrecht["supermarket_5mc_raw"] * 1000
)

vmax = max(
    float(pendrecht["e2sfca_plot"].max()),
    1e-12,
)

pendrecht.plot(
    ax=axes[1],
    column="e2sfca_plot",
    cmap="cividis_r",
    vmin=0,
    vmax=vmax,
    edgecolor="none",
)

sm = plt.cm.ScalarMappable(
    norm=Normalize(vmin=0, vmax=vmax),
    cmap="cividis_r",
)

sm.set_array([])

cb = fig.colorbar(
    sm,
    ax=axes[1],
    orientation="horizontal",
    fraction=0.045,
    pad=0.06,
    shrink=0.85,
)

cb.set_label(
    "Raw E2SFCA accessibility (×1,000)",
    fontsize=9,
)

axes[1].set_title(
    "5MC E2SFCA accessibility",
    fontsize=11,
    fontweight="bold",
)


# ------------------------------------------------------------
# COMMON MAP FORMATTING
# ------------------------------------------------------------

xmin, ymin, xmax, ymax = (
    pendrecht_boundary.total_bounds
)

margin = 100

for ax in axes:

    pendrecht_boundary.boundary.plot(
        ax=ax,
        edgecolor="black",
        linewidth=1.1,
    )

    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)

    ax.set_aspect("equal")
    ax.set_axis_off()

fig.subplots_adjust(
    left=0.03,
    right=0.97,
    top=0.90,
    bottom=0.13,
    wspace=0.12,
)

fig.savefig(
    FIGURES / "pendrecht_supermarket_5mc_grid_maps.pdf",
    bbox_inches="tight",
    pad_inches=0.10,
)

fig.savefig(
    FIGURES / "pendrecht_supermarket_5mc_grid_maps.png",
    bbox_inches="tight",
    pad_inches=0.10,
    dpi=300,
)

plt.close(fig)


# ============================================================
# 19. FINISHED
# ============================================================

print("\nAll results saved.")
print("Output folder:", OUTPUT)
print("Figure folder:", FIGURES)
