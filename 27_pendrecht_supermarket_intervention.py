# -*- coding: utf-8 -*-
"""
Created on Wed Oct 28 18:44:29 2026

@author: sande
"""


# -*- coding: utf-8 -*-
"""
27_pendrecht_supermarket_intervention.py

Add TWO hypothetical supermarkets simultaneously to the
existing 5MC supermarket accessibility model.

Outputs:
- Baseline versus intervention indicators for Pendrecht
- Updated 5MC grid-cell accessibility and coverage
- Two-panel intervention maps (PDF)
- Combined supermarket and grid-cell GeoPackages

Original datasets are not modified.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.patches import Patch


# ============================================================
# 1. PATHS AND PARAMETERS
# ============================================================

DATA = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

SCENARIO_DIR = DATA / "policy_scenario_analysis"

# The uploaded QGIS GeoPackage is named "porposed_supermarkets(1).gpkg"
# (including the spelling and the "(1)"). Place the supplied file
# in DATA/policy_scenario_analysis/qgis_layers/ on your computer.
PROPOSED_FILE = (
    SCENARIO_DIR
    / "qgis_layers"
    / "porposed_supermarkets(1).gpkg"
)
PROPOSED_LAYER = "porposed_supermarkets"

BASELINE_FILE = (
    SCENARIO_DIR
    / "supermarket_walking_5mc_grid_baseline.csv"
)

TARGET_FILE = DATA / "target_population_grid_network.gpkg"
REFERENCE_FILE = DATA / "reference_population_grid_network.gpkg"
WALK_GRAPH_FILE = DATA / "walking_network.graphml"

AMENITIES_FILE = (
    DATA / "amenities" / "processed"
    / "amenities_snapped_to_networks.gpkg"
)

BOUNDARY_FILE = DATA / "study_neighborhoods.gpkg"

OUTPUT_DIR = SCENARIO_DIR / "intervention"
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:28992"

WALKING_SPEED_KMH = 4.8
T_MAX_MIN = 5.0
EPSILON = 0.01

MAX_DISTANCE_M = (
    WALKING_SPEED_KMH * 1000 / 60 * T_MAX_MIN
)

BETA = -(T_MAX_MIN ** 2) / np.log(EPSILON)

print("Maximum walking distance:", MAX_DISTANCE_M, "m")


# ============================================================
# 2. FUNCTIONS
# ============================================================

def gaussian_weights(distances_m):
    """Gaussian distance decay within the 5MC threshold."""

    times_min = (
        np.asarray(distances_m, dtype=float)
        / 1000
        / WALKING_SPEED_KMH
        * 60
    )

    return np.exp(-(times_min ** 2) / BETA)


def weighted_gini(accessibility, population):
    """Population-weighted within-neighborhood Gini."""

    a = np.asarray(accessibility, dtype=float)
    p = np.asarray(population, dtype=float)

    if (
        not np.isfinite(a).all()
        or not np.isfinite(p).all()
        or (a < 0).any()
        or (p <= 0).any()
    ):
        raise ValueError("Invalid Gini input.")

    order = np.argsort(a, kind="stable")
    a = a[order]
    p = p[order]

    weighted_accessibility = a * p
    total = weighted_accessibility.sum()

    if total <= 0:
        return np.nan

    cumulative_population = np.concatenate([
        [0.0],
        np.cumsum(p) / p.sum()
    ])

    cumulative_accessibility = np.concatenate([
        [0.0],
        np.cumsum(weighted_accessibility) / total
    ])

    twice_area = np.sum(
        np.diff(cumulative_population)
        * (
            cumulative_accessibility[1:]
            + cumulative_accessibility[:-1]
        )
    )

    return float(np.clip(1.0 - twice_area, 0.0, 1.0))


def calculate_afi(accessibility, population, reference):
    """Population-weighted squared accessibility shortfall."""

    if reference <= 0 or not np.isfinite(reference):
        raise ValueError("Invalid AFI reference threshold.")

    shortfall = np.maximum(
        0.0,
        (reference - accessibility) / reference
    )

    return float(
        np.average(shortfall ** 2, weights=population)
    )


def accessible_cells(frame, network_distances, amenity_snap):
    """
    Identify population cells able to reach a supermarket.

    Total distance =
        population connector +
        directed network distance +
        supermarket connector
    """

    network = (
        frame["walking_node"]
        .map(network_distances)
        .to_numpy(dtype=float)
    )

    population_snap = (
        frame["walking_snap_distance_m"]
        .to_numpy(dtype=float)
    )

    total = network + population_snap + amenity_snap

    reachable = (
        np.isfinite(total)
        & (total <= MAX_DISTANCE_M)
    )

    return reachable, total


def indicators(frame, coverage_col, access_col, reference):
    """Calculate the four neighborhood indicators."""

    population = frame["population"].to_numpy(dtype=float)
    coverage = frame[coverage_col].to_numpy(dtype=float)
    access = frame[access_col].to_numpy(dtype=float)

    return {
        "coverage_pct": (
            100 * np.average(coverage, weights=population)
        ),
        "e2sfca_x1000": (
            1000 * np.average(access, weights=population)
        ),
        "gini": weighted_gini(access, population),
        "afi": calculate_afi(access, population, reference)
    }


# ============================================================
# 3. LOAD AND VALIDATE BASELINE
# ============================================================

for path in [
    PROPOSED_FILE,
    BASELINE_FILE,
    TARGET_FILE,
    REFERENCE_FILE,
    WALK_GRAPH_FILE,
    AMENITIES_FILE,
    BOUNDARY_FILE
]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

target = gpd.read_file(
    TARGET_FILE,
    layer="target_population_grid_network"
).to_crs(CRS)

reference = gpd.read_file(
    REFERENCE_FILE,
    layer="reference_population_grid_network"
).to_crs(CRS)

baseline = pd.read_csv(
    BASELINE_FILE,
    dtype={"grid_id": str}
)

target["grid_id"] = target["grid_id"].astype(str)

if not baseline["grid_id"].is_unique:
    raise ValueError("Duplicate baseline grid IDs.")

if not target["grid_id"].is_unique:
    raise ValueError("Duplicate target grid IDs.")

required_baseline = [
    "grid_id",
    "supermarket_5mc_coverage",
    "supermarket_5mc_raw"
]

missing = [
    col for col in required_baseline
    if col not in baseline.columns
]

if missing:
    raise ValueError(
        f"Baseline is missing columns: {missing}"
    )

target = target.merge(
    baseline[required_baseline],
    on="grid_id",
    how="left",
    validate="one_to_one"
)

target = target.reset_index(drop=True)

if target[required_baseline[1:]].isna().any().any():
    raise ValueError("Missing 5MC baseline values.")

target["coverage_baseline"] = (
    pd.to_numeric(target["supermarket_5mc_coverage"])
    .astype(int)
)

target["access_baseline"] = pd.to_numeric(
    target["supermarket_5mc_raw"]
)

if not target["coverage_baseline"].isin([0, 1]).all():
    raise ValueError("Baseline coverage must be 0 or 1.")

if (target["access_baseline"] < 0).any():
    raise ValueError("Negative baseline accessibility found.")


# ============================================================
# 4. LOAD PENDRECHT BOUNDARY AND PROPOSED SITES
# ============================================================

boundaries = gpd.read_file(
    BOUNDARY_FILE,
    layer="study_neighborhoods"
).to_crs(CRS)

pendrecht_boundary = boundaries.loc[
    boundaries["neighborhood"] == "Pendrecht"
].copy()

if len(pendrecht_boundary) != 1:
    raise ValueError("Pendrecht boundary not found uniquely.")

boundary = pendrecht_boundary.geometry.iloc[0]

# Read the EXACT layer of the supplied two-point GeoPackage.
# Its CRS is EPSG:3857; it will be converted to EPSG:28992 below.
proposed = gpd.read_file(PROPOSED_FILE, layer=PROPOSED_LAYER)

if proposed.crs is None:
    raise ValueError("Proposed sites have no CRS.")

print(f"Reading intervention sites from: {PROPOSED_FILE}")
print(f"GeoPackage layer: {PROPOSED_LAYER}")
print(f"Original CRS: {proposed.crs}")
proposed = proposed.to_crs(CRS).reset_index(drop=True)

if len(proposed) != 2:
    raise ValueError(
        f"Expected exactly 2 proposed supermarkets; "
        f"found {len(proposed)}."
    )

if not proposed.geometry.geom_type.eq("Point").all():
    raise ValueError("Both proposed sites must be points.")

if proposed.geometry.is_empty.any() or proposed.geometry.isna().any():
    raise ValueError("Empty or missing proposed supermarket geometry.")

if not proposed.geometry.apply(boundary.covers).all():
    raise ValueError(
        "One or both proposed supermarkets are outside Pendrecht."
    )

proposed["amenity_id"] = [
    "hypothetical_supermarket_1",
    "hypothetical_supermarket_2"
]

proposed["name"] = [
    "Hypothetical supermarket 1",
    "Hypothetical supermarket 2"
]

print("\nProposed supermarket coordinates (RD New):")

for _, site in proposed.iterrows():
    print(
        site["name"],
        round(site.geometry.x, 2),
        round(site.geometry.y, 2)
    )


# ============================================================
# 5. LOAD WALKING NETWORK AND SNAP NEW SUPERMARKETS
# ============================================================

print("\nLoading walking network...")

G = ox.load_graphml(WALK_GRAPH_FILE)

if gpd.GeoSeries(
    [], crs=G.graph["crs"]
).crs.to_epsg() != 28992:
    raise ValueError("Walking graph is not EPSG:28992.")

nodes, snap_distances = ox.distance.nearest_nodes(
    G,
    X=proposed.geometry.x.to_numpy(),
    Y=proposed.geometry.y.to_numpy(),
    return_dist=True
)

proposed["walk_node"] = np.asarray(nodes, dtype=int)
proposed["walk_snap_m"] = np.asarray(
    snap_distances, dtype=float
)

if (proposed["walk_snap_m"] >= MAX_DISTANCE_M).any():
    raise ValueError(
        "A proposed supermarket is at least 400 m "
        "from its nearest walking-network node."
    )

# Reverse directed network:
# distances calculated FROM population nodes TO supermarkets.
G_reverse = G.reverse(copy=False)


# ============================================================
# 6. CALCULATE INCREMENTAL ACCESSIBILITY
# ============================================================

target["coverage_intervention"] = (
    target["coverage_baseline"].copy()
)

target["access_intervention"] = (
    target["access_baseline"].copy()
)

target["access_gain"] = 0.0

ppr_results = []

reference_population = (
    reference["population"].to_numpy(dtype=float)
)

for _, site in proposed.iterrows():

    print("\nCalculating:", site["name"])

    node = int(site["walk_node"])
    amenity_snap = float(site["walk_snap_m"])

    network_cutoff = MAX_DISTANCE_M - amenity_snap

    network_distances = nx.single_source_dijkstra_path_length(
        G_reverse,
        source=node,
        cutoff=network_cutoff,
        weight="length"
    )

    # E2SFCA STEP 1: provider-to-population ratio.
    ref_reachable, ref_distances = accessible_cells(
        reference,
        network_distances,
        amenity_snap
    )

    weighted_demand = np.sum(
        reference_population[ref_reachable]
        * gaussian_weights(
            ref_distances[ref_reachable]
        )
    )

    ppr = (
        1.0 / weighted_demand
        if weighted_demand > 0
        else 0.0
    )

    # E2SFCA STEP 2: accessibility contribution.
    reachable, distances = accessible_cells(
        target,
        network_distances,
        amenity_snap
    )

    additional_access = np.zeros(len(target), dtype=float)

    additional_access[reachable] = (
        ppr * gaussian_weights(distances[reachable])
    )

    target["access_intervention"] += additional_access
    target["access_gain"] += additional_access

    # Binary coverage is independent of PPR.
    target.loc[
        reachable,
        "coverage_intervention"
    ] = 1

    ppr_results.append({
        "amenity_id": site["amenity_id"],
        "name": site["name"],
        "walk_node": node,
        "walk_snap_m": amenity_snap,
        "weighted_demand": weighted_demand,
        "ppr": ppr,
        "reachable_reference_cells": int(ref_reachable.sum()),
        "reachable_target_cells": int(reachable.sum())
    })

    print("Weighted demand:", weighted_demand)
    print("PPR:", ppr)
    print("Reachable target cells:", reachable.sum())

if (
    target["access_intervention"]
    < target["access_baseline"] - 1e-12
).any():
    raise ValueError("Accessibility unexpectedly decreased.")

if (
    target["coverage_intervention"]
    < target["coverage_baseline"]
).any():
    raise ValueError("Coverage unexpectedly decreased.")


# ============================================================
# 7. CALCULATE ACCESSIBILITY AND EQUITY INDICATORS
# ============================================================

# IMPORTANT:
# The AFI reference is the ORIGINAL study-area population-
# weighted mean 5MC accessibility. It is NOT recalculated
# after adding the new supermarkets.

afi_reference = float(
    np.average(
        target["access_baseline"].to_numpy(dtype=float),
        weights=target["population"].to_numpy(dtype=float)
    )
)

if afi_reference <= 0:
    raise ValueError("Invalid baseline AFI reference.")

pendrecht = target.loc[
    (target["district"] == "Charlois")
    & (target["neighborhood"] == "Pendrecht")
].copy()

if pendrecht.empty:
    raise ValueError("No Pendrecht grid cells found.")

baseline_results = indicators(
    pendrecht,
    "coverage_baseline",
    "access_baseline",
    afi_reference
)

intervention_results = indicators(
    pendrecht,
    "coverage_intervention",
    "access_intervention",
    afi_reference
)

# Check consistency with your previously reported baseline.
expected_baseline = {
    "coverage_pct": 18.87,
    "e2sfca_x1000": 0.31,
    "gini": 0.93,
    "afi": 0.85
}

for indicator, expected in expected_baseline.items():

    observed = baseline_results[indicator]

    tolerance = (
        0.10 if indicator == "coverage_pct"
        else 0.02
    )

    if not np.isfinite(observed) or abs(
        observed - expected
    ) > tolerance:
        raise ValueError(
            f"Baseline validation failed for {indicator}. "
            f"Expected approximately {expected}, "
            f"calculated {observed:.6f}. "
            "Check that the saved 5MC baseline matches "
            "the original analysis."
        )

comparison = pd.DataFrame([
    {"scenario": "Baseline", **baseline_results},
    {"scenario": "Two supermarkets added",
     **intervention_results}
])

change = {
    key: intervention_results[key] - baseline_results[key]
    for key in baseline_results
}

comparison = pd.concat(
    [
        comparison,
        pd.DataFrame([{
            "scenario": "Absolute change",
            **change
        }])
    ],
    ignore_index=True
)

comparison.to_csv(
    OUTPUT_DIR / "pendrecht_5mc_intervention_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("PENDRECHT: BASELINE VS TWO NEW SUPERMARKETS")
print("=" * 65)
print(comparison.to_string(index=False))
print("Fixed AFI reference:", afi_reference)


# ============================================================
# 8. EXPORT GRID RESULTS
# ============================================================

grid_columns = [
    "grid_id",
    "district",
    "neighborhood",
    "population",
    "coverage_baseline",
    "coverage_intervention",
    "access_baseline",
    "access_intervention",
    "access_gain"
]

target[grid_columns].to_csv(
    OUTPUT_DIR / "supermarket_5mc_intervention_grid.csv",
    index=False
)

pendrecht_grid = target.loc[
    (target["district"] == "Charlois")
    & (target["neighborhood"] == "Pendrecht"),
    grid_columns + ["geometry"]
].copy()

grid_gpkg = (
    OUTPUT_DIR / "pendrecht_5mc_intervention_grid.gpkg"
)

if grid_gpkg.exists():
    grid_gpkg.unlink()

pendrecht_grid.to_file(
    grid_gpkg,
    layer="pendrecht_5mc_intervention_grid",
    driver="GPKG"
)

pd.DataFrame(ppr_results).to_csv(
    OUTPUT_DIR / "new_supermarket_ppr.csv",
    index=False
)


# ============================================================
# 9. EXPORT COMBINED SUPERMARKET DATASET
# ============================================================

amenities = gpd.read_file(
    AMENITIES_FILE,
    layer="amenities_snapped"
).to_crs(CRS)

existing = amenities.loc[
    amenities["amenity_type"] == "supermarket",
    [
        "amenity_id",
        "amenity_type",
        "name",
        "walk_node",
        "walk_snap_m",
        "geometry"
    ]
].copy()

existing["status"] = "Existing"

new = proposed[
    [
        "amenity_id",
        "name",
        "walk_node",
        "walk_snap_m",
        "geometry"
    ]
].copy()

new["amenity_type"] = "supermarket"
new["status"] = "Hypothetical"

supermarkets_scenario = gpd.GeoDataFrame(
    pd.concat(
        [existing, new],
        ignore_index=True
    ),
    geometry="geometry",
    crs=CRS
)

scenario_gpkg = (
    OUTPUT_DIR / "supermarkets_with_intervention.gpkg"
)

if scenario_gpkg.exists():
    scenario_gpkg.unlink()

supermarkets_scenario.to_file(
    scenario_gpkg,
    layer="supermarkets_scenario",
    driver="GPKG"
)


# ============================================================
# 10. GENERATE THE TWO UPDATED GRID-CELL MAPS
# ============================================================

# The cartographic style matches the existing 5MC maps in
# 25_pendrecht_supermarket_5mc.py and the thesis (Figure 7.1).
# A SHARED baseline/intervention color scale makes comparisons fair.
COVERED_COLOR = "#245175"
UNCOVERED_COLOR = "#e1bb59"
NEW_SITE_COLOR = "#0072B2"
ACCESS_CMAP = plt.get_cmap("cividis_r")

pendrecht_grid["access_baseline_plot"] = (
    pendrecht_grid["access_baseline"] * 1000.0
)
pendrecht_grid["access_intervention_plot"] = (
    pendrecht_grid["access_intervention"] * 1000.0
)

access_vmax = max(
    1e-12,
    float(pendrecht_grid[[
        "access_baseline_plot",
        "access_intervention_plot",
    ]].max().max()),
)
access_norm = Normalize(vmin=0.0, vmax=access_vmax)

xmin, ymin, xmax, ymax = boundary.bounds
MARGIN_M = 100


def format_map(ax):
    pendrecht_boundary.boundary.plot(
        ax=ax, color="black", linewidth=1.1,
    )
    # The dots mark both hypothetical sites from the supplied GPKG.
    ax.scatter(
        proposed.geometry.x, proposed.geometry.y,
        marker="*", s=75, color=NEW_SITE_COLOR,
        edgecolors="white", linewidths=0.9, zorder=10,
    )
    ax.set_xlim(xmin - MARGIN_M, xmax + MARGIN_M)
    ax.set_ylim(ymin - MARGIN_M, ymax + MARGIN_M)
    ax.set_aspect("equal")
    ax.set_axis_off()


def draw_coverage(ax):
    for flag, color in [(0, UNCOVERED_COLOR), (1, COVERED_COLOR)]:
        subset = pendrecht_grid.loc[
            pendrecht_grid["coverage_intervention"] == flag
        ]
        if not subset.empty:
            subset.plot(ax=ax, color=color, edgecolor="none")

    format_map(ax)
    ax.set_title("5MC supermarket coverage\nAfter intervention",
                 fontsize=11, fontweight="bold")
    ax.legend(
        handles=[
            Patch(facecolor=COVERED_COLOR, label="Within 5 minutes"),
            Patch(facecolor=UNCOVERED_COLOR, label="Beyond 5 minutes"),
            plt.Line2D([], [], linestyle="none", marker="*", markersize=11,
                       markerfacecolor=NEW_SITE_COLOR, markeredgecolor="white",
                       label="New supermarket"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.13),
        frameon=False, fontsize=9,
    )


def draw_accessibility(ax, fig):
    pendrecht_grid.plot(
        ax=ax, column="access_intervention_plot",
        cmap=ACCESS_CMAP, norm=access_norm, edgecolor="none",
    )
    format_map(ax)
    ax.set_title("5MC E2SFCA accessibility\nAfter intervention",
                 fontsize=11, fontweight="bold")

    sm = plt.cm.ScalarMappable(norm=access_norm, cmap=ACCESS_CMAP)
    sm.set_array([])
    cb = fig.colorbar(
        sm, ax=ax, orientation="horizontal",
        fraction=0.045, pad=0.07, shrink=0.85,
    )
    cb.set_label("Raw E2SFCA accessibility (×1,000)", fontsize=9)


# One two-panel PDF + PNG, ready for insertion in the thesis.
fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
draw_coverage(axes[0])
draw_accessibility(axes[1], fig)
fig.subplots_adjust(left=0.03, right=0.97, top=0.87,
                    bottom=0.16, wspace=0.12)

combined_base = (
    FIGURE_DIR / "pendrecht_supermarket_5mc_intervention_grid_maps"
)
fig.savefig(combined_base.with_suffix(".pdf"), bbox_inches="tight",
            pad_inches=0.12)
fig.savefig(combined_base.with_suffix(".png"), bbox_inches="tight",
            pad_inches=0.12, dpi=300)
plt.close(fig)

# Also export the two individual grid-cell figures in PDF and PNG.
fig_cov, ax_cov = plt.subplots(figsize=(6.0, 5.6))
draw_coverage(ax_cov)
fig_cov.subplots_adjust(left=0.03, right=0.97, top=0.89, bottom=0.14)
coverage_map = FIGURE_DIR / "pendrecht_5mc_coverage_after_intervention"
fig_cov.savefig(coverage_map.with_suffix(".pdf"), bbox_inches="tight",
                pad_inches=0.12)
fig_cov.savefig(coverage_map.with_suffix(".png"), bbox_inches="tight",
                pad_inches=0.12, dpi=300)
plt.close(fig_cov)

fig_acc, ax_acc = plt.subplots(figsize=(6.0, 5.6))
draw_accessibility(ax_acc, fig_acc)
fig_acc.subplots_adjust(left=0.03, right=0.97, top=0.89, bottom=0.14)
access_map = FIGURE_DIR / "pendrecht_5mc_accessibility_after_intervention"
fig_acc.savefig(access_map.with_suffix(".pdf"), bbox_inches="tight",
                pad_inches=0.12)
fig_acc.savefig(access_map.with_suffix(".png"), bbox_inches="tight",
                pad_inches=0.12, dpi=300)
plt.close(fig_acc)

print("\nUPDATED PENDRECHT 5MC VALUES (after two supermarkets):")
print(f"5MC population coverage:  {intervention_results['coverage_pct']:.2f}%")
print(f"E2SFCA score (×1,000):  {intervention_results['e2sfca_x1000']:.4f}")
print(f"Within-neighborhood Gini: {intervention_results['gini']:.4f}")
print(f"AFI (fixed reference):    {intervention_results['afi']:.4f}")

# ============================================================
# 11. FINISHED
# ============================================================

print("\nAll outputs saved to:")
print(OUTPUT_DIR)
print("\nMaps:")
print(combined_base.with_suffix(".pdf"))
print(coverage_map.with_suffix(".pdf"))
print(access_map.with_suffix(".pdf"))
print("\nAnalysis complete.")
