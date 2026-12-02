
# -*- coding: utf-8 -*-
"""
22_sensitivity_analysis.py

Sensitivity analysis for the X-minute city thesis.

Parameters:
1. X-minute threshold
2. Gaussian distance-decay boundary weight
3. Walking speed
4. Cycling speed
5. AFI sufficiency threshold

Methodology:
- Original two-step E2SFCA
- Supply = 1 per amenity
- Directed walking and cycling networks
- Original cycling-network snap corrections
- Population-weighted accessibility and coverage
- Squared relative shortfall AFI
- District and neighborhood aggregation

Network distances are cached to avoid repeated routing.

All sensitivity outputs are saved separately.
Original baseline outputs remain unchanged.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# 1. FILE LOCATIONS AND SETTINGS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

accessibility_dir = data_dir / "accessibility_results"

sensitivity_dir = (
    accessibility_dir / "sensitivity_analysis"
)

cache_dir = sensitivity_dir / "distance_cache"
grid_dir = sensitivity_dir / "grid_scores"
figure_dir = sensitivity_dir / "figures"

for folder in [
    sensitivity_dir,
    cache_dir,
    grid_dir,
    figure_dir,
]:
    folder.mkdir(parents=True, exist_ok=True)


amenity_file = (
    data_dir / "amenities" / "processed"
    / "amenities_snapped_to_networks.gpkg"
)

network_files = {
    "walking": data_dir / "walking_network.graphml",
    "cycling": data_dir / "cycling_network.graphml",
}

cycling_corrections_file = (
    accessibility_dir
    / "cycling_snap_corrections_baseline.csv"
)


# ============================================================
# 2. BASELINE AND SENSITIVITY PARAMETERS
# ============================================================

MODES = ["walking", "cycling"]

DISTRICTS = [
    "Charlois",
    "Hillegersberg-Schiebroek",
]

BASE_SPEED = {
    "walking": 4.8,
    "cycling": 15.0,
}

BASE_TIME = 15.0
BASE_EPSILON = 0.01

XMC_VALUES = [
    5, 10, 15, 20, 30
]

DECAY_VALUES = [
    0.005, 0.01, 0.02, 0.05, 0.1, 0.2
]

SPEED_VALUES = {
    "walking": [
        2.4, 3.6, 4.8, 6.0, 7.2
    ],
    "cycling": [
        7.5, 11.25, 15.0, 18.75, 22.5
    ],
}

AFI_FRACTIONS = [
    0.50, 0.75, 1.00, 1.25, 1.50
]

SELECTED_AMENITIES = [
    "supermarket",
    "primary_school",
    "gp",
]

AMENITY_LABELS = {
    "supermarket": "Supermarket",
    "primary_school": "Primary school",
    "gp": "General practitioner",
    "hospital": "Hospital",
}

# Both original baselines were validated successfully.
BASELINE_CHECK_ONLY = False

VALIDATION_RTOL = 1e-6
VALIDATION_ATOL = 1e-11


# ============================================================
# 3. VISUALIZATION SETTINGS
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "pdf.fonttype": 42,
    "savefig.dpi": 250,
})

# Strong, contrasting district colors.
COLOR_CHARLOIS = "#0072B2"
COLOR_HS = "#D55E00"

district_colors = {
    "Charlois": COLOR_CHARLOIS,
    "Hillegersberg-Schiebroek": COLOR_HS,
}

# Walking and cycling line styles.
LINESTYLE_WALKING = "-"
LINESTYLE_CYCLING = "--"

# Distinct colors, markers and line styles
# for the XMC threshold figure.
XMC_STYLES = {
    "supermarket": {
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "primary_school": {
        "color": "#6A3D9A",
        "marker": "s",
        "linestyle": "--",
    },
    "gp": {
        "color": "#D55E00",
        "marker": "^",
        "linestyle": "-.",
    },
    "hospital": {
        "color": "#C2185B",
        "marker": "D",
        "linestyle": ":",
    },
}


# ============================================================
# 4. LOAD INPUT DATA
# ============================================================

target = gpd.read_file(
    data_dir / "target_population_grid_network.gpkg",
    layer="target_population_grid_network",
).reset_index(drop=True)

reference = gpd.read_file(
    data_dir / "reference_population_grid_network.gpkg",
    layer="reference_population_grid_network",
).reset_index(drop=True)

amenities = gpd.read_file(
    amenity_file,
    layer="amenities_snapped",
).reset_index(drop=True)

target["grid_id"] = target["grid_id"].astype(str)
reference["grid_id"] = reference["grid_id"].astype(str)
amenities["amenity_type"] = (
    amenities["amenity_type"].astype(str)
)

if len(target) != 1185:
    raise ValueError(
        f"Expected 1185 target grid cells, found {len(target)}."
    )

if target["grid_id"].duplicated().any():
    raise ValueError("Duplicate target grid IDs.")

if reference["grid_id"].duplicated().any():
    raise ValueError("Duplicate reference grid IDs.")

if amenities["amenity_id"].duplicated().any():
    raise ValueError("Duplicate amenity IDs.")

population = target["population"].to_numpy(dtype=float)

reference_population = (
    reference["population"].to_numpy(dtype=float)
)

if (
    not np.isfinite(population).all()
    or (population <= 0).any()
):
    raise ValueError("Invalid target population values.")

if (
    not np.isfinite(reference_population).all()
    or (reference_population <= 0).any()
):
    raise ValueError("Invalid reference population values.")


# ============================================================
# 5. LOAD ORIGINAL RAW ACCESSIBILITY BASELINES
# ============================================================

saved_baseline = {}

for mode in MODES:

    baseline_file = (
        accessibility_dir
        / f"{mode}_accessibility_raw_baseline.csv"
    )

    baseline = pd.read_csv(
        baseline_file,
        dtype={"grid_id": str},
    )

    if baseline["grid_id"].duplicated().any():
        raise ValueError(
            f"Duplicate baseline IDs for {mode}."
        )

    saved_baseline[mode] = (
        baseline.set_index("grid_id")
    )

amenity_types = list(
    saved_baseline["walking"].columns
)

if len(amenity_types) != 21:
    raise ValueError("Expected 21 amenity types.")

if set(amenity_types) != set(
    saved_baseline["cycling"].columns
):
    raise ValueError(
        "Walking and cycling baseline amenities differ."
    )

if set(amenity_types) != set(
    amenities["amenity_type"].unique()
):
    raise ValueError(
        "Amenity types do not match input data."
    )

amenity_column = {
    amenity: position
    for position, amenity in enumerate(amenity_types)
}

print("Target cells:", len(target))
print("Reference cells:", len(reference))
print("Amenity locations:", len(amenities))
print("Amenity types:", len(amenity_types))


# ============================================================
# 6. APPLY ORIGINAL CYCLING SNAP CORRECTIONS
# ============================================================

if not cycling_corrections_file.exists():
    raise FileNotFoundError(
        "Missing cycling correction file:\n"
        f"{cycling_corrections_file}"
    )

cycling_corrections = pd.read_csv(
    cycling_corrections_file,
    dtype={"record_id": str},
)

required_columns = {
    "dataset",
    "record_id",
    "old_node",
    "old_snap_m",
    "new_node",
    "new_snap_m",
}

if not required_columns.issubset(
    cycling_corrections.columns
):
    raise ValueError(
        "Cycling correction CSV has missing columns."
    )

if cycling_corrections.duplicated(
    ["dataset", "record_id"]
).any():
    raise ValueError("Duplicate cycling corrections.")

if not set(cycling_corrections["dataset"]).issubset(
    {"target", "reference", "amenity"}
):
    raise ValueError("Unexpected correction dataset.")


def apply_cycling_corrections(
    frame,
    dataset,
    id_column,
    node_column,
    snap_column,
):

    changes = cycling_corrections.loc[
        cycling_corrections["dataset"] == dataset
    ].copy()

    if changes.empty:
        print(f"{dataset}: no cycling corrections.")
        return

    current_ids = frame[
        id_column
    ].astype(str)

    missing_ids = (
        set(changes["record_id"])
        - set(current_ids)
    )

    if missing_ids:
        raise ValueError(
            f"{dataset}: {len(missing_ids)} correction "
            "IDs were not found."
        )

    mask = current_ids.isin(
        changes["record_id"]
    )

    ordered = (
        changes
        .set_index("record_id")
        .loc[current_ids.loc[mask].tolist()]
    )

    input_nodes = frame.loc[
        mask, node_column
    ].to_numpy(dtype=np.int64)

    old_nodes = ordered[
        "old_node"
    ].to_numpy(dtype=np.int64)

    input_snaps = frame.loc[
        mask, snap_column
    ].to_numpy(dtype=float)

    old_snaps = ordered[
        "old_snap_m"
    ].to_numpy(dtype=float)

    if not np.array_equal(
        input_nodes, old_nodes
    ):
        raise ValueError(
            f"{dataset}: original cycling nodes "
            "do not match saved corrections."
        )

    if not np.allclose(
        input_snaps,
        old_snaps,
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(
            f"{dataset}: original cycling snap "
            "distances do not match saved corrections."
        )

    frame.loc[
        mask, node_column
    ] = ordered[
        "new_node"
    ].to_numpy(dtype=np.int64)

    frame.loc[
        mask, snap_column
    ] = ordered[
        "new_snap_m"
    ].to_numpy(dtype=float)

    print(
        f"{dataset}: applied {len(ordered)} "
        "original cycling corrections."
    )


apply_cycling_corrections(
    target,
    "target",
    "grid_id",
    "cycling_node",
    "cycling_snap_distance_m",
)

apply_cycling_corrections(
    reference,
    "reference",
    "grid_id",
    "cycling_node",
    "cycling_snap_distance_m",
)

apply_cycling_corrections(
    amenities,
    "amenity",
    "amenity_id",
    "cycle_node",
    "cycle_snap_m",
)


# ============================================================
# 7. DEFINE ONE-AT-A-TIME SCENARIOS
# ============================================================

def make_scenarios(mode):

    scenarios = [{
        "parameter": "baseline",
        "value": 0.0,
        "time": BASE_TIME,
        "speed": BASE_SPEED[mode],
        "epsilon": BASE_EPSILON,
    }]

    for minutes in XMC_VALUES:

        scenarios.append({
            "parameter": "xmc_threshold",
            "value": float(minutes),
            "time": float(minutes),
            "speed": BASE_SPEED[mode],
            "epsilon": BASE_EPSILON,
        })

    for epsilon in DECAY_VALUES:

        scenarios.append({
            "parameter": "distance_decay",
            "value": float(epsilon),
            "time": BASE_TIME,
            "speed": BASE_SPEED[mode],
            "epsilon": float(epsilon),
        })

    for speed in SPEED_VALUES[mode]:

        scenarios.append({
            "parameter": f"{mode}_speed",
            "value": float(speed),
            "time": BASE_TIME,
            "speed": float(speed),
            "epsilon": BASE_EPSILON,
        })

    return scenarios


def scenario_key(scenario):

    return (
        scenario["parameter"],
        scenario["value"],
    )


def scenario_applies(scenario, amenity_type):

    if (
        scenario["parameter"] == "xmc_threshold"
        and scenario["value"] == 30.0
        and amenity_type != "hospital"
    ):
        return False

    return True


def maximum_distance(mode, amenity_type):

    scenarios = [
        scenario
        for scenario in make_scenarios(mode)
        if scenario_applies(
            scenario, amenity_type
        )
    ]

    return max(
        scenario["speed"]
        * 1000.0 / 60.0
        * scenario["time"]
        for scenario in scenarios
    )


# ============================================================
# 8. NETWORK-NODE LOOKUPS
# ============================================================

def mode_columns(mode):

    if mode == "walking":

        return (
            "walking_node",
            "walking_snap_distance_m",
            "walk_node",
            "walk_snap_m",
        )

    return (
        "cycling_node",
        "cycling_snap_distance_m",
        "cycle_node",
        "cycle_snap_m",
    )


def make_node_lookup(
    frame, node_column, snap_column
):

    lookup = {}

    for node, group in frame.groupby(
        node_column, sort=False
    ):

        lookup[int(node)] = (
            group.index.to_numpy(dtype=np.int32),
            group[snap_column].to_numpy(
                dtype=float
            ),
        )

    return lookup


# ============================================================
# 9. DISTANCE-CACHE MANAGEMENT
# ============================================================

def input_signature(mode):

    paths = [
        network_files[mode],
        amenity_file,
        data_dir / "target_population_grid_network.gpkg",
        data_dir / "reference_population_grid_network.gpkg",
    ]

    if mode == "cycling":
        paths.append(cycling_corrections_file)

    metadata = []

    for path in paths:

        stat = path.stat()

        metadata.append((
            str(path),
            stat.st_size,
            stat.st_mtime_ns,
        ))

    cache_version = (
        2 if mode == "cycling" else 1
    )

    metadata.append((
        "cache_version", cache_version
    ))

    encoded = json.dumps(
        metadata,
        sort_keys=True,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()[:16]


def cache_filename(mode, amenity_type):

    signature = input_signature(mode)

    return (
        cache_dir
        / f"{mode}_{amenity_type}_{signature}.npz"
    )


def combine_chunks(chunks, dtype):

    if not chunks:
        return np.empty(0, dtype=dtype)

    return np.concatenate(
        chunks
    ).astype(dtype, copy=False)


# ============================================================
# 10. BUILD NETWORK-DISTANCE CACHE
# ============================================================

def build_distance_cache(
    mode,
    amenity_type,
    reverse_graph,
    target_nodes,
    reference_nodes,
):

    subset = amenities.loc[
        amenities["amenity_type"] == amenity_type
    ].reset_index(drop=True)

    (
        _,
        _,
        amenity_node_col,
        amenity_snap_col,
    ) = mode_columns(mode)

    limit = maximum_distance(
        mode, amenity_type
    )

    ref_i_chunks = []
    ref_a_chunks = []
    ref_d_chunks = []

    target_i_chunks = []
    target_a_chunks = []
    target_d_chunks = []

    for amenity_index, amenity in subset.iterrows():

        amenity_node = int(
            amenity[amenity_node_col]
        )

        amenity_snap = float(
            amenity[amenity_snap_col]
        )

        cutoff = limit - amenity_snap

        if cutoff <= 0:
            continue

        distances = nx.single_source_dijkstra_path_length(
            reverse_graph,
            source=amenity_node,
            cutoff=cutoff,
            weight="length",
        )

        local_ref_i = []
        local_ref_d = []

        local_target_i = []
        local_target_d = []

        for node, network_distance in distances.items():

            node = int(node)

            if node in reference_nodes:

                indices, snaps = reference_nodes[node]

                total_distance = (
                    snaps
                    + network_distance
                    + amenity_snap
                )

                valid = (
                    total_distance <= limit
                )

                if np.any(valid):

                    local_ref_i.append(
                        indices[valid]
                    )

                    local_ref_d.append(
                        total_distance[valid]
                    )

            if node in target_nodes:

                indices, snaps = target_nodes[node]

                total_distance = (
                    snaps
                    + network_distance
                    + amenity_snap
                )

                valid = (
                    total_distance <= limit
                )

                if np.any(valid):

                    local_target_i.append(
                        indices[valid]
                    )

                    local_target_d.append(
                        total_distance[valid]
                    )

        ref_indices = combine_chunks(
            local_ref_i, np.int32
        )

        ref_distances = combine_chunks(
            local_ref_d, np.float64
        )

        target_indices = combine_chunks(
            local_target_i, np.int32
        )

        target_distances = combine_chunks(
            local_target_d, np.float64
        )

        ref_i_chunks.append(ref_indices)
        ref_d_chunks.append(ref_distances)

        ref_a_chunks.append(
            np.full(
                len(ref_indices),
                amenity_index,
                dtype=np.int32,
            )
        )

        target_i_chunks.append(target_indices)
        target_d_chunks.append(target_distances)

        target_a_chunks.append(
            np.full(
                len(target_indices),
                amenity_index,
                dtype=np.int32,
            )
        )

        position = amenity_index + 1

        if (
            position % 100 == 0
            or position == len(subset)
        ):
            print(
                f"  {amenity_type}: "
                f"{position}/{len(subset)} amenities"
            )

    arrays = {
        "ref_i": combine_chunks(
            ref_i_chunks, np.int32
        ),
        "ref_a": combine_chunks(
            ref_a_chunks, np.int32
        ),
        "ref_d": combine_chunks(
            ref_d_chunks, np.float64
        ),
        "target_i": combine_chunks(
            target_i_chunks, np.int32
        ),
        "target_a": combine_chunks(
            target_a_chunks, np.int32
        ),
        "target_d": combine_chunks(
            target_d_chunks, np.float64
        ),
        "n_amenities": np.array(len(subset)),
    }

    path = cache_filename(
        mode, amenity_type
    )

    np.savez_compressed(
        path, **arrays
    )

    print("Cached:", path.name)

    return arrays


def load_distance_cache(mode, amenity_type):

    path = cache_filename(
        mode, amenity_type
    )

    with np.load(
        path, allow_pickle=False
    ) as data:

        return {
            key: data[key].copy()
            for key in data.files
        }


# ============================================================
# 11. ORIGINAL TWO-STEP E2SFCA CALCULATION
# ============================================================

def calculate_e2sfca(
    pairs,
    speed,
    time_limit,
    epsilon,
):

    beta = (
        -(time_limit ** 2)
        / np.log(epsilon)
    )

    max_distance = (
        speed * 1000.0 / 60.0
        * time_limit
    )

    n_amenities = int(
        pairs["n_amenities"]
    )

    # --------------------------------------------------------
    # STEP 1: PROVIDER-TO-POPULATION RATIOS
    # --------------------------------------------------------

    within_reference = (
        pairs["ref_d"] <= max_distance
    )

    ref_indices = (
        pairs["ref_i"][within_reference]
    )

    ref_amenities = (
        pairs["ref_a"][within_reference]
    )

    ref_distances = (
        pairs["ref_d"][within_reference]
    )

    ref_times = (
        ref_distances / 1000.0
        / speed * 60.0
    )

    ref_weights = np.exp(
        -(ref_times ** 2) / beta
    )

    weighted_demand = np.bincount(
        ref_amenities,
        weights=(
            reference_population[ref_indices]
            * ref_weights
        ),
        minlength=n_amenities,
    )

    ppr = np.zeros(
        n_amenities,
        dtype=float,
    )

    positive_demand = (
        weighted_demand > 0
    )

    ppr[positive_demand] = (
        1.0 / weighted_demand[positive_demand]
    )

    # --------------------------------------------------------
    # STEP 2: TARGET-GRID ACCESSIBILITY
    # --------------------------------------------------------

    within_target = (
        pairs["target_d"] <= max_distance
    )

    target_indices = (
        pairs["target_i"][within_target]
    )

    target_amenities = (
        pairs["target_a"][within_target]
    )

    target_distances = (
        pairs["target_d"][within_target]
    )

    target_times = (
        target_distances / 1000.0
        / speed * 60.0
    )

    target_weights = np.exp(
        -(target_times ** 2) / beta
    )

    contributions = (
        target_weights
        * ppr[target_amenities]
    )

    scores = np.bincount(
        target_indices,
        weights=contributions,
        minlength=len(target),
    )

    return scores


# ============================================================
# 12. VERIFY REPRODUCTION OF ORIGINAL BASELINE
# ============================================================

def validate_baseline(mode, calculated_matrix):

    existing = saved_baseline[mode].reindex(
        target["grid_id"]
    )

    if existing[amenity_types].isna().any().any():
        raise ValueError(
            f"Missing original baseline values: {mode}"
        )

    expected = existing[
        amenity_types
    ].to_numpy(dtype=float)

    difference = np.abs(
        calculated_matrix - expected
    )

    maximum_difference = float(
        difference.max()
    )

    mismatch = ~np.isclose(
        calculated_matrix,
        expected,
        rtol=VALIDATION_RTOL,
        atol=VALIDATION_ATOL,
    )

    matches = not mismatch.any()

    print(f"\n{mode.upper()} BASELINE CHECK")

    print(
        "Maximum absolute difference:",
        f"{maximum_difference:.12g}"
    )

    print(
        "Mismatching values:",
        int(mismatch.sum()),
        "out of",
        mismatch.size,
    )

    print(
        "Affected grid cells:",
        int(mismatch.any(axis=1).sum()),
    )

    if not matches:

        counts = pd.Series(
            mismatch.sum(axis=0),
            index=amenity_types,
        )

        print("\nMismatches by amenity:")

        print(
            counts[counts > 0]
            .sort_values(ascending=False)
            .to_string()
        )

        row, col = np.unravel_index(
            np.argmax(difference),
            difference.shape,
        )

        print("\nWorst mismatch:")

        print(
            "Grid:", target.loc[row, "grid_id"]
        )

        print(
            "Amenity:", amenity_types[col]
        )

        print(
            "Original:", expected[row, col]
        )

        print(
            "Recalculated:", calculated_matrix[row, col]
        )

        raise ValueError(
            f"{mode} baseline reproduction FAILED. "
            "Do not use sensitivity results."
        )

    print("Baseline reproduction PASSED.")


# ============================================================
# 13. CALCULATE ALL ACCESSIBILITY SCENARIOS
# ============================================================

results = {}

for mode in MODES:

    print("\n" + "=" * 60)
    print(f"PROCESSING {mode.upper()}")
    print("=" * 60)

    scenarios = make_scenarios(mode)

    if BASELINE_CHECK_ONLY:
        scenarios = scenarios[:1]

    matrices = {}

    for scenario in scenarios:

        key = scenario_key(scenario)

        matrices[key] = np.zeros(
            (len(target), len(amenity_types)),
            dtype=float,
        )

        if key == ("xmc_threshold", 30.0):
            matrices[key][:] = np.nan

    (
        target_node_col,
        target_snap_col,
        _,
        _,
    ) = mode_columns(mode)

    target_nodes = make_node_lookup(
        target,
        target_node_col,
        target_snap_col,
    )

    reference_nodes = make_node_lookup(
        reference,
        target_node_col,
        target_snap_col,
    )

    reverse_graph = None

    for amenity_type in amenity_types:

        path = cache_filename(
            mode, amenity_type
        )

        if path.exists():

            pairs = load_distance_cache(
                mode, amenity_type
            )

            print(
                "Loaded cache:", path.name
            )

        else:

            if reverse_graph is None:

                print(
                    "Loading network:", mode
                )

                graph = ox.load_graphml(
                    network_files[mode]
                )

                reverse_graph = graph.reverse(
                    copy=False
                )

            pairs = build_distance_cache(
                mode,
                amenity_type,
                reverse_graph,
                target_nodes,
                reference_nodes,
            )

        column = amenity_column[
            amenity_type
        ]

        calculated_cases = {}

        for scenario in scenarios:

            if not scenario_applies(
                scenario, amenity_type
            ):
                continue

            calculation_key = (
                scenario["speed"],
                scenario["time"],
                scenario["epsilon"],
            )

            if calculation_key not in calculated_cases:

                calculated_cases[calculation_key] = (
                    calculate_e2sfca(
                        pairs,
                        speed=scenario["speed"],
                        time_limit=scenario["time"],
                        epsilon=scenario["epsilon"],
                    )
                )

            matrices[
                scenario_key(scenario)
            ][:, column] = (
                calculated_cases[calculation_key]
            )

    validate_baseline(
        mode,
        matrices[("baseline", 0.0)],
    )

    results[mode] = matrices

    print(
        f"\n{mode.upper()} calculations complete."
    )

    if BASELINE_CHECK_ONLY:
        continue

    for scenario in scenarios:

        key = scenario_key(scenario)

        if scenario["parameter"] == "baseline":
            continue

        columns = amenity_types

        if key == ("xmc_threshold", 30.0):
            columns = ["hospital"]

        frame = pd.DataFrame(
            matrices[key],
            columns=amenity_types,
        )

        frame.insert(
            0,
            "grid_id",
            target["grid_id"],
        )

        frame = frame[
            ["grid_id"] + columns
        ]

        filename = (
            f"{mode}_"
            f"{scenario['parameter']}_"
            f"{scenario['value']:g}.csv"
        )

        frame.to_csv(
            grid_dir / filename,
            index=False,
        )


# ============================================================
# 14. STOP IF BASELINE CHECK ONLY
# ============================================================

if BASELINE_CHECK_ONLY:

    print("\n" + "=" * 60)
    print("BASELINE VALIDATION COMPLETE")
    print("=" * 60)

    print(
        "If BOTH transport modes passed, set:"
    )

    print(
        "BASELINE_CHECK_ONLY = False"
    )

else:

    # ========================================================
    # 15. AGGREGATION AND AFI FUNCTIONS
    # ========================================================

    group_indices = {
        "district": [],
        "neighborhood": [],
    }

    for district, group in target.groupby(
        "district", sort=True
    ):

        group_indices["district"].append((
            district,
            "",
            group.index.to_numpy(),
        ))

    for (
        district,
        neighborhood,
    ), group in target.groupby(
        ["district", "neighborhood"],
        sort=True,
    ):

        group_indices["neighborhood"].append((
            district,
            neighborhood,
            group.index.to_numpy(),
        ))

    if len(group_indices["district"]) != 2:
        raise ValueError("Expected 2 districts.")

    if len(group_indices["neighborhood"]) != 13:
        raise ValueError("Expected 13 neighborhoods.")


    def weighted_afi(
        scores, weights, threshold
    ):

        if (
            threshold <= 0
            or not np.isfinite(threshold)
        ):
            return np.nan

        shortfall = np.maximum(
            0.0,
            (threshold - scores) / threshold,
        ) ** 2

        return float(
            np.average(
                shortfall,
                weights=weights,
            )
        )


    # ========================================================
    # 16. CALCULATE POPULATION-WEIGHTED RESULTS
    # ========================================================

    summary_rows = []
    afi_threshold_rows = []

    for mode in MODES:

        for scenario in make_scenarios(mode):

            key = scenario_key(scenario)

            matrix = results[mode][key]

            for amenity_type in amenity_types:

                column = amenity_column[
                    amenity_type
                ]

                scores = matrix[:, column]

                if np.isnan(scores).all():
                    continue

                study_mean = float(
                    np.average(
                        scores,
                        weights=population,
                    )
                )

                for level, groups in group_indices.items():

                    for (
                        district,
                        neighborhood,
                        indices,
                    ) in groups:

                        group_scores = scores[indices]
                        weights = population[indices]

                        mean_accessibility = float(
                            np.average(
                                group_scores,
                                weights=weights,
                            )
                        )

                        coverage = float(
                            np.average(
                                group_scores > 0,
                                weights=weights,
                            )
                        )

                        afi = weighted_afi(
                            group_scores,
                            weights,
                            study_mean,
                        )

                        below_pct = (
                            100.0 * np.average(
                                group_scores < study_mean,
                                weights=weights,
                            )
                            if study_mean > 0
                            else np.nan
                        )

                        summary_rows.append({
                            "parameter": scenario["parameter"],
                            "value": scenario["value"],
                            "mode": mode,
                            "level": level,
                            "district": district,
                            "neighborhood": neighborhood,
                            "amenity_type": amenity_type,
                            "mean_accessibility": mean_accessibility,
                            "coverage": coverage,
                            "afi": afi,
                            "population_below_pct": below_pct,
                            "study_area_mean": study_mean,
                        })

        baseline_matrix = results[mode][
            ("baseline", 0.0)
        ]

        for amenity_type in amenity_types:

            column = amenity_column[
                amenity_type
            ]

            scores = baseline_matrix[:, column]

            study_mean = float(
                np.average(
                    scores,
                    weights=population,
                )
            )

            for fraction in AFI_FRACTIONS:

                threshold = (
                    fraction * study_mean
                )

                for level, groups in group_indices.items():

                    for (
                        district,
                        neighborhood,
                        indices,
                    ) in groups:

                        group_scores = scores[indices]
                        weights = population[indices]

                        afi = weighted_afi(
                            group_scores,
                            weights,
                            threshold,
                        )

                        below_pct = (
                            100.0 * np.average(
                                group_scores < threshold,
                                weights=weights,
                            )
                            if threshold > 0
                            else np.nan
                        )

                        afi_threshold_rows.append({
                            "mode": mode,
                            "level": level,
                            "district": district,
                            "neighborhood": neighborhood,
                            "amenity_type": amenity_type,
                            "reference_fraction": fraction,
                            "study_area_mean": study_mean,
                            "threshold": threshold,
                            "afi": afi,
                            "population_below_pct": below_pct,
                        })


    summary = pd.DataFrame(
        summary_rows
    )

    afi_thresholds = pd.DataFrame(
        afi_threshold_rows
    )

    summary.to_csv(
        sensitivity_dir / "sensitivity_summary.csv",
        index=False,
    )

    afi_thresholds.to_csv(
        sensitivity_dir / "afi_threshold_sensitivity.csv",
        index=False,
    )

    print("\nSensitivity summary tables saved.")


    # ========================================================
    # 17. NEIGHBORHOOD-RANK STABILITY
    # ========================================================

    rank_rows = []

    neighborhood_results = summary.loc[
        summary["level"] == "neighborhood"
    ].copy()

    for mode in MODES:

        for amenity_type in amenity_types:

            subset = neighborhood_results.loc[
                (
                    neighborhood_results["mode"]
                    == mode
                )
                & (
                    neighborhood_results["amenity_type"]
                    == amenity_type
                )
            ]

            baseline = subset.loc[
                subset["parameter"] == "baseline",
                [
                    "district",
                    "neighborhood",
                    "mean_accessibility",
                ],
            ].rename(columns={
                "mean_accessibility": "baseline_score"
            })

            for (
                parameter,
                value,
            ), group in subset.groupby(
                ["parameter", "value"]
            ):

                if parameter == "baseline":
                    continue

                merged = baseline.merge(
                    group[
                        [
                            "district",
                            "neighborhood",
                            "mean_accessibility",
                        ]
                    ],
                    on=["district", "neighborhood"],
                    validate="one_to_one",
                )

                correlation = (
                    merged["baseline_score"].corr(
                        merged["mean_accessibility"],
                        method="spearman",
                    )
                )

                rank_rows.append({
                    "mode": mode,
                    "amenity_type": amenity_type,
                    "parameter": parameter,
                    "value": value,
                    "spearman_neighborhood_rank": correlation,
                })

    rank_stability = pd.DataFrame(
        rank_rows
    )

    rank_stability.to_csv(
        sensitivity_dir
        / "neighborhood_rank_stability.csv",
        index=False,
    )


    # ========================================================
    # 18. FIGURE HELPERS
    # ========================================================

    def save_plot(fig, filename):

        fig.savefig(
            figure_dir / f"{filename}.pdf",
            bbox_inches="tight",
        )

        fig.savefig(
            figure_dir / f"{filename}.png",
            bbox_inches="tight",
            dpi=250,
        )

        plt.close(fig)

        print("Saved figure:", filename)


    def select_results(
        frame,
        parameter,
        district,
        mode,
        amenity_type,
    ):

        return frame.loc[
            (frame["parameter"] == parameter)
            & (frame["level"] == "district")
            & (frame["district"] == district)
            & (frame["mode"] == mode)
            & (
                frame["amenity_type"]
                == amenity_type
            )
        ].sort_values("value")


    def format_axis(ax):

        ax.grid(
            True,
            axis="y",
            alpha=0.25,
            linewidth=0.7,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    
    def make_mode_legend():

        handles = []

        for district in DISTRICTS:

            for mode in MODES:

                handles.append(
                    Line2D(
                        [0], [0],
                        color=district_colors[district],
                        linestyle=(
                            "-"
                            if mode == "walking"
                            else (0, (2.5, 2))
                        ),
                        marker=(
                            "o" if mode == "walking" else "s"
                        ),
                        linewidth=2.2,
                        markersize=5,
                        label=f"{district} — {mode}",
                    )
                )

        return handles

    # ========================================================
    # 19. FIGURE 1: XMC THRESHOLD SENSITIVITY
    # ========================================================

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 7),
        sharex=True,
        sharey=True,
    )

    xmc_amenities = (
        SELECTED_AMENITIES + ["hospital"]
    )

    for row, district in enumerate(DISTRICTS):

        for col, mode in enumerate(MODES):

            ax = axes[row, col]

            for amenity_type in xmc_amenities:

                subset = select_results(
                    summary,
                    "xmc_threshold",
                    district,
                    mode,
                    amenity_type,
                )

                style = XMC_STYLES[
                    amenity_type
                ]

                ax.plot(
                    subset["value"],
                    subset["coverage"] * 100,
                    color=style["color"],
                    marker=style["marker"],
                    linestyle=style["linestyle"],
                    linewidth=2.2,
                    markersize=5.0,
                    label=AMENITY_LABELS[amenity_type],
                )

            ax.axvline(
                BASE_TIME,
                color="gray",
                linestyle=":",
                linewidth=1.0,
                alpha=0.8,
            )

            ax.set_title(
                f"{district} — {mode.capitalize()}"
            )

            ax.set_xticks(XMC_VALUES)
            ax.set_ylim(0, 105)

            ax.set_xlabel(
                "XMC threshold (minutes)"
            )

            if col == 0:
                ax.set_ylabel(
                    "Population XMC coverage (%)"
                )

            format_axis(ax)

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.93]
    )

    save_plot(
        fig,
        "sensitivity_xmc_threshold",
    )


    # ========================================================
    # 20. FIGURE 2: GAUSSIAN DISTANCE DECAY
    # ========================================================

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4),
    )

    for ax, amenity_type in zip(
        axes, SELECTED_AMENITIES
    ):

        for district in DISTRICTS:

            for mode in MODES:

                subset = select_results(
                    summary,
                    "distance_decay",
                    district,
                    mode,
                    amenity_type,
                )

                line_style = (
                    "-"
                    if mode == "walking"
                    else (0, (2.5, 2))
                )

                marker_style = (
                    "o" if mode == "walking" else "s"
                )

                ax.plot(
                    subset["value"],
                    subset["mean_accessibility"] * 1000,
                    marker=marker_style,
                    markersize=4.5,
                    linewidth=2.1,
                    linestyle=line_style,
                    color=district_colors[district],
                    label=f"{district} — {mode}",
                )

        ax.set_xscale("log")

        ax.set_xticks(DECAY_VALUES)

        ax.set_xticklabels(
            [
                f"{value:g}"
                for value in DECAY_VALUES
            ],
            rotation=45,
        )

        ax.axvline(
            BASE_EPSILON,
            color="gray",
            linestyle=":",
            linewidth=1.0,
            alpha=0.8,
        )

        ax.set_title(
            AMENITY_LABELS[amenity_type]
        )

        ax.set_xlabel(
            "Gaussian boundary weight"
        )

        format_axis(ax)

    axes[0].set_ylabel(
        "Accessibility score (× 1,000)"
    )

    fig.legend(
        handles=make_mode_legend(),
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 1.04),
        handlelength=5.0,
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.86]
    )

    save_plot(
        fig,
        "sensitivity_distance_decay",
    )


    # ========================================================
    # 21. FIGURE 3: WALKING AND CYCLING SPEED
    # ========================================================

    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 7),
    )

    for row, mode in enumerate(MODES):

        for col, amenity_type in enumerate(
            SELECTED_AMENITIES
        ):

            ax = axes[row, col]

            for district in DISTRICTS:

                subset = select_results(
                    summary,
                    f"{mode}_speed",
                    district,
                    mode,
                    amenity_type,
                )

                line_style = (
                    LINESTYLE_WALKING
                    if mode == "walking"
                    else LINESTYLE_CYCLING
                )

                ax.plot(
                    subset["value"],
                    subset["mean_accessibility"] * 1000,
                    marker="o",
                    linewidth=2.2,
                    markersize=5.0,
                    linestyle=line_style,
                    color=district_colors[district],
                    label=district,
                )

            ax.axvline(
                BASE_SPEED[mode],
                color="gray",
                linestyle=":",
                linewidth=1.0,
                alpha=0.8,
            )

            ax.set_xticks(
                SPEED_VALUES[mode]
            )

            ax.set_title(
                f"{AMENITY_LABELS[amenity_type]}"
                f" — {mode.capitalize()}"
            )

            ax.set_xlabel(
                "Travel speed (km/h)"
            )

            if col == 0:
                ax.set_ylabel(
                    "Accessibility score (× 1,000)"
                )

            format_axis(ax)

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    save_plot(
        fig,
        "sensitivity_travel_speeds",
    )


    # ========================================================
    # 22. FIGURE 4: AFI SUFFICIENCY THRESHOLD
    # ========================================================

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4),
    )

    for ax, amenity_type in zip(
        axes, SELECTED_AMENITIES
    ):

        for district in DISTRICTS:

            for mode in MODES:

                subset = afi_thresholds.loc[
                    (
                        afi_thresholds["level"]
                        == "district"
                    )
                    & (
                        afi_thresholds["district"]
                        == district
                    )
                    & (
                        afi_thresholds["mode"]
                        == mode
                    )
                    & (
                        afi_thresholds["amenity_type"]
                        == amenity_type
                    )
                ].sort_values("reference_fraction")

                line_style = (
                    "-"
                    if mode == "walking"
                    else (0, (2.5, 2))
                )

                marker_style = (
                    "o" if mode == "walking" else "s"
                )

                ax.plot(
                    subset["reference_fraction"] * 100,
                    subset["afi"],
                    marker=marker_style,
                    linewidth=2.1,
                    markersize=4.5,
                    linestyle=line_style,
                    color=district_colors[district],
                    label=f"{district} — {mode}",
                )

        ax.axvline(
            100,
            color="gray",
            linestyle=":",
            linewidth=1.0,
            alpha=0.8,
        )

        ax.set_xticks(
            [50, 75, 100, 125, 150]
        )

        ax.set_ylim(bottom=0)

        ax.set_title(
            AMENITY_LABELS[amenity_type]
        )

        ax.set_xlabel(
            "Sufficiency threshold (%)"
        )

        format_axis(ax)

    axes[0].set_ylabel(
        "Accessibility Fairness Index"
    )

    fig.legend(
        handles=make_mode_legend(),
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 1.04),
        handlelength=5.0,
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.86]
    )

    save_plot(
        fig,
        "sensitivity_afi_threshold",
    )


    # ========================================================
    # 23. COMPLETION
    # ========================================================

    print("\n" + "=" * 60)
    print("SENSITIVITY ANALYSIS COMPLETE")
    print("=" * 60)

    print(
        "Results:", sensitivity_dir
    )

    print(
        "Grid-cell CSVs:", grid_dir
    )

    print(
        "Figures:", figure_dir
    )

    print("\nGenerated four main figures:")
    print("1. XMC threshold")
    print("2. Gaussian distance decay")
    print("3. Walking and cycling speeds")
    print("4. AFI sufficiency threshold")

    print(
        "\nOriginal baseline files were not modified."
    )
