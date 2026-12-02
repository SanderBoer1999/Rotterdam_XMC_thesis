# -*- coding: utf-8 -*-
"""
Created on Tue Oct  6 11:07:25 2026

@author: sande
"""

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox

# ============================================================
# 1. FILE LOCATIONS
# ============================================================

data_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed"
)

amenity_dir = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\amenities\processed"
)

# Population datasets
target_pop_file = data_dir / "target_population_grid_network.gpkg"
reference_pop_file = data_dir / "reference_population_grid_network.gpkg"

# Amenity dataset
amenities_file = amenity_dir / "amenities_snapped_to_networks.gpkg"

# Transport networks
walking_graph_file = data_dir / "walking_network.graphml"
cycling_graph_file = data_dir / "cycling_network.graphml"

# Accessibility analysis output folder
output_dir = data_dir / "accessibility_results"
output_dir.mkdir(exist_ok=True)

# ============================================================
# 2. BASELINE ACCESSIBILITY PARAMETERS
# ============================================================

walking_speed_kmh = 4.8
cycling_speed_kmh = 15.0

t_max_min = 15.0
epsilon = 0.01

# ============================================================
# 3. LOAD TARGET POPULATION
# ============================================================

target = gpd.read_file(
    target_pop_file,
    layer="target_population_grid_network"
)

target = target[
    [
        "grid_id",
        "neighborhood",
        "district",
        "population",
        "walking_node",
        "walking_snap_distance_m",
        "cycling_node",
        "cycling_snap_distance_m",
        "geometry",
    ]
].copy()

# ============================================================
# 4. LOAD REFERENCE POPULATION
# ============================================================

reference = gpd.read_file(
    reference_pop_file,
    layer="reference_population_grid_network"
)

reference = reference[
    [
        "grid_id",
        "population",
        "walking_node",
        "walking_snap_distance_m",
        "cycling_node",
        "cycling_snap_distance_m",
        "geometry",
    ]
].copy()

# ============================================================
# 5. LOAD AMENITIES
# ============================================================

amenities = gpd.read_file(
    amenities_file,
    layer="amenities_snapped"
)

amenities = amenities[
    [
        "amenity_id",
        "amenity_type",
        "category",
        "source",
        "name",
        "walk_node",
        "walk_snap_m",
        "cycle_node",
        "cycle_snap_m",
        "geometry",
    ]
].copy()

# ============================================================
# 6. BASIC CHECK
# ============================================================

print("Target population cells:", len(target))
print("Reference population cells:", len(reference))
print("Amenity locations:", len(amenities))
print("Amenity types:", amenities["amenity_type"].nunique())
print("Amenity categories:", amenities["category"].nunique())

print()
print("Target CRS:", target.crs)
print("Reference CRS:", reference.crs)
print("Amenities CRS:", amenities.crs)

# ============================================================
# 7. PREPARE WALKING NETWORK
# ============================================================

print("Loading walking network...")

walking_graph = ox.load_graphml(walking_graph_file)

print("Walking network loaded.")


# Maximum total walking distance allowed by the baseline
# 15-minute threshold at 4.8 km/h
walking_max_distance_m = (
    walking_speed_kmh
    * 1000
    / 60
    * t_max_min
)

print(
    f"Maximum baseline walking distance: "
    f"{walking_max_distance_m:.0f} m"
)

# ============================================================
# 8. WALKING NETWORK DISTANCE AND TRAVEL TIME
# ============================================================

# Reverse the directed graph so that a search starting at an
# amenity gives the distances from population nodes TO that amenity.
walking_graph_reversed = walking_graph.reverse(copy=False)


def distance_to_time_minutes(distance_m, speed_kmh):
    """
    Convert travel distance in metres to travel time in minutes.
    """
    return (distance_m / 1000) / speed_kmh * 60


def get_walking_network_distances(amenity_node, amenity_snap_m):
    """
    Calculate shortest-path network distances from population-side
    network nodes to one amenity-side network node.

    Only network nodes that could possibly fall within the baseline
    walking catchment are returned.
    """

    # The amenity connector already consumes part of the
    # maximum 1200 m walking-distance budget.
    network_cutoff_m = walking_max_distance_m - amenity_snap_m

    if network_cutoff_m <= 0:
        return {}

    distances = nx.single_source_dijkstra_path_length(
        walking_graph_reversed,
        source=int(amenity_node),
        cutoff=network_cutoff_m,
        weight="length",
    )

    return distances

# ============================================================
# 9. GAUSSIAN DISTANCE DECAY
# ============================================================

beta = -(t_max_min ** 2) / np.log(epsilon)


def gaussian_decay(travel_time_min, beta, t_max_min):
    """
    Calculate the Gaussian distance-decay weight for a travel time.

    Travel times beyond the selected XMC threshold receive a weight of 0.
    """

    if travel_time_min > t_max_min:
        return 0.0

    return np.exp(-(travel_time_min ** 2) / beta)

# ============================================================
# 10. PREPARE REFERENCE POPULATION FOR WALKING E2SFCA
# ============================================================

reference_walking_by_node = {}

for node, group in reference.groupby("walking_node"):

    reference_walking_by_node[int(node)] = {
        "population": group["population"].to_numpy(dtype=float),
        "snap_distance_m": group["walking_snap_distance_m"].to_numpy(dtype=float),
    }

print(
    "Reference walking nodes:",
    len(reference_walking_by_node)
)

def calculate_walking_ppr(
    amenity_node,
    amenity_snap_m,
):
    """
    Calculate the walking provider-to-population ratio (PPR)
    for one amenity.

    Supply is assumed to equal 1.

    Returns
    -------
    ppr : float
        Provider-to-population ratio.

    weighted_demand : float
        Distance-weighted reference population demand.

    reachable_reference_cells : int
        Number of reference population grid cells within
        the 15-minute walking catchment.
    """

    network_distances = get_walking_network_distances(
        amenity_node=amenity_node,
        amenity_snap_m=amenity_snap_m,
    )

    weighted_demand = 0.0
    reachable_reference_cells = 0

    for node, network_distance_m in network_distances.items():

        node = int(node)

        if node not in reference_walking_by_node:
            continue

        node_data = reference_walking_by_node[node]

        populations = node_data["population"]
        population_snap_m = node_data["snap_distance_m"]

        # Complete distance from population-grid centroid
        # to the amenity.
        total_distance_m = (
            population_snap_m
            + network_distance_m
            + amenity_snap_m
        )

        # Some cells attached to a reached network node may still
        # exceed 1200 m because of their population connector.
        within_catchment = (
            total_distance_m <= walking_max_distance_m
        )

        if not np.any(within_catchment):
            continue

        total_distance_m = total_distance_m[within_catchment]
        populations = populations[within_catchment]

        travel_time_min = distance_to_time_minutes(
            total_distance_m,
            walking_speed_kmh,
        )

        decay_weights = np.exp(
            -(travel_time_min ** 2) / beta
        )

        weighted_demand += np.sum(
            populations * decay_weights
        )

        reachable_reference_cells += len(populations)

    # Sj = 1 for every amenity
    if weighted_demand > 0:
        ppr = 1.0 / weighted_demand
    else:
        ppr = 0.0

    return (
        ppr,
        weighted_demand,
        reachable_reference_cells,
    )

# ============================================================
# 11. WALKING PPR CHECKPOINT
# ============================================================

walking_ppr_checkpoint = (
    output_dir / "walking_ppr_baseline.csv"
)


if walking_ppr_checkpoint.exists():

    print()
    print("Loading saved walking PPR results...")

    walking_ppr_results = pd.read_csv(
        walking_ppr_checkpoint
    )

    # Remove existing result columns if this section is rerun
    result_columns = [
        "walking_ppr",
        "walking_weighted_demand",
        "walking_reachable_reference_cells",
    ]

    amenities = amenities.drop(
        columns=[
            column
            for column in result_columns
            if column in amenities.columns
        ]
    )

    amenities = amenities.merge(
        walking_ppr_results,
        on="amenity_id",
        how="left",
        validate="one_to_one",
    )

    print("Saved walking PPR results loaded.")


else:

    print()
    print("No walking PPR checkpoint found.")
    print("Calculating walking PPRs...")

    walking_ppr_values = []
    walking_weighted_demand_values = []
    walking_reachable_reference_cells_values = []

    number_of_amenities = len(amenities)

    for position, (_, amenity) in enumerate(
        amenities.iterrows(),
        start=1,
    ):

        ppr, weighted_demand, reachable_reference_cells = (
            calculate_walking_ppr(
                amenity_node=amenity["walk_node"],
                amenity_snap_m=amenity["walk_snap_m"],
            )
        )

        walking_ppr_values.append(ppr)

        walking_weighted_demand_values.append(
            weighted_demand
        )

        walking_reachable_reference_cells_values.append(
            reachable_reference_cells
        )

        if (
            position % 250 == 0
            or position == number_of_amenities
        ):
            print(
                f"Processed {position} / "
                f"{number_of_amenities} amenities"
            )


    amenities["walking_ppr"] = (
        walking_ppr_values
    )

    amenities["walking_weighted_demand"] = (
        walking_weighted_demand_values
    )

    amenities[
        "walking_reachable_reference_cells"
    ] = (
        walking_reachable_reference_cells_values
    )


    # Save checkpoint
    amenities[
        [
            "amenity_id",
            "walking_ppr",
            "walking_weighted_demand",
            "walking_reachable_reference_cells",
        ]
    ].to_csv(
        walking_ppr_checkpoint,
        index=False,
    )

    print()
    print("Walking PPR calculation complete.")
    print("Walking PPR checkpoint saved.")

# ============================================================
# 12. PREPARE AMENITIES FOR WALKING E2SFCA STEP 2
# ============================================================

target = target.reset_index(drop=True)

amenity_types = sorted(
    amenities["amenity_type"]
    .dropna()
    .unique()
)

amenity_type_to_column = {
    amenity_type: column
    for column, amenity_type in enumerate(
        amenity_types
    )
}


# Amenities with PPR = 0 cannot contribute to accessibility
contributing_amenities = amenities[
    amenities["walking_ppr"] > 0
].copy()


# Group amenities by their walking-network node
amenities_walking_by_node = {}

for node, group in contributing_amenities.groupby(
    "walk_node"
):

    amenities_walking_by_node[int(node)] = {
        "snap_distance_m": (
            group["walk_snap_m"]
            .to_numpy(dtype=float)
        ),
        "ppr": (
            group["walking_ppr"]
            .to_numpy(dtype=float)
        ),
        "type_column": (
            group["amenity_type"]
            .map(amenity_type_to_column)
            .to_numpy(dtype=int)
        ),
    }


walking_accessibility_checkpoint = (
    output_dir
    / "walking_accessibility_raw_baseline.csv"
)


# ============================================================
# 13. CALCULATE RAW WALKING ACCESSIBILITY
# ============================================================

if walking_accessibility_checkpoint.exists():

    print()
    print(
        "Loading saved raw walking accessibility..."
    )

    walking_accessibility_raw = pd.read_csv(
        walking_accessibility_checkpoint
    )

    print(
        "Saved raw walking accessibility loaded."
    )


else:

    print()
    print(
        "No walking accessibility checkpoint found."
    )
    print(
        "Calculating raw walking accessibility..."
    )

    walking_accessibility_matrix = np.zeros(
        (
            len(target),
            len(amenity_types),
        ),
        dtype=float,
    )


    for row_position, target_cell in target.iterrows():

        origin_node = int(
            target_cell["walking_node"]
        )

        origin_snap_m = float(
            target_cell[
                "walking_snap_distance_m"
            ]
        )


        # The origin connector already uses part
        # of the 1200 m distance budget
        network_cutoff_m = (
            walking_max_distance_m
            - origin_snap_m
        )

        if network_cutoff_m <= 0:
            continue


        # Search FROM the target grid cell towards amenities
        network_distances = (
            nx.single_source_dijkstra_path_length(
                walking_graph,
                source=origin_node,
                cutoff=network_cutoff_m,
                weight="length",
            )
        )


        for node, network_distance_m in (
            network_distances.items()
        ):

            node = int(node)

            if node not in amenities_walking_by_node:
                continue


            node_data = (
                amenities_walking_by_node[node]
            )

            amenity_snap_m = (
                node_data["snap_distance_m"]
            )

            amenity_ppr = (
                node_data["ppr"]
            )

            amenity_columns = (
                node_data["type_column"]
            )


            # Complete grid-cell-to-amenity distance
            total_distance_m = (
                origin_snap_m
                + network_distance_m
                + amenity_snap_m
            )


            within_catchment = (
                total_distance_m
                <= walking_max_distance_m
            )

            if not np.any(within_catchment):
                continue


            reachable_distance_m = (
                total_distance_m[
                    within_catchment
                ]
            )

            reachable_ppr = (
                amenity_ppr[
                    within_catchment
                ]
            )

            reachable_columns = (
                amenity_columns[
                    within_catchment
                ]
            )


            travel_time_min = (
                distance_to_time_minutes(
                    reachable_distance_m,
                    walking_speed_kmh,
                )
            )


            decay_weights = np.exp(
                -(travel_time_min ** 2)
                / beta
            )


            accessibility_contributions = (
                reachable_ppr
                * decay_weights
            )


            # Add each reachable amenity contribution
            # to the correct amenity-type score
            np.add.at(
                walking_accessibility_matrix[
                    row_position
                ],
                reachable_columns,
                accessibility_contributions,
            )


        # Progress update
        position = row_position + 1

        if (
            position % 50 == 0
            or position == len(target)
        ):
            print(
                f"Processed {position} / "
                f"{len(target)} target grid cells"
            )


    walking_accessibility_raw = pd.DataFrame(
        walking_accessibility_matrix,
        columns=amenity_types,
    )

    walking_accessibility_raw.insert(
        0,
        "grid_id",
        target["grid_id"].to_numpy(),
    )


    walking_accessibility_raw.to_csv(
        walking_accessibility_checkpoint,
        index=False,
    )


    print()
    print(
        "Raw walking accessibility calculation complete."
    )

    print(
        "Raw walking accessibility checkpoint saved."
    )

# ============================================================
# 14. MIN-MAX NORMALIZE WALKING ACCESSIBILITY
# ============================================================

walking_accessibility_normalized = (
    walking_accessibility_raw.copy()
)


walking_min_values = (
    walking_accessibility_raw[
        amenity_types
    ].min()
)

walking_max_values = (
    walking_accessibility_raw[
        amenity_types
    ].max()
)


for amenity_type in amenity_types:

    min_value = walking_min_values[
        amenity_type
    ]

    max_value = walking_max_values[
        amenity_type
    ]

    if max_value > min_value:

        walking_accessibility_normalized[
            amenity_type
        ] = (
            (
                walking_accessibility_raw[
                    amenity_type
                ]
                - min_value
            )
            /
            (
                max_value
                - min_value
            )
        )

    else:

        walking_accessibility_normalized[
            amenity_type
        ] = 0.0


walking_normalized_checkpoint = (
    output_dir
    / "walking_accessibility_normalized_baseline.csv"
)

walking_accessibility_normalized.to_csv(
    walking_normalized_checkpoint,
    index=False,
)

print()
print(
    "Normalized walking accessibility saved."
)

# ============================================================
# 15. PREPARE WALKING ACCESSIBILITY FOR AGGREGATION
# ============================================================

walking_accessibility_grid = (
    target[
        [
            "grid_id",
            "neighborhood",
            "district",
            "population",
        ]
    ]
    .merge(
        walking_accessibility_normalized,
        on="grid_id",
        how="left",
        validate="one_to_one",
    )
)


if (
    walking_accessibility_grid[
        amenity_types
    ]
    .isna()
    .any()
    .any()
):
    raise ValueError(
        "Missing normalized accessibility values "
        "after merging with target population."
    )


# ============================================================
# 16. POPULATION-WEIGHTED NEIGHBORHOOD ACCESSIBILITY
# ============================================================

walking_weighted_scores = (
    walking_accessibility_grid[
        amenity_types
    ]
    .multiply(
        walking_accessibility_grid[
            "population"
        ],
        axis=0,
    )
)


walking_weighted_scores[
    "district"
] = walking_accessibility_grid[
    "district"
]

walking_weighted_scores[
    "neighborhood"
] = walking_accessibility_grid[
    "neighborhood"
]


walking_neighborhood_weighted_sum = (
    walking_weighted_scores
    .groupby(
        [
            "district",
            "neighborhood",
        ],
        as_index=False,
    )
    .sum()
)


walking_neighborhood_population = (
    walking_accessibility_grid
    .groupby(
        [
            "district",
            "neighborhood",
        ],
        as_index=False,
    )["population"]
    .sum()
    .rename(
        columns={
            "population":
            "total_population"
        }
    )
)


walking_neighborhood_accessibility = (
    walking_neighborhood_population
    .merge(
        walking_neighborhood_weighted_sum,
        on=[
            "district",
            "neighborhood",
        ],
        how="left",
        validate="one_to_one",
    )
)


for amenity_type in amenity_types:

    walking_neighborhood_accessibility[
        amenity_type
    ] = (
        walking_neighborhood_accessibility[
            amenity_type
        ]
        /
        walking_neighborhood_accessibility[
            "total_population"
        ]
    )


walking_neighborhood_checkpoint = (
    output_dir
    / "walking_accessibility_neighborhood_baseline.csv"
)


walking_neighborhood_accessibility.to_csv(
    walking_neighborhood_checkpoint,
    index=False,
)


print()
print(
    "Population-weighted neighborhood "
    "walking accessibility saved."
)

# ============================================================
# 17. POPULATION-WEIGHTED DISTRICT ACCESSIBILITY
# ============================================================

walking_district_weighted_scores = (
    walking_accessibility_grid[
        amenity_types
    ]
    .multiply(
        walking_accessibility_grid[
            "population"
        ],
        axis=0,
    )
)


walking_district_weighted_scores[
    "district"
] = walking_accessibility_grid[
    "district"
]


walking_district_weighted_sum = (
    walking_district_weighted_scores
    .groupby(
        "district",
        as_index=False,
    )
    .sum()
)


walking_district_population = (
    walking_accessibility_grid
    .groupby(
        "district",
        as_index=False,
    )["population"]
    .sum()
    .rename(
        columns={
            "population":
            "total_population"
        }
    )
)


walking_district_accessibility = (
    walking_district_population
    .merge(
        walking_district_weighted_sum,
        on="district",
        how="left",
        validate="one_to_one",
    )
)


for amenity_type in amenity_types:

    walking_district_accessibility[
        amenity_type
    ] = (
        walking_district_accessibility[
            amenity_type
        ]
        /
        walking_district_accessibility[
            "total_population"
        ]
    )


walking_district_checkpoint = (
    output_dir
    / "walking_accessibility_district_baseline.csv"
)


walking_district_accessibility.to_csv(
    walking_district_checkpoint,
    index=False,
)


print()
print(
    "Population-weighted district "
    "walking accessibility saved."
)

# ============================================================
# 18. PREPARE CYCLING NETWORK
# ============================================================

print()
print("Loading cycling network...")

cycling_graph = ox.load_graphml(
    cycling_graph_file
)

cycling_graph_reversed = (
    cycling_graph.reverse(copy=False)
)


cycling_max_distance_m = (
    cycling_speed_kmh
    * 1000
    / 60
    * t_max_min
)


print("Cycling network loaded.")

print(
    "Cycling network nodes:",
    cycling_graph.number_of_nodes(),
)

print(
    "Cycling network edges:",
    cycling_graph.number_of_edges(),
)

print(
    f"Maximum baseline cycling distance: "
    f"{cycling_max_distance_m:.0f} m"
)

# ============================================================
# 19. CORRECT UNUSABLE CYCLING NETWORK SNAPS
# ============================================================

cycling_core_nodes = max(
    nx.strongly_connected_components(
        cycling_graph
    ),
    key=len,
)

cycling_core_graph = (
    cycling_graph
    .subgraph(
        cycling_core_nodes
    )
    .copy()
)


def reaches_cycling_core(
    node,
    snap_distance_m,
    search_graph,
):
    """
    Check whether a snapped network node can reach the
    strongly connected cycling core within the baseline
    cycling catchment.

    For population origins, search_graph is cycling_graph.
    For amenity destinations, search_graph is
    cycling_graph_reversed.
    """

    network_cutoff_m = (
        cycling_max_distance_m
        - float(snap_distance_m)
    )

    if network_cutoff_m <= 0:
        return False

    network_distances = (
        nx.single_source_dijkstra_path_length(
            search_graph,
            source=int(node),
            cutoff=network_cutoff_m,
            weight="length",
        )
    )

    return any(
        int(reached_node)
        in cycling_core_nodes
        for reached_node
        in network_distances
    )


# ------------------------------------------------------------
# TARGET ORIGINS THAT REQUIRE RE-SNAPPING
# ------------------------------------------------------------

target_outside_core_indices = (
    target.index[
        ~target["cycling_node"]
        .astype(int)
        .isin(
            cycling_core_nodes
        )
    ]
)


target_resnap_indices = []


for index in target_outside_core_indices:

    cell = target.loc[index]

    if not reaches_cycling_core(
        node=cell["cycling_node"],
        snap_distance_m=cell[
            "cycling_snap_distance_m"
        ],
        search_graph=cycling_graph,
    ):

        target_resnap_indices.append(
            index
        )


# ------------------------------------------------------------
# REFERENCE ORIGINS THAT REQUIRE RE-SNAPPING
# ------------------------------------------------------------

reference_outside_core_indices = (
    reference.index[
        ~reference["cycling_node"]
        .astype(int)
        .isin(
            cycling_core_nodes
        )
    ]
)


reference_resnap_indices = []


for index in reference_outside_core_indices:

    cell = reference.loc[index]

    if not reaches_cycling_core(
        node=cell["cycling_node"],
        snap_distance_m=cell[
            "cycling_snap_distance_m"
        ],
        search_graph=cycling_graph,
    ):

        reference_resnap_indices.append(
            index
        )


# ------------------------------------------------------------
# AMENITY DESTINATIONS THAT REQUIRE RE-SNAPPING
# ------------------------------------------------------------

amenities_outside_core_indices = (
    amenities.index[
        ~amenities["cycle_node"]
        .astype(int)
        .isin(
            cycling_core_nodes
        )
    ]
)


amenity_resnap_indices = []


for index in amenities_outside_core_indices:

    amenity = amenities.loc[index]

    if not reaches_cycling_core(
        node=amenity["cycle_node"],
        snap_distance_m=amenity[
            "cycle_snap_m"
        ],
        search_graph=cycling_graph_reversed,
    ):

        amenity_resnap_indices.append(
            index
        )


# ------------------------------------------------------------
# RE-SNAP TARGET POPULATION CENTROIDS
# ------------------------------------------------------------

target_resnap_points = (
    target.loc[
        target_resnap_indices
    ]
    .geometry
    .centroid
)


(
    target_new_nodes,
    target_new_snap_m,
) = ox.distance.nearest_nodes(
    cycling_core_graph,
    X=target_resnap_points.x.to_numpy(),
    Y=target_resnap_points.y.to_numpy(),
    return_dist=True,
)


target_corrections = pd.DataFrame(
    {
        "dataset": "target",
        "record_id": (
            target.loc[
                target_resnap_indices,
                "grid_id",
            ]
            .astype(str)
            .to_numpy()
        ),
        "old_node": (
            target.loc[
                target_resnap_indices,
                "cycling_node",
            ]
            .to_numpy()
        ),
        "old_snap_m": (
            target.loc[
                target_resnap_indices,
                "cycling_snap_distance_m",
            ]
            .to_numpy()
        ),
        "new_node": target_new_nodes,
        "new_snap_m": target_new_snap_m,
    }
)


target.loc[
    target_resnap_indices,
    "cycling_node",
] = target_new_nodes


target.loc[
    target_resnap_indices,
    "cycling_snap_distance_m",
] = target_new_snap_m


# ------------------------------------------------------------
# RE-SNAP REFERENCE POPULATION CENTROIDS
# ------------------------------------------------------------

reference_resnap_points = (
    reference.loc[
        reference_resnap_indices
    ]
    .geometry
    .centroid
)


(
    reference_new_nodes,
    reference_new_snap_m,
) = ox.distance.nearest_nodes(
    cycling_core_graph,
    X=reference_resnap_points.x.to_numpy(),
    Y=reference_resnap_points.y.to_numpy(),
    return_dist=True,
)


reference_corrections = pd.DataFrame(
    {
        "dataset": "reference",
        "record_id": (
            reference.loc[
                reference_resnap_indices,
                "grid_id",
            ]
            .astype(str)
            .to_numpy()
        ),
        "old_node": (
            reference.loc[
                reference_resnap_indices,
                "cycling_node",
            ]
            .to_numpy()
        ),
        "old_snap_m": (
            reference.loc[
                reference_resnap_indices,
                "cycling_snap_distance_m",
            ]
            .to_numpy()
        ),
        "new_node": reference_new_nodes,
        "new_snap_m": reference_new_snap_m,
    }
)


reference.loc[
    reference_resnap_indices,
    "cycling_node",
] = reference_new_nodes


reference.loc[
    reference_resnap_indices,
    "cycling_snap_distance_m",
] = reference_new_snap_m


# ------------------------------------------------------------
# RE-SNAP AMENITY POINTS
# ------------------------------------------------------------

(
    amenity_new_nodes,
    amenity_new_snap_m,
) = ox.distance.nearest_nodes(
    cycling_core_graph,
    X=(
        amenities.loc[
            amenity_resnap_indices
        ]
        .geometry.x
        .to_numpy()
    ),
    Y=(
        amenities.loc[
            amenity_resnap_indices
        ]
        .geometry.y
        .to_numpy()
    ),
    return_dist=True,
)


amenity_corrections = pd.DataFrame(
    {
        "dataset": "amenity",
        "record_id": (
            amenities.loc[
                amenity_resnap_indices,
                "amenity_id",
            ]
            .astype(str)
            .to_numpy()
        ),
        "old_node": (
            amenities.loc[
                amenity_resnap_indices,
                "cycle_node",
            ]
            .to_numpy()
        ),
        "old_snap_m": (
            amenities.loc[
                amenity_resnap_indices,
                "cycle_snap_m",
            ]
            .to_numpy()
        ),
        "new_node": amenity_new_nodes,
        "new_snap_m": amenity_new_snap_m,
    }
)


amenities.loc[
    amenity_resnap_indices,
    "cycle_node",
] = amenity_new_nodes


amenities.loc[
    amenity_resnap_indices,
    "cycle_snap_m",
] = amenity_new_snap_m


# ------------------------------------------------------------
# SAVE CORRECTION LOG
# ------------------------------------------------------------

cycling_snap_corrections = pd.concat(
    [
        target_corrections,
        reference_corrections,
        amenity_corrections,
    ],
    ignore_index=True,
)


cycling_snap_corrections[
    "snap_distance_change_m"
] = (
    cycling_snap_corrections[
        "new_snap_m"
    ]
    - cycling_snap_corrections[
        "old_snap_m"
    ]
)


cycling_snap_corrections.to_csv(
    output_dir
    / "cycling_snap_corrections_baseline.csv",
    index=False,
)


print()
print(
    "Cycling routing corrections applied."
)

print(
    "Target origins corrected:",
    len(target_resnap_indices)
)

print(
    "Reference origins corrected:",
    len(reference_resnap_indices)
)

print(
    "Amenity destinations corrected:",
    len(amenity_resnap_indices)
)

# ============================================================
# 20. PREPARE REFERENCE POPULATION FOR CYCLING E2SFCA
# ============================================================

reference_cycling_by_node = {}

for node, group in reference.groupby(
    "cycling_node"
):

    reference_cycling_by_node[int(node)] = {
        "population": (
            group["population"]
            .to_numpy(dtype=float)
        ),
        "snap_distance_m": (
            group["cycling_snap_distance_m"]
            .to_numpy(dtype=float)
        ),
    }


print()
print(
    "Reference cycling nodes:",
    len(reference_cycling_by_node)
)

# ============================================================
# 21. CYCLING NETWORK DISTANCE
# ============================================================

def get_cycling_network_distances(
    amenity_node,
    amenity_snap_m,
):
    """
    Calculate shortest-path network distances from
    population-side cycling nodes to one amenity-side
    cycling node.

    The reversed graph is used because Step 1 asks which
    population origins can reach the amenity.
    """

    network_cutoff_m = (
        cycling_max_distance_m
        - amenity_snap_m
    )

    if network_cutoff_m <= 0:
        return {}

    distances = (
        nx.single_source_dijkstra_path_length(
            cycling_graph_reversed,
            source=int(amenity_node),
            cutoff=network_cutoff_m,
            weight="length",
        )
    )

    return distances

# ============================================================
# 22. CYCLING PROVIDER-TO-POPULATION RATIO
# ============================================================

def calculate_cycling_ppr(
    amenity_node,
    amenity_snap_m,
):
    """
    Calculate the cycling provider-to-population ratio
    for one amenity.

    Supply is assumed to equal 1.
    """

    network_distances = (
        get_cycling_network_distances(
            amenity_node=amenity_node,
            amenity_snap_m=amenity_snap_m,
        )
    )


    weighted_demand = 0.0
    reachable_reference_cells = 0


    for node, network_distance_m in (
        network_distances.items()
    ):

        node = int(node)

        if node not in reference_cycling_by_node:
            continue

        node_data = (
            reference_cycling_by_node[node]
        )

        populations = (
            node_data["population"]
        )

        population_snap_m = (
            node_data["snap_distance_m"]
        )


        total_distance_m = (
            population_snap_m
            + network_distance_m
            + amenity_snap_m
        )


        within_catchment = (
            total_distance_m
            <= cycling_max_distance_m
        )


        if not np.any(within_catchment):
            continue


        total_distance_m = (
            total_distance_m[
                within_catchment
            ]
        )

        populations = (
            populations[
                within_catchment
            ]
        )


        travel_time_min = (
            distance_to_time_minutes(
                total_distance_m,
                cycling_speed_kmh,
            )
        )


        decay_weights = np.exp(
            -(travel_time_min ** 2)
            / beta
        )


        weighted_demand += np.sum(
            populations
            * decay_weights
        )


        reachable_reference_cells += (
            len(populations)
        )


    if weighted_demand > 0:

        ppr = (
            1.0
            / weighted_demand
        )

    else:

        ppr = 0.0


    return (
        ppr,
        weighted_demand,
        reachable_reference_cells,
    )

# ============================================================
# 23. CYCLING PPR CHECKPOINT
# ============================================================

cycling_ppr_checkpoint = (
    output_dir / "cycling_ppr_baseline.csv"
)


if cycling_ppr_checkpoint.exists():

    print()
    print("Loading saved cycling PPR results...")

    cycling_ppr_results = pd.read_csv(
        cycling_ppr_checkpoint
    )


    result_columns = [
        "cycling_ppr",
        "cycling_weighted_demand",
        "cycling_reachable_reference_cells",
    ]


    amenities = amenities.drop(
        columns=[
            column
            for column in result_columns
            if column in amenities.columns
        ]
    )


    amenities = amenities.merge(
        cycling_ppr_results,
        on="amenity_id",
        how="left",
        validate="one_to_one",
    )


    print(
        "Saved cycling PPR results loaded."
    )


else:

    print()
    print(
        "No cycling PPR checkpoint found."
    )

    print(
        "Calculating cycling PPRs..."
    )


    cycling_ppr_values = []

    cycling_weighted_demand_values = []

    cycling_reachable_reference_cells_values = []


    number_of_amenities = len(
        amenities
    )


    for position, (_, amenity) in enumerate(
        amenities.iterrows(),
        start=1,
    ):

        (
            ppr,
            weighted_demand,
            reachable_reference_cells,
        ) = calculate_cycling_ppr(
            amenity_node=amenity[
                "cycle_node"
            ],
            amenity_snap_m=amenity[
                "cycle_snap_m"
            ],
        )


        cycling_ppr_values.append(
            ppr
        )

        cycling_weighted_demand_values.append(
            weighted_demand
        )

        cycling_reachable_reference_cells_values.append(
            reachable_reference_cells
        )


        if (
            position % 250 == 0
            or position
            == number_of_amenities
        ):

            print(
                f"Processed {position} / "
                f"{number_of_amenities} amenities"
            )


    amenities[
        "cycling_ppr"
    ] = cycling_ppr_values


    amenities[
        "cycling_weighted_demand"
    ] = cycling_weighted_demand_values


    amenities[
        "cycling_reachable_reference_cells"
    ] = (
        cycling_reachable_reference_cells_values
    )


    amenities[
        [
            "amenity_id",
            "cycling_ppr",
            "cycling_weighted_demand",
            "cycling_reachable_reference_cells",
        ]
    ].to_csv(
        cycling_ppr_checkpoint,
        index=False,
    )


    print()
    print(
        "Cycling PPR calculation complete."
    )

    print(
        "Cycling PPR checkpoint saved."
    )

# ============================================================
# 24. PREPARE AMENITIES FOR CYCLING E2SFCA STEP 2
# ============================================================

contributing_cycling_amenities = amenities[
    amenities["cycling_ppr"] > 0
].copy()


amenities_cycling_by_node = {}


for node, group in (
    contributing_cycling_amenities
    .groupby("cycle_node")
):

    amenities_cycling_by_node[
        int(node)
    ] = {
        "snap_distance_m": (
            group["cycle_snap_m"]
            .to_numpy(dtype=float)
        ),
        "ppr": (
            group["cycling_ppr"]
            .to_numpy(dtype=float)
        ),
        "type_column": (
            group["amenity_type"]
            .map(amenity_type_to_column)
            .to_numpy(dtype=int)
        ),
    }


cycling_accessibility_checkpoint = (
    output_dir
    / "cycling_accessibility_raw_baseline.csv"
)


# ============================================================
# 25. CALCULATE RAW CYCLING ACCESSIBILITY
# ============================================================

if cycling_accessibility_checkpoint.exists():

    print()
    print(
        "Loading saved raw cycling accessibility..."
    )

    cycling_accessibility_raw = pd.read_csv(
        cycling_accessibility_checkpoint
    )

    print(
        "Saved raw cycling accessibility loaded."
    )


else:

    print()
    print(
        "No cycling accessibility checkpoint found."
    )

    print(
        "Calculating raw cycling accessibility..."
    )


    cycling_accessibility_matrix = np.zeros(
        (
            len(target),
            len(amenity_types),
        ),
        dtype=float,
    )


    for row_position, target_cell in (
        target.iterrows()
    ):

        origin_node = int(
            target_cell["cycling_node"]
        )

        origin_snap_m = float(
            target_cell[
                "cycling_snap_distance_m"
            ]
        )


        network_cutoff_m = (
            cycling_max_distance_m
            - origin_snap_m
        )


        if network_cutoff_m <= 0:
            continue


        network_distances = (
            nx.single_source_dijkstra_path_length(
                cycling_graph,
                source=origin_node,
                cutoff=network_cutoff_m,
                weight="length",
            )
        )


        for node, network_distance_m in (
            network_distances.items()
        ):

            node = int(node)


            if (
                node
                not in amenities_cycling_by_node
            ):
                continue


            node_data = (
                amenities_cycling_by_node[
                    node
                ]
            )


            amenity_snap_m = (
                node_data[
                    "snap_distance_m"
                ]
            )

            amenity_ppr = (
                node_data["ppr"]
            )

            amenity_columns = (
                node_data[
                    "type_column"
                ]
            )


            total_distance_m = (
                origin_snap_m
                + network_distance_m
                + amenity_snap_m
            )


            within_catchment = (
                total_distance_m
                <= cycling_max_distance_m
            )


            if not np.any(
                within_catchment
            ):
                continue


            reachable_distance_m = (
                total_distance_m[
                    within_catchment
                ]
            )

            reachable_ppr = (
                amenity_ppr[
                    within_catchment
                ]
            )

            reachable_columns = (
                amenity_columns[
                    within_catchment
                ]
            )


            travel_time_min = (
                distance_to_time_minutes(
                    reachable_distance_m,
                    cycling_speed_kmh,
                )
            )


            decay_weights = np.exp(
                -(travel_time_min ** 2)
                / beta
            )


            accessibility_contributions = (
                reachable_ppr
                * decay_weights
            )


            np.add.at(
                cycling_accessibility_matrix[
                    row_position
                ],
                reachable_columns,
                accessibility_contributions,
            )


        position = (
            row_position + 1
        )


        if (
            position % 50 == 0
            or position == len(target)
        ):

            print(
                f"Processed {position} / "
                f"{len(target)} target grid cells"
            )


    cycling_accessibility_raw = (
        pd.DataFrame(
            cycling_accessibility_matrix,
            columns=amenity_types,
        )
    )


    cycling_accessibility_raw.insert(
        0,
        "grid_id",
        target[
            "grid_id"
        ].to_numpy(),
    )


    cycling_accessibility_raw.to_csv(
        cycling_accessibility_checkpoint,
        index=False,
    )


    print()
    print(
        "Raw cycling accessibility "
        "calculation complete."
    )

    print(
        "Raw cycling accessibility "
        "checkpoint saved."
    )

# ============================================================
# 26. MIN-MAX NORMALIZE CYCLING ACCESSIBILITY
# ============================================================

cycling_accessibility_normalized = (
    cycling_accessibility_raw.copy()
)


cycling_min_values = (
    cycling_accessibility_raw[
        amenity_types
    ].min()
)


cycling_max_values = (
    cycling_accessibility_raw[
        amenity_types
    ].max()
)


for amenity_type in amenity_types:

    min_value = cycling_min_values[
        amenity_type
    ]

    max_value = cycling_max_values[
        amenity_type
    ]


    if max_value > min_value:

        cycling_accessibility_normalized[
            amenity_type
        ] = (
            (
                cycling_accessibility_raw[
                    amenity_type
                ]
                - min_value
            )
            /
            (
                max_value
                - min_value
            )
        )

    else:

        cycling_accessibility_normalized[
            amenity_type
        ] = 0.0


cycling_normalized_checkpoint = (
    output_dir
    / "cycling_accessibility_normalized_baseline.csv"
)


cycling_accessibility_normalized.to_csv(
    cycling_normalized_checkpoint,
    index=False,
)


print()
print(
    "Normalized cycling accessibility saved."
)

# ============================================================
# 27. PREPARE CYCLING ACCESSIBILITY FOR AGGREGATION
# ============================================================

cycling_accessibility_grid = (
    target[
        [
            "grid_id",
            "neighborhood",
            "district",
            "population",
        ]
    ]
    .merge(
        cycling_accessibility_normalized,
        on="grid_id",
        how="left",
        validate="one_to_one",
    )
)


if (
    cycling_accessibility_grid[
        amenity_types
    ]
    .isna()
    .any()
    .any()
):
    raise ValueError(
        "Missing normalized cycling accessibility values "
        "after merging with target population."
    )

# ============================================================
# 28. POPULATION-WEIGHTED NEIGHBORHOOD CYCLING ACCESSIBILITY
# ============================================================

cycling_weighted_scores = (
    cycling_accessibility_grid[
        amenity_types
    ]
    .multiply(
        cycling_accessibility_grid[
            "population"
        ],
        axis=0,
    )
)


cycling_weighted_scores[
    "district"
] = cycling_accessibility_grid[
    "district"
]

cycling_weighted_scores[
    "neighborhood"
] = cycling_accessibility_grid[
    "neighborhood"
]


cycling_neighborhood_weighted_sum = (
    cycling_weighted_scores
    .groupby(
        [
            "district",
            "neighborhood",
        ],
        as_index=False,
    )
    .sum()
)


cycling_neighborhood_population = (
    cycling_accessibility_grid
    .groupby(
        [
            "district",
            "neighborhood",
        ],
        as_index=False,
    )["population"]
    .sum()
    .rename(
        columns={
            "population":
            "total_population"
        }
    )
)


cycling_neighborhood_accessibility = (
    cycling_neighborhood_population
    .merge(
        cycling_neighborhood_weighted_sum,
        on=[
            "district",
            "neighborhood",
        ],
        how="left",
        validate="one_to_one",
    )
)


for amenity_type in amenity_types:

    cycling_neighborhood_accessibility[
        amenity_type
    ] = (
        cycling_neighborhood_accessibility[
            amenity_type
        ]
        /
        cycling_neighborhood_accessibility[
            "total_population"
        ]
    )


cycling_neighborhood_checkpoint = (
    output_dir
    / "cycling_accessibility_neighborhood_baseline.csv"
)


cycling_neighborhood_accessibility.to_csv(
    cycling_neighborhood_checkpoint,
    index=False,
)


print()
print(
    "Population-weighted neighborhood "
    "cycling accessibility saved."
)

# ============================================================
# 29. POPULATION-WEIGHTED DISTRICT CYCLING ACCESSIBILITY
# ============================================================

cycling_district_weighted_scores = (
    cycling_accessibility_grid[
        amenity_types
    ]
    .multiply(
        cycling_accessibility_grid[
            "population"
        ],
        axis=0,
    )
)


cycling_district_weighted_scores[
    "district"
] = cycling_accessibility_grid[
    "district"
]


cycling_district_weighted_sum = (
    cycling_district_weighted_scores
    .groupby(
        "district",
        as_index=False,
    )
    .sum()
)


cycling_district_population = (
    cycling_accessibility_grid
    .groupby(
        "district",
        as_index=False,
    )["population"]
    .sum()
    .rename(
        columns={
            "population":
            "total_population"
        }
    )
)


cycling_district_accessibility = (
    cycling_district_population
    .merge(
        cycling_district_weighted_sum,
        on="district",
        how="left",
        validate="one_to_one",
    )
)


for amenity_type in amenity_types:

    cycling_district_accessibility[
        amenity_type
    ] = (
        cycling_district_accessibility[
            amenity_type
        ]
        /
        cycling_district_accessibility[
            "total_population"
        ]
    )


cycling_district_checkpoint = (
    output_dir
    / "cycling_accessibility_district_baseline.csv"
)


cycling_district_accessibility.to_csv(
    cycling_district_checkpoint,
    index=False,
)


print()
print(
    "Population-weighted district "
    "cycling accessibility saved."
)

# ============================================================
# 30. PREPARE AMENITY CATEGORY MAPPING
# ============================================================

amenity_type_categories = (
    amenities[
        [
            "amenity_type",
            "category",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "category",
            "amenity_type",
        ]
    )
    .reset_index(drop=True)
)


category_counts_per_type = (
    amenity_type_categories
    .groupby("amenity_type")[
        "category"
    ]
    .nunique()
)


if (
    category_counts_per_type > 1
).any():
    raise ValueError(
        "At least one amenity type belongs "
        "to more than one category."
    )


amenity_categories = sorted(
    amenity_type_categories[
        "category"
    ].unique()
)


category_to_types = {
    category: (
        amenity_type_categories.loc[
            amenity_type_categories[
                "category"
            ] == category,
            "amenity_type",
        ]
        .tolist()
    )
    for category in amenity_categories
}


print()
print(
    "Amenity categories:",
    len(amenity_categories)
)

# ============================================================
# 31. CATEGORY ACCESSIBILITY PER TARGET GRID CELL
# ============================================================

walking_category_accessibility = pd.DataFrame(
    {
        "grid_id":
        walking_accessibility_normalized[
            "grid_id"
        ].to_numpy()
    }
)


cycling_category_accessibility = pd.DataFrame(
    {
        "grid_id":
        cycling_accessibility_normalized[
            "grid_id"
        ].to_numpy()
    }
)


for category in amenity_categories:

    category_types = (
        category_to_types[
            category
        ]
    )


    walking_category_accessibility[
        category
    ] = (
        walking_accessibility_normalized[
            category_types
        ]
        .mean(axis=1)
    )


    cycling_category_accessibility[
        category
    ] = (
        cycling_accessibility_normalized[
            category_types
        ]
        .mean(axis=1)
    )


walking_category_checkpoint = (
    output_dir
    / "walking_category_accessibility_baseline.csv"
)


cycling_category_checkpoint = (
    output_dir
    / "cycling_category_accessibility_baseline.csv"
)


walking_category_accessibility.to_csv(
    walking_category_checkpoint,
    index=False,
)


cycling_category_accessibility.to_csv(
    cycling_category_checkpoint,
    index=False,
)


print()
print(
    "Walking and cycling category "
    "accessibility saved."
)

# ============================================================
# 32. NORMALIZED SHANNON DIVERSITY
# ============================================================

def calculate_normalized_shannon(
    category_accessibility,
    categories,
):
    """
    Calculate normalized Shannon diversity from category-level
    accessibility scores.

    A value of 0 indicates no category diversity.
    A value of 1 indicates perfectly even accessibility across
    all amenity categories.
    """

    category_values = (
        category_accessibility[
            categories
        ]
        .to_numpy(dtype=float)
    )


    total_accessibility = (
        category_values.sum(axis=1)
    )


    category_shares = np.divide(
        category_values,
        total_accessibility[:, None],
        out=np.zeros_like(
            category_values,
            dtype=float,
        ),
        where=(
            total_accessibility[:, None]
            > 0
        ),
    )


    entropy_terms = np.zeros_like(
        category_shares,
        dtype=float,
    )


    positive_shares = (
        category_shares > 0
    )


    entropy_terms[
        positive_shares
    ] = (
        category_shares[
            positive_shares
        ]
        * np.log(
            category_shares[
                positive_shares
            ]
        )
    )


    shannon = (
        -entropy_terms.sum(axis=1)
        / np.log(
            len(categories)
        )
    )


    return shannon


walking_shannon = (
    walking_category_accessibility[
        ["grid_id"]
    ].copy()
)


walking_shannon[
    "shannon_diversity"
] = calculate_normalized_shannon(
    walking_category_accessibility,
    amenity_categories,
)


cycling_shannon = (
    cycling_category_accessibility[
        ["grid_id"]
    ].copy()
)


cycling_shannon[
    "shannon_diversity"
] = calculate_normalized_shannon(
    cycling_category_accessibility,
    amenity_categories,
)


walking_shannon_checkpoint = (
    output_dir
    / "walking_shannon_diversity_baseline.csv"
)


cycling_shannon_checkpoint = (
    output_dir
    / "cycling_shannon_diversity_baseline.csv"
)


walking_shannon.to_csv(
    walking_shannon_checkpoint,
    index=False,
)


cycling_shannon.to_csv(
    cycling_shannon_checkpoint,
    index=False,
)


print()
print(
    "Walking and cycling Shannon "
    "diversity saved."
)

# ============================================================
# 33. NEIGHBORHOOD SHANNON DIVERSITY
# ============================================================

# ------------------------------------------------------------
# PREPARE NEIGHBORHOOD RESULTS
# ------------------------------------------------------------

walking_neighborhood_shannon = (
    walking_neighborhood_accessibility[
        [
            "district",
            "neighborhood",
            "total_population",
        ]
    ].copy()
)


cycling_neighborhood_shannon = (
    cycling_neighborhood_accessibility[
        [
            "district",
            "neighborhood",
            "total_population",
        ]
    ].copy()
)


# ------------------------------------------------------------
# CALCULATE INTERMEDIATE CATEGORY SCORES
# ------------------------------------------------------------

for category in amenity_categories:

    category_types = category_to_types[
        category
    ]

    walking_neighborhood_shannon[
        category
    ] = (
        walking_neighborhood_accessibility[
            category_types
        ]
        .mean(axis=1)
    )

    cycling_neighborhood_shannon[
        category
    ] = (
        cycling_neighborhood_accessibility[
            category_types
        ]
        .mean(axis=1)
    )


# ------------------------------------------------------------
# CALCULATE NEIGHBORHOOD SHANNON DIVERSITY
# ------------------------------------------------------------

walking_neighborhood_shannon[
    "shannon_diversity"
] = calculate_normalized_shannon(
    walking_neighborhood_shannon,
    amenity_categories,
)


cycling_neighborhood_shannon[
    "shannon_diversity"
] = calculate_normalized_shannon(
    cycling_neighborhood_shannon,
    amenity_categories,
)


# ------------------------------------------------------------
# SAVE NEIGHBORHOOD SHANNON RESULTS
# ------------------------------------------------------------

shannon_output_columns = [
    "district",
    "neighborhood",
    "total_population",
    "shannon_diversity",
]


walking_neighborhood_shannon[
    shannon_output_columns
].to_csv(
    output_dir
    / "walking_shannon_neighborhood_baseline.csv",
    index=False,
)


cycling_neighborhood_shannon[
    shannon_output_columns
].to_csv(
    output_dir
    / "cycling_shannon_neighborhood_baseline.csv",
    index=False,
)


print()
print(
    "Neighborhood Shannon diversity "
    "calculated and saved."
)

# ============================================================
# 34. DISTRICT SHANNON DIVERSITY
# ============================================================

walking_district_shannon = (
    walking_district_accessibility[
        ["district", "total_population"]
    ].copy()
)

cycling_district_shannon = (
    cycling_district_accessibility[
        ["district", "total_population"]
    ].copy()
)


# Calculate intermediate category scores

for category in amenity_categories:

    category_types = category_to_types[category]

    walking_district_shannon[category] = (
        walking_district_accessibility[
            category_types
        ].mean(axis=1)
    )

    cycling_district_shannon[category] = (
        cycling_district_accessibility[
            category_types
        ].mean(axis=1)
    )


# Calculate Shannon diversity

walking_district_shannon["shannon_diversity"] = (
    calculate_normalized_shannon(
        walking_district_shannon,
        amenity_categories,
    )
)

cycling_district_shannon["shannon_diversity"] = (
    calculate_normalized_shannon(
        cycling_district_shannon,
        amenity_categories,
    )
)


# Save results

shannon_district_columns = [
    "district",
    "total_population",
    "shannon_diversity",
]

walking_district_shannon[
    shannon_district_columns
].to_csv(
    output_dir / "walking_shannon_district_baseline.csv",
    index=False,
)

cycling_district_shannon[
    shannon_district_columns
].to_csv(
    output_dir / "cycling_shannon_district_baseline.csv",
    index=False,
)


print()
print("WALKING DISTRICT SHANNON")
print(
    walking_district_shannon[
        shannon_district_columns
    ].to_string(index=False)
)

print()
print("CYCLING DISTRICT SHANNON")
print(
    cycling_district_shannon[
        shannon_district_columns
    ].to_string(index=False)
)

