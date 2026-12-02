# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 15:27:23 2026

@author: sande
"""

"""
Snap all final amenity locations to the walking and cycling
routing networks.

For each amenity this script stores:
- nearest walking-network node
- straight-line connector distance to that node
- nearest cycling-network node
- straight-line connector distance to that node
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox

from pyproj import CRS


# ============================================================
# 1. FILE PATHS
# ============================================================

DATA_DIR = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)


AMENITY_FILE = (
    DATA_DIR
    / "amenities"
    / "processed"
    / "amenities_final.gpkg"
)


AMENITY_LAYER = (
    "amenities_final"
)


WALK_GRAPH_FILE = (
    DATA_DIR
    / "walking_network.graphml"
)


CYCLE_GRAPH_FILE = (
    DATA_DIR
    / "cycling_network.graphml"
)


OUTPUT_FILE = (
    DATA_DIR
    / "amenities"
    / "processed"
    / "amenities_snapped_to_networks.gpkg"
)


OUTPUT_LAYER = (
    "amenities_snapped"
)


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

for file_path in [
    AMENITY_FILE,
    WALK_GRAPH_FILE,
    CYCLE_GRAPH_FILE
]:

    if not file_path.exists():

        raise FileNotFoundError(
            "\nRequired input file not found:\n"
            f"{file_path}"
        )


# ============================================================
# 3. LOAD FINAL AMENITIES
# ============================================================

amenities = gpd.read_file(
    AMENITY_FILE,
    layer=AMENITY_LAYER
)


print(
    "Loaded final amenities:",
    len(amenities)
)


print(
    "Amenity CRS:",
    amenities.crs
)


if amenities.crs is None:

    raise ValueError(
        "Amenity dataset has no CRS."
    )


if amenities.crs.to_epsg() != 28992:

    amenities = amenities.to_crs(
        "EPSG:28992"
    )


if not (
    amenities.geometry.geom_type
    ==
    "Point"
).all():

    raise ValueError(
        "Amenity dataset contains non-point geometries."
    )


# ============================================================
# 4. LOAD WALKING NETWORK
# ============================================================

print(
    "\nLoading walking network..."
)


G_walk = ox.load_graphml(
    WALK_GRAPH_FILE
)


print(
    "Walking-network nodes:",
    len(G_walk.nodes)
)


print(
    "Walking-network edges:",
    len(G_walk.edges)
)


print(
    "Walking-network CRS:",
    G_walk.graph.get(
        "crs"
    )
)


# ============================================================
# 5. LOAD CYCLING NETWORK
# ============================================================

print(
    "\nLoading cycling network..."
)


G_cycle = ox.load_graphml(
    CYCLE_GRAPH_FILE
)


print(
    "Cycling-network nodes:",
    len(G_cycle.nodes)
)


print(
    "Cycling-network edges:",
    len(G_cycle.edges)
)


print(
    "Cycling-network CRS:",
    G_cycle.graph.get(
        "crs"
    )
)


# ============================================================
# 6. ENSURE BOTH NETWORKS USE EPSG:28992
# ============================================================

def ensure_rd_crs(
    graph,
    graph_name
):

    graph_crs_raw = graph.graph.get(
        "crs"
    )


    if graph_crs_raw is None:

        raise ValueError(
            f"{graph_name} network has no CRS."
        )


    graph_crs = CRS.from_user_input(
        graph_crs_raw
    )


    print(
        f"\n{graph_name} interpreted CRS:",
        graph_crs
    )


    if graph_crs.to_epsg() != 28992:

        print(
            f"Projecting {graph_name} network "
            f"to EPSG:28992..."
        )


        graph = ox.project_graph(
            graph,
            to_crs="EPSG:28992"
        )


    else:

        print(
            f"{graph_name} network already uses "
            f"EPSG:28992."
        )


    return graph


G_walk = ensure_rd_crs(
    G_walk,
    "Walking"
)


G_cycle = ensure_rd_crs(
    G_cycle,
    "Cycling"
)


# ============================================================
# 7. PREPARE AMENITY COORDINATES
# ============================================================

amenity_x = (
    amenities.geometry.x
    .to_numpy()
)


amenity_y = (
    amenities.geometry.y
    .to_numpy()
)


# ============================================================
# 8. SNAP AMENITIES TO WALKING NETWORK
# ============================================================

print(
    "\nSnapping amenities to walking network..."
)


walk_nodes, walk_distances = (
    ox.distance.nearest_nodes(
        G_walk,
        X=amenity_x,
        Y=amenity_y,
        return_dist=True
    )
)


amenities[
    "walk_node"
] = walk_nodes


amenities[
    "walk_snap_m"
] = walk_distances


print(
    "Walking snaps completed:",
    len(walk_nodes)
)


# ============================================================
# 9. SNAP AMENITIES TO CYCLING NETWORK
# ============================================================

print(
    "\nSnapping amenities to cycling network..."
)


cycle_nodes, cycle_distances = (
    ox.distance.nearest_nodes(
        G_cycle,
        X=amenity_x,
        Y=amenity_y,
        return_dist=True
    )
)


amenities[
    "cycle_node"
] = cycle_nodes


amenities[
    "cycle_snap_m"
] = cycle_distances


print(
    "Cycling snaps completed:",
    len(cycle_nodes)
)


# ============================================================
# 10. CHECK FOR MISSING SNAP RESULTS
# ============================================================

print(
    "\nMissing walking nodes:",
    amenities[
        "walk_node"
    ]
    .isna()
    .sum()
)


print(
    "Missing walking snap distances:",
    amenities[
        "walk_snap_m"
    ]
    .isna()
    .sum()
)


print(
    "Missing cycling nodes:",
    amenities[
        "cycle_node"
    ]
    .isna()
    .sum()
)


print(
    "Missing cycling snap distances:",
    amenities[
        "cycle_snap_m"
    ]
    .isna()
    .sum()
)


# ============================================================
# 11. SNAP-DISTANCE SUMMARY
# ============================================================

def print_snap_summary(
    data,
    column,
    label
):

    values = data[
        column
    ]


    print(
        f"\n{label} SNAP-DISTANCE SUMMARY"
    )


    print(
        "Minimum:",
        round(
            values.min(),
            1
        ),
        "m"
    )


    print(
        "Median:",
        round(
            values.median(),
            1
        ),
        "m"
    )


    print(
        "Mean:",
        round(
            values.mean(),
            1
        ),
        "m"
    )


    print(
        "95th percentile:",
        round(
            values.quantile(
                0.95
            ),
            1
        ),
        "m"
    )


    print(
        "Maximum:",
        round(
            values.max(),
            1
        ),
        "m"
    )


    for threshold in [
        50,
        100,
        250,
        500
    ]:

        count = int(
            (
                values
                >
                threshold
            )
            .sum()
        )


        print(
            f"Over {threshold} m:",
            count
        )


print_snap_summary(
    amenities,
    "walk_snap_m",
    "WALKING"
)


print_snap_summary(
    amenities,
    "cycle_snap_m",
    "CYCLING"
)


# ============================================================
# 12. INSPECT LARGEST WALKING SNAP DISTANCES
# ============================================================

print(
    "\n20 LARGEST WALKING SNAP DISTANCES:"
)


print(
    amenities[
        [
            "amenity_id",
            "amenity_type",
            "name",
            "walk_snap_m"
        ]
    ]
    .sort_values(
        "walk_snap_m",
        ascending=False
    )
    .head(20)
    .to_string(
        index=False
    )
)


# ============================================================
# 13. INSPECT LARGEST CYCLING SNAP DISTANCES
# ============================================================

print(
    "\n20 LARGEST CYCLING SNAP DISTANCES:"
)


print(
    amenities[
        [
            "amenity_id",
            "amenity_type",
            "name",
            "cycle_snap_m"
        ]
    ]
    .sort_values(
        "cycle_snap_m",
        ascending=False
    )
    .head(20)
    .to_string(
        index=False
    )
)


# ============================================================
# 14. FINAL CHECK
# ============================================================

print(
    "\nAmenity records after snapping:",
    len(amenities)
)


print(
    "Unique amenity IDs:",
    amenities[
        "amenity_id"
    ]
    .nunique()
)


print(
    "CRS:",
    amenities.crs
)


# ============================================================
# 15. SAVE SNAPPED AMENITIES
# ============================================================

if OUTPUT_FILE.exists():

    OUTPUT_FILE.unlink()


amenities.to_file(
    OUTPUT_FILE,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)


print(
    "\nSaved snapped amenity dataset to:"
)

print(
    OUTPUT_FILE
)


print(
    "Layer:",
    OUTPUT_LAYER
)