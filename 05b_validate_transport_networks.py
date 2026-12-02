# -*- coding: utf-8 -*-
"""
Created on Mon Sep  7 19:23:14 2026

@author: sande
"""

import osmnx as ox
import networkx as nx
from pyproj import CRS


# --------------------------------------------------
# Load saved networks
# --------------------------------------------------

walking_graph_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\walking_network.graphml"

cycling_graph_path = r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\cycling_network.graphml"


walking_graph = ox.load_graphml(
    walking_graph_path
)

cycling_graph = ox.load_graphml(
    cycling_graph_path
)


# --------------------------------------------------
# Convert network edges to GeoDataFrames
# --------------------------------------------------

walking_edges = ox.graph_to_gdfs(
    walking_graph,
    nodes=False,
    edges=True
)

cycling_edges = ox.graph_to_gdfs(
    cycling_graph,
    nodes=False,
    edges=True
)


# --------------------------------------------------
# Basic network validation
# --------------------------------------------------

# Validate coordinate reference systems
walking_crs = CRS.from_user_input(
    walking_graph.graph["crs"]
)

cycling_crs = CRS.from_user_input(
    cycling_graph.graph["crs"]
)

assert walking_crs.to_epsg() == 28992
assert cycling_crs.to_epsg() == 28992

assert len(walking_graph.nodes) > 0
assert len(walking_graph.edges) > 0

assert len(cycling_graph.nodes) > 0
assert len(cycling_graph.edges) > 0

assert walking_edges["length"].notna().all()
assert (walking_edges["length"] > 0).all()

assert cycling_edges["length"].notna().all()
assert (cycling_edges["length"] > 0).all()


print("Basic network validation passed.")


# --------------------------------------------------
# Network sizes
# --------------------------------------------------

print(
    "\nWalking network nodes:",
    len(walking_graph.nodes)
)

print(
    "Walking network edges:",
    len(walking_graph.edges)
)

print(
    "Cycling network nodes:",
    len(cycling_graph.nodes)
)

print(
    "Cycling network edges:",
    len(cycling_graph.edges)
)


# --------------------------------------------------
# Connectivity
# --------------------------------------------------

walking_components = nx.number_weakly_connected_components(
    walking_graph
)

cycling_components = nx.number_weakly_connected_components(
    cycling_graph
)

print(
    "\nWalking weakly connected components:",
    walking_components
)

print(
    "Cycling weakly connected components:",
    cycling_components
)


# --------------------------------------------------
# Inspect road and path classifications
# --------------------------------------------------

print("\nWalking network highway classifications:")

print(
    walking_edges["highway"]
    .astype(str)
    .value_counts()
    .head(30)
    .to_string()
)


print("\nCycling network highway classifications:")

print(
    cycling_edges["highway"]
    .astype(str)
    .value_counts()
    .head(30)
    .to_string()
)


# --------------------------------------------------
# Check motorway edges
# --------------------------------------------------

walking_motorways = walking_edges[
    walking_edges["highway"]
    .astype(str)
    .str.contains(
        "motorway",
        case=False,
        na=False
    )
]

cycling_motorways = cycling_edges[
    cycling_edges["highway"]
    .astype(str)
    .str.contains(
        "motorway",
        case=False,
        na=False
    )
]


print(
    "\nWalking motorway edges:",
    len(walking_motorways)
)

print(
    "Cycling motorway edges:",
    len(cycling_motorways)
)


# --------------------------------------------------
# Inspect access attributes
# --------------------------------------------------

access_columns = [
    "access",
    "foot",
    "bicycle"
]


print("\nWalking network access attributes:")

for column in access_columns:
    if column in walking_edges.columns:

        print(
            "\n",
            column
        )

        print(
            walking_edges[column]
            .astype(str)
            .value_counts()
            .head(20)
            .to_string()
        )


print("\nCycling network access attributes:")

for column in access_columns:
    if column in cycling_edges.columns:

        print(
            "\n",
            column
        )

        print(
            cycling_edges[column]
            .astype(str)
            .value_counts()
            .head(20)
            .to_string()
        )


# --------------------------------------------------
# Inspect access=no edges
# --------------------------------------------------

if "access" in walking_edges.columns:

    walking_access_no = walking_edges[
        walking_edges["access"]
        .astype(str)
        .str.contains(
            r"\bno\b",
            case=False,
            na=False
        )
    ]

else:

    walking_access_no = walking_edges.iloc[0:0].copy()


if "access" in cycling_edges.columns:

    cycling_access_no = cycling_edges[
        cycling_edges["access"]
        .astype(str)
        .str.contains(
            r"\bno\b",
            case=False,
            na=False
        )
    ]

else:

    cycling_access_no = cycling_edges.iloc[0:0].copy()


print(
    "\nWalking access=no edges:",
    len(walking_access_no)
)

print(
    "Cycling access=no edges:",
    len(cycling_access_no)
)


print("\nWalking access=no highway types:")

print(
    walking_access_no["highway"]
    .astype(str)
    .value_counts()
    .head(20)
    .to_string()
)


print("\nCycling access=no highway types:")

print(
    cycling_access_no["highway"]
    .astype(str)
    .value_counts()
    .head(20)
    .to_string()
)


# --------------------------------------------------
# Inspect trunk and trunk-link edges
# --------------------------------------------------

walking_trunk_edges = walking_edges[
    walking_edges["highway"]
    .astype(str)
    .str.contains(
        "trunk|trunk_link",
        case=False,
        na=False
    )
]


cycling_trunk_edges = cycling_edges[
    cycling_edges["highway"]
    .astype(str)
    .str.contains(
        "trunk|trunk_link",
        case=False,
        na=False
    )
]


print(
    "\nWalking trunk-type edges:",
    len(walking_trunk_edges)
)

print(
    "Cycling trunk-type edges:",
    len(cycling_trunk_edges)
)


# --------------------------------------------------
# Export questionable edges for visual inspection
# --------------------------------------------------

walking_access_no.to_file(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\walking_access_no_validation.gpkg",
    layer="walking_access_no",
    driver="GPKG"
)


cycling_access_no.to_file(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\cycling_access_no_validation.gpkg",
    layer="cycling_access_no",
    driver="GPKG"
)


walking_trunk_edges.to_file(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\walking_trunk_validation.gpkg",
    layer="walking_trunk",
    driver="GPKG"
)


cycling_trunk_edges.to_file(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed\cycling_trunk_validation.gpkg",
    layer="cycling_trunk",
    driver="GPKG"
)


print(
    "\nValidation completed successfully."
)

print(
    "Questionable edge subsets exported for visual inspection in QGIS."
)