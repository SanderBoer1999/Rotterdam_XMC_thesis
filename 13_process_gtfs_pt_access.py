# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 14:10:46 2026

@author: sande
"""

"""
Process Dutch GTFS public-transport access locations for the
thesis amenity dataset.
"""

from pathlib import Path
import zipfile

import pandas as pd
import requests

import geopandas as gpd
from shapely.geometry import Point


# ============================================================
# 1. FILE PATHS
# ============================================================

DATA_DIR = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

RAW_AMENITY_DIR = (
    DATA_DIR
    / "amenities"
    / "raw"
)

PROCESSED_AMENITY_DIR = (
    DATA_DIR
    / "amenities"
    / "processed"
)


RAW_AMENITY_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PROCESSED_AMENITY_DIR.mkdir(
    parents=True,
    exist_ok=True
)


GTFS_ZIP_FILE = (
    RAW_AMENITY_DIR
    / "gtfs_nl_raw.zip"
)


# ============================================================
# 2. GTFS SOURCE
# ============================================================

GTFS_URL = (
    "https://gtfs.ovapi.nl/nl/gtfs-nl.zip"
)


# ============================================================
# 3. DOWNLOAD GTFS ZIP ONCE
# ============================================================

if GTFS_ZIP_FILE.exists():

    print(
        "GTFS ZIP already exists:"
    )

    print(
        GTFS_ZIP_FILE
    )

    print(
        "Existing file size:",
        round(
            GTFS_ZIP_FILE.stat().st_size
            / 1024
            / 1024,
            1
        ),
        "MB"
    )

else:

    print(
        "Downloading Dutch GTFS dataset..."
    )

    print(
        "This is a large file and may take a few minutes."
    )


    with requests.get(
        GTFS_URL,
        stream=True,
        timeout=300
    ) as response:

        response.raise_for_status()


        downloaded_bytes = 0

        chunk_size = (
            1024 * 1024
        )


        with open(
            GTFS_ZIP_FILE,
            "wb"
        ) as output_file:

            for chunk in response.iter_content(
                chunk_size=chunk_size
            ):

                if not chunk:

                    continue


                output_file.write(
                    chunk
                )


                downloaded_bytes += len(
                    chunk
                )


                if (
                    downloaded_bytes
                    // (50 * 1024 * 1024)
                    !=
                    (
                        downloaded_bytes
                        - len(chunk)
                    )
                    // (50 * 1024 * 1024)
                ):

                    print(
                        "Downloaded:",
                        round(
                            downloaded_bytes
                            / 1024
                            / 1024,
                            1
                        ),
                        "MB"
                    )


    print(
        "\nGTFS download complete."
    )

    print(
        "Saved to:"
    )

    print(
        GTFS_ZIP_FILE
    )

    print(
        "File size:",
        round(
            GTFS_ZIP_FILE.stat().st_size
            / 1024
            / 1024,
            1
        ),
        "MB"
    )


# ============================================================
# 4. INSPECT ZIP CONTENTS
# ============================================================

print(
    "\nInspecting GTFS ZIP..."
)


with zipfile.ZipFile(
    GTFS_ZIP_FILE,
    "r"
) as gtfs_zip:

    members = gtfs_zip.namelist()


    print(
        "\nFiles in GTFS ZIP:"
    )


    for member in members:

        info = gtfs_zip.getinfo(
            member
        )

        print(
            f"{member}: "
            f"{round(info.file_size / 1024 / 1024, 2)} MB"
        )


# ============================================================
# 5. CHECK REQUIRED GTFS FILES
# ============================================================

required_files = [
    "stops.txt",
    "routes.txt",
    "trips.txt",
    "stop_times.txt"
]


missing_files = [
    file_name
    for file_name in required_files
    if file_name not in members
]


if len(missing_files) > 0:

    raise FileNotFoundError(
        "\nRequired GTFS files missing:\n"
        + "\n".join(
            missing_files
        )
    )


print(
    "\nAll required GTFS files are present."
)


# ============================================================
# 6. LOAD STOPS
# ============================================================

with zipfile.ZipFile(
    GTFS_ZIP_FILE,
    "r"
) as gtfs_zip:

    with gtfs_zip.open(
        "stops.txt"
    ) as file:

        stops = pd.read_csv(
            file,
            dtype=str,
            low_memory=False
        )


print(
    "\nGTFS stops:",
    len(stops)
)


print(
    "\nStops columns:"
)


for column in stops.columns:

    print(
        column
    )


print(
    "\nFirst 10 stops:"
)

print(
    stops
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# 7. LOAD ROUTES
# ============================================================

with zipfile.ZipFile(
    GTFS_ZIP_FILE,
    "r"
) as gtfs_zip:

    with gtfs_zip.open(
        "routes.txt"
    ) as file:

        routes = pd.read_csv(
            file,
            dtype=str,
            low_memory=False
        )


print(
    "\nGTFS routes:",
    len(routes)
)


print(
    "\nRoutes columns:"
)


for column in routes.columns:

    print(
        column
    )


if "route_type" in routes.columns:

    print(
        "\nRoute types:"
    )

    print(
        routes[
            "route_type"
        ]
        .value_counts(
            dropna=False
        )
        .sort_index()
    )


print(
    "\nFirst 10 routes:"
)

print(
    routes
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# 8. LOAD TRIPS
# ============================================================

with zipfile.ZipFile(
    GTFS_ZIP_FILE,
    "r"
) as gtfs_zip:

    with gtfs_zip.open(
        "trips.txt"
    ) as file:

        trips = pd.read_csv(
            file,
            dtype=str,
            low_memory=False
        )


print(
    "\nGTFS trips:",
    len(trips)
)


print(
    "\nTrips columns:"
)


for column in trips.columns:

    print(
        column
    )


print(
    "\nFirst 10 trips:"
)

print(
    trips
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# 9. INSPECT STOP-TIMES HEADER ONLY
# ============================================================

with zipfile.ZipFile(
    GTFS_ZIP_FILE,
    "r"
) as gtfs_zip:

    with gtfs_zip.open(
        "stop_times.txt"
    ) as file:

        stop_times_sample = pd.read_csv(
            file,
            dtype=str,
            nrows=10
        )


print(
    "\nStop-times columns:"
)


for column in stop_times_sample.columns:

    print(
        column
    )


print(
    "\nFirst 10 stop-time records:"
)

print(
    stop_times_sample
    .to_string(
        index=False
    )
)

# ============================================================
# 10. PREPARE GTFS STOP LOCATIONS
# ============================================================

stops[
    "stop_lat_num"
] = pd.to_numeric(
    stops["stop_lat"],
    errors="coerce"
)


stops[
    "stop_lon_num"
] = pd.to_numeric(
    stops["stop_lon"],
    errors="coerce"
)


valid_coordinate_mask = (
    stops["stop_lat_num"].notna()
    &
    stops["stop_lon_num"].notna()
)


stops_spatial = (
    stops[
        valid_coordinate_mask
    ]
    .copy()
)


# Use parent_station as the logical stop identifier where
# available. Otherwise the individual stop_id is retained.

parent_station_clean = (
    stops_spatial[
        "parent_station"
    ]
    .fillna("")
    .astype(str)
    .str.strip()
)


stops_spatial[
    "logical_stop_id"
] = parent_station_clean.where(
    parent_station_clean != "",
    stops_spatial["stop_id"]
)


stop_gdf = gpd.GeoDataFrame(
    stops_spatial,
    geometry=[
        Point(
            longitude,
            latitude
        )
        for longitude, latitude in zip(
            stops_spatial[
                "stop_lon_num"
            ],
            stops_spatial[
                "stop_lat_num"
            ]
        )
    ],
    crs="EPSG:4326"
)


stop_gdf = stop_gdf.to_crs(
    "EPSG:28992"
)


print(
    "\nGTFS stops with valid coordinates:",
    len(stop_gdf)
)


# ============================================================
# 11. LOAD AMENITY REFERENCE AREA
# ============================================================

REFERENCE_AREA_FILE = (
    DATA_DIR
    / "amenity_reference_area_10km.gpkg"
)


if not REFERENCE_AREA_FILE.exists():

    raise FileNotFoundError(
        "\nAmenity reference-area file not found:\n"
        f"{REFERENCE_AREA_FILE}"
    )


reference_area = gpd.read_file(
    REFERENCE_AREA_FILE,
    layer="amenity_reference_area_10km"
)


reference_area = reference_area.to_crs(
    "EPSG:28992"
)


reference_geometry = (
    reference_area
    .geometry
    .union_all()
)


# ============================================================
# 12. IDENTIFY LOGICAL STOPS RELEVANT TO REFERENCE AREA
# ============================================================

inside_reference = stop_gdf[
    stop_gdf.geometry.intersects(
        reference_geometry
    )
].copy()


candidate_logical_stop_ids = set(
    inside_reference[
        "logical_stop_id"
    ]
)


# Include all individual boarding points belonging to a
# logical stop that intersects the reference area.

candidate_stops = stop_gdf[
    stop_gdf[
        "logical_stop_id"
    ]
    .isin(
        candidate_logical_stop_ids
    )
].copy()


candidate_stop_ids = set(
    candidate_stops[
        "stop_id"
    ]
)


print(
    "\nIndividual GTFS stop records inside relevant logical stops:",
    len(candidate_stops)
)


print(
    "Logical GTFS stops relevant to reference area:",
    len(candidate_logical_stop_ids)
)


# ============================================================
# 13. ASSIGN TRANSPORT MODE TO GTFS TRIPS
# ============================================================

ROUTE_TYPE_TO_MODE = {
    "0": "tram",
    "1": "metro",
    "2": "train",
    "3": "bus"
}


relevant_routes = routes[
    routes[
        "route_type"
    ]
    .isin(
        ROUTE_TYPE_TO_MODE.keys()
    )
].copy()


relevant_routes[
    "mode"
] = relevant_routes[
    "route_type"
].map(
    ROUTE_TYPE_TO_MODE
)


trip_modes = trips[
    [
        "trip_id",
        "route_id"
    ]
].merge(
    relevant_routes[
        [
            "route_id",
            "mode"
        ]
    ],
    on="route_id",
    how="inner"
)


trip_mode_map = dict(
    zip(
        trip_modes[
            "trip_id"
        ],
        trip_modes[
            "mode"
        ]
    )
)


print(
    "\nTrips belonging to bus/tram/metro/train:",
    len(trip_mode_map)
)


print(
    "Trips by mode:"
)

print(
    trip_modes[
        "mode"
    ]
    .value_counts()
)


# ============================================================
# 14. SCAN STOP_TIMES AND DETERMINE MODES SERVING EACH STOP
# ============================================================

print(
    "\nScanning stop_times.txt..."
)

print(
    "This is the largest GTFS file and may take several minutes."
)


stop_modes = {}

rows_scanned = 0

chunk_number = 0


with zipfile.ZipFile(
    GTFS_ZIP_FILE,
    "r"
) as gtfs_zip:

    with gtfs_zip.open(
        "stop_times.txt"
    ) as file:

        stop_time_chunks = pd.read_csv(
            file,
            usecols=[
                "trip_id",
                "stop_id"
            ],
            dtype=str,
            chunksize=1_000_000,
            low_memory=False
        )


        for chunk in stop_time_chunks:

            chunk_number += 1

            rows_scanned += len(
                chunk
            )


            # First restrict to boarding points belonging to
            # logical stops relevant to the reference area.

            relevant_chunk = chunk[
                chunk[
                    "stop_id"
                ]
                .isin(
                    candidate_stop_ids
                )
            ].copy()


            if len(relevant_chunk) > 0:

                relevant_chunk[
                    "mode"
                ] = relevant_chunk[
                    "trip_id"
                ].map(
                    trip_mode_map
                )


                relevant_chunk = (
                    relevant_chunk[
                        relevant_chunk[
                            "mode"
                        ]
                        .notna()
                    ]
                    .drop_duplicates(
                        subset=[
                            "stop_id",
                            "mode"
                        ]
                    )
                )


                for (
                    stop_id,
                    group
                ) in relevant_chunk.groupby(
                    "stop_id"
                ):

                    modes = set(
                        group[
                            "mode"
                        ]
                    )


                    if stop_id not in stop_modes:

                        stop_modes[
                            stop_id
                        ] = set()


                    stop_modes[
                        stop_id
                    ].update(
                        modes
                    )


            if chunk_number % 10 == 0:

                print(
                    f"Scanned "
                    f"{rows_scanned:,} "
                    f"stop-time records..."
                )


print(
    "\nFinished scanning stop_times.txt."
)


print(
    "Total stop-time records scanned:",
    f"{rows_scanned:,}"
)


print(
    "Relevant boarding points with service:",
    len(stop_modes)
)

# ============================================================
# 14A. FALLBACK MERGE FOR STOPS WITHOUT PARENT_STATION
# ============================================================

FALLBACK_MERGE_DISTANCE_M = 100.0


serviced_stop_ids = set(
    stop_modes.keys()
)


missing_parent_mask = (
    stop_gdf["parent_station"].isna()
    |
    (
        stop_gdf["parent_station"]
        .astype(str)
        .str.strip()
        ==
        ""
    )
)


fallback_candidates = stop_gdf[
    stop_gdf["stop_id"].isin(
        serviced_stop_ids
    )
    &
    missing_parent_mask
].copy()


fallback_candidates[
    "normalized_stop_name"
] = (
    fallback_candidates[
        "stop_name"
    ]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
)


print(
    "\nServiced stops requiring fallback grouping:",
    len(fallback_candidates)
)


# ------------------------------------------------------------
# Union-find helper
# ------------------------------------------------------------

uf_parent = {
    idx: idx
    for idx in fallback_candidates.index
}


def uf_find(idx):

    while uf_parent[idx] != idx:

        uf_parent[idx] = uf_parent[
            uf_parent[idx]
        ]

        idx = uf_parent[idx]

    return idx


def uf_union(idx_a, idx_b):

    root_a = uf_find(
        idx_a
    )

    root_b = uf_find(
        idx_b
    )


    if root_a != root_b:

        uf_parent[
            root_b
        ] = root_a


# ------------------------------------------------------------
# Cluster same-name stops within 100 metres
# ------------------------------------------------------------

for stop_name, group in fallback_candidates.groupby(
    "normalized_stop_name"
):

    if stop_name == "":

        continue


    group_indices = list(
        group.index
    )


    for i in range(
        len(group_indices)
    ):

        idx_a = group_indices[
            i
        ]

        geometry_a = stop_gdf.at[
            idx_a,
            "geometry"
        ]


        for j in range(
            i + 1,
            len(group_indices)
        ):

            idx_b = group_indices[
                j
            ]

            geometry_b = stop_gdf.at[
                idx_b,
                "geometry"
            ]


            distance_m = geometry_a.distance(
                geometry_b
            )


            if (
                distance_m
                <=
                FALLBACK_MERGE_DISTANCE_M
            ):

                uf_union(
                    idx_a,
                    idx_b
                )

# ------------------------------------------------------------
# Manually merge confirmed same-name stop pairs that lie just
# beyond the 100 m automatic fallback threshold
# ------------------------------------------------------------

manual_fallback_pairs = [
    ("3966421", "3966422"),  # Alblasserdam, Scheldeplein
    ("3960131", "3960132"),  # Capelle a/d IJssel, Schinkelsebaan
    ("3960220", "3960221")   # Ouderkerk a/d IJssel, Rozenlaan
]


stop_id_to_index = dict(
    zip(
        fallback_candidates[
            "stop_id"
        ].astype(str),
        fallback_candidates.index
    )
)


for stop_id_a, stop_id_b in manual_fallback_pairs:

    if (
        stop_id_a in stop_id_to_index
        and
        stop_id_b in stop_id_to_index
    ):

        uf_union(
            stop_id_to_index[
                stop_id_a
            ],
            stop_id_to_index[
                stop_id_b
            ]
        )

    else:

        raise ValueError(
            "Manual fallback pair not found: "
            f"{stop_id_a}, {stop_id_b}"
        )

# ------------------------------------------------------------
# Assign one fallback logical-stop ID to each cluster
# ------------------------------------------------------------

components = {}


for idx in fallback_candidates.index:

    root = uf_find(
        idx
    )


    components.setdefault(
        root,
        []
    ).append(
        idx
    )


fallback_group_count = 0

fallback_boarding_point_count = 0


for members in components.values():

    if len(members) < 2:

        continue


    member_stop_ids = (
        stop_gdf.loc[
            members,
            "stop_id"
        ]
        .astype(str)
        .tolist()
    )


    representative_stop_id = min(
        member_stop_ids
    )


    fallback_logical_id = (
        f"fallback:{representative_stop_id}"
    )


    stop_gdf.loc[
        members,
        "logical_stop_id"
    ] = fallback_logical_id


    fallback_group_count += 1

    fallback_boarding_point_count += len(
        members
    )


print(
    "Fallback logical-stop groups created:",
    fallback_group_count
)


print(
    "Boarding points included in fallback groups:",
    fallback_boarding_point_count
)

# ============================================================
# 15. AGGREGATE BOARDING POINTS TO LOGICAL STOPS
# ============================================================

stop_to_logical = dict(
    zip(
        stop_gdf[
            "stop_id"
        ],
        stop_gdf[
            "logical_stop_id"
        ]
    )
)

logical_modes = {}


for stop_id, modes in stop_modes.items():

    logical_stop_id = stop_to_logical.get(
        stop_id
    )


    if logical_stop_id is None:

        continue


    if logical_stop_id not in logical_modes:

        logical_modes[
            logical_stop_id
        ] = set()


    logical_modes[
        logical_stop_id
    ].update(
        modes
    )


print(
    "\nLogical stops with bus/tram/metro/train service:",
    len(logical_modes)
)


# ============================================================
# 16. CREATE ONE REPRESENTATIVE POINT PER LOGICAL STOP
# ============================================================

serviced_stop_ids = set(
    stop_modes.keys()
)


stop_lookup = (
    stop_gdf
    .drop_duplicates(
        subset="stop_id"
    )
    .set_index(
        "stop_id"
    )
)


logical_stop_records = []


MODE_ORDER = [
    "bus",
    "tram",
    "metro",
    "train"
]


for (
    logical_stop_id,
    modes
) in logical_modes.items():

    group_members = stop_gdf[
        stop_gdf[
            "logical_stop_id"
        ]
        ==
        logical_stop_id
    ].copy()


    service_members = group_members[
        group_members[
            "stop_id"
        ]
        .isin(
            serviced_stop_ids
        )
    ].copy()


    if len(service_members) == 0:

        continue


    # Prefer the explicit parent/station point if the GTFS feed
    # contains one.

    if logical_stop_id in stop_lookup.index:

        parent_row = stop_lookup.loc[
            logical_stop_id
        ]


        representative_geometry = (
            parent_row.geometry
        )


        representative_name = (
            parent_row[
                "stop_name"
            ]
        )


    else:

        # Fallback: centroid of the service boarding points.

        representative_geometry = Point(
            service_members.geometry.x.mean(),
            service_members.geometry.y.mean()
        )


        stop_names = (
            service_members[
                "stop_name"
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )


        if len(stop_names) > 0:

            representative_name = (
                stop_names
                .value_counts()
                .index[0]
            )

        else:

            representative_name = (
                logical_stop_id
            )


    ordered_modes = [
        mode
        for mode in MODE_ORDER
        if mode in modes
    ]


    logical_stop_records.append({
        "logical_stop_id":
            logical_stop_id,

        "name":
            representative_name,

        "all_served_modes":
            "|".join(
                ordered_modes
            ),

        "member_stop_count":
            len(
                service_members
            ),

        "geometry":
            representative_geometry
    })


logical_stops_gdf = gpd.GeoDataFrame(
    logical_stop_records,
    geometry="geometry",
    crs="EPSG:28992"
)


print(
    "\nLogical-stop points created:",
    len(logical_stops_gdf)
)


# ============================================================
# 17. CREATE PT_ACCESS AND TRAIN_STATION AMENITIES
# ============================================================

PT_MODES = {
    "bus",
    "tram",
    "metro"
}


final_records = []


for _, row in logical_stops_gdf.iterrows():

    all_modes = set(
        str(
            row[
                "all_served_modes"
            ]
        )
        .split("|")
    )


    pt_modes = [
        mode
        for mode in [
            "bus",
            "tram",
            "metro"
        ]
        if mode in all_modes
    ]


    if len(pt_modes) > 0:

        final_records.append({
            "amenity_type":
                "pt_access",

            "category":
                "public_transport",

            "source":
                "GTFS",

            "source_id":
                (
                    f"{row['logical_stop_id']}"
                    f":pt_access"
                ),

            "name":
                row["name"],

            "logical_stop_id":
                row[
                    "logical_stop_id"
                ],

            "served_modes":
                "|".join(
                    pt_modes
                ),

            "member_stop_count":
                row[
                    "member_stop_count"
                ],

            "geometry":
                row.geometry
        })


    if "train" in all_modes:

        final_records.append({
            "amenity_type":
                "train_station",

            "category":
                "public_transport",

            "source":
                "GTFS",

            "source_id":
                (
                    f"{row['logical_stop_id']}"
                    f":train_station"
                ),

            "name":
                row["name"],

            "logical_stop_id":
                row[
                    "logical_stop_id"
                ],

            "served_modes":
                "train",

            "member_stop_count":
                row[
                    "member_stop_count"
                ],

            "geometry":
                row.geometry
        })


gtfs_final = gpd.GeoDataFrame(
    final_records,
    geometry="geometry",
    crs="EPSG:28992"
)

# ============================================================
# 17A. RE-FILTER REPRESENTATIVE AMENITY POINTS TO
#      THE 10 KM REFERENCE AREA
# ============================================================

before_final_filter = len(
    gtfs_final
)


gtfs_final = gtfs_final[
    gtfs_final.geometry.intersects(
        reference_geometry
    )
].copy()


print(
    "\nGTFS amenity records before final reference-area filter:",
    before_final_filter
)


print(
    "GTFS amenity records after final reference-area filter:",
    len(gtfs_final)
)


print(
    "Representative amenity points removed:",
    before_final_filter - len(gtfs_final)
)

# ============================================================
# 17B. CHECK FALLBACK STOP GROUPING
# ============================================================

fallback_service_stops = stop_gdf[
    stop_gdf[
        "stop_id"
    ]
    .isin(
        stop_modes.keys()
    )
    &
    stop_gdf[
        "logical_stop_id"
    ]
    .astype(str)
    .str.startswith(
        "fallback:"
    )
].copy()


print(
    "\nServiced boarding points merged through fallback:",
    len(fallback_service_stops)
)


print(
    "Fallback logical stops:",
    fallback_service_stops[
        "logical_stop_id"
    ]
    .nunique()
)


still_unmerged = stop_gdf[
    stop_gdf[
        "stop_id"
    ]
    .isin(
        stop_modes.keys()
    )
    &
    (
        stop_gdf[
            "parent_station"
        ]
        .isna()
        |
        (
            stop_gdf[
                "parent_station"
            ]
            .astype(str)
            .str.strip()
            ==
            ""
        )
    )
    &
    ~stop_gdf[
        "logical_stop_id"
    ]
    .astype(str)
    .str.startswith(
        "fallback:"
    )
].copy()


still_unmerged[
    "normalized_stop_name"
] = (
    still_unmerged[
        "stop_name"
    ]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
)


remaining_name_counts = (
    still_unmerged[
        "normalized_stop_name"
    ]
    .value_counts()
)


remaining_repeated_names = (
    remaining_name_counts[
        remaining_name_counts > 1
    ]
)


print(
    "Serviced no-parent stops left as singletons:",
    len(still_unmerged)
)


print(
    "Repeated names still remaining among those singletons:",
    len(remaining_repeated_names)
)


if len(
    remaining_repeated_names
) > 0:

    print(
        "\nRemaining repeated stop names:"
    )

    print(
        remaining_repeated_names
    )

# ============================================================
# 17C. INSPECT REMAINING REPEATED NO-PARENT STOPS
# ============================================================

if len(remaining_repeated_names) > 0:

    repeated_singletons = still_unmerged[
        still_unmerged[
            "normalized_stop_name"
        ]
        .isin(
            remaining_repeated_names.index
        )
    ].copy()


    print(
        "\nDETAILS OF REMAINING REPEATED STOPS:"
    )


    for stop_name, group in repeated_singletons.groupby(
        "normalized_stop_name"
    ):

        print(
            "\nStop name:",
            stop_name
        )


        print(
            group[
                [
                    "stop_id",
                    "stop_name",
                    "stop_lat",
                    "stop_lon"
                ]
            ]
            .to_string(
                index=False
            )
        )


        group_indices = list(
            group.index
        )


        for i in range(
            len(group_indices)
        ):

            for j in range(
                i + 1,
                len(group_indices)
            ):

                idx_a = group_indices[
                    i
                ]

                idx_b = group_indices[
                    j
                ]


                distance_m = (
                    group.at[
                        idx_a,
                        "geometry"
                    ]
                    .distance(
                        group.at[
                            idx_b,
                            "geometry"
                        ]
                    )
                )


                print(
                    "Distance between",
                    group.at[
                        idx_a,
                        "stop_id"
                    ],
                    "and",
                    group.at[
                        idx_b,
                        "stop_id"
                    ],
                    ":",
                    round(
                        distance_m,
                        1
                    ),
                    "m"
                )

# ============================================================
# 18. FINAL QUALITY CHECKS
# ============================================================

print(
    "\nFINAL GTFS AMENITY COUNTS:"
)


print(
    gtfs_final[
        "amenity_type"
    ]
    .value_counts()
)


print(
    "\nPT access by served mode combination:"
)


print(
    gtfs_final[
        gtfs_final[
            "amenity_type"
        ]
        ==
        "pt_access"
    ][
        "served_modes"
    ]
    .value_counts()
)


print(
    "\nDuplicate source IDs:",
    gtfs_final[
        "source_id"
    ]
    .duplicated()
    .sum()
)


print(
    "\nGeometry types:"
)

print(
    gtfs_final
    .geometry
    .geom_type
    .value_counts()
)


print(
    "\nCRS:",
    gtfs_final.crs
)


# ============================================================
# 19. SAVE FINAL GTFS DATASET
# ============================================================

OUTPUT_FILE = (
    PROCESSED_AMENITY_DIR
    / "gtfs_public_transport_processed.gpkg"
)


OUTPUT_LAYER = (
    "gtfs_public_transport"
)


if OUTPUT_FILE.exists():

    OUTPUT_FILE.unlink()


gtfs_final.to_file(
    OUTPUT_FILE,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)


print(
    "\nSaved final GTFS dataset to:"
)

print(
    OUTPUT_FILE
)


print(
    "Layer:",
    OUTPUT_LAYER
)
