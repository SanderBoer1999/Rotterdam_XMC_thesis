# -*- coding: utf-8 -*-
"""
Created on Sat Oct  3 16:28:01 2026

@author: sande
"""

"""
Process and clean OpenStreetMap amenity data.

Created for the TIL MSc thesis amenity dataset.
"""

from pathlib import Path

import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree


# ============================================================
# 1. FILE PATHS
# ============================================================

DATA_DIR = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

RAW_OSM_FILE = (
    DATA_DIR
    / "amenities"
    / "raw"
    / "osm_amenities_raw.gpkg"
)

PROCESSED_AMENITY_DIR = (
    DATA_DIR
    / "amenities"
    / "processed"
)

PROCESSED_AMENITY_DIR.mkdir(
    parents=True,
    exist_ok=True
)

GP_REVIEW_FILE = (
    PROCESSED_AMENITY_DIR
    / "gp_manual_review.csv"
)

POINT_POLYGON_REVIEW_FILE = (
    PROCESSED_AMENITY_DIR
    / "osm_point_polygon_review.csv"
)


# ============================================================
# 2. LOAD RAW OSM DATA
# ============================================================

osm_points = gpd.read_file(
    RAW_OSM_FILE,
    layer="points"
)

osm_polygons = gpd.read_file(
    RAW_OSM_FILE,
    layer="polygons"
)

osm_lines = gpd.read_file(
    RAW_OSM_FILE,
    layer="lines"
)

osm_raw = gpd.GeoDataFrame(
    pd.concat(
        [
            osm_points,
            osm_polygons,
            osm_lines
        ],
        ignore_index=True
    ),
    geometry="geometry",
    crs=osm_points.crs
)

print(
    "\nRaw OSM objects loaded:",
    len(osm_raw)
)


# ============================================================
# 3. CLASSIFY STANDARD OSM AMENITIES
# ============================================================

classification_rules = {

    "supermarket":
        osm_raw["shop"] == "supermarket",

    "grocery_store":
        osm_raw["shop"] == "convenience",

    "restaurant":
        osm_raw["amenity"] == "restaurant",

    "hairdresser":
        osm_raw["shop"] == "hairdresser",

    "parcel_locker":
        osm_raw["amenity"] == "parcel_locker",

    "bank_atm":
        osm_raw["amenity"].isin(
            ["bank", "atm"]
        ),

    "pharmacy":
        osm_raw["amenity"] == "pharmacy",

    "dentist":
        osm_raw["amenity"] == "dentist",

    "park":
        osm_raw["leisure"] == "park",

    "playground":
        osm_raw["leisure"] == "playground",

    "gym":
        osm_raw["leisure"] == "fitness_centre",

    "library":
        osm_raw["amenity"] == "library",

    "cinema_theatre":
        osm_raw["amenity"].isin(
            ["cinema", "theatre"]
        ),

    "community_centre":
        osm_raw["amenity"] == "community_centre"
}


osm_processed = osm_raw.copy()

osm_processed["amenity_type"] = None


for amenity_type, condition in classification_rules.items():

    osm_processed.loc[
        condition,
        "amenity_type"
    ] = amenity_type


# ============================================================
# 4. IDENTIFY GP CANDIDATES
# ============================================================

gp_candidates = osm_processed[
    (
        (
            osm_processed["amenity"] == "doctors"
        )
        |
        (
            osm_processed["healthcare"].isin(
                [
                    "doctor",
                    "centre",
                    "physiotherapist"
                ]
            )
        )
    )
    &
    (
        osm_processed["amenity_type"].isna()
    )
].copy()


print(
    "\nGP candidates:",
    len(gp_candidates)
)


gp_candidates["speciality_clean"] = (
    gp_candidates["healthcare:speciality"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)


gp_candidates["gp_status"] = "unknown"


# Explicit general-practice classification
gp_candidates.loc[
    gp_candidates[
        "speciality_clean"
    ].str.contains(
        "general",
        na=False
    ),
    "gp_status"
] = "explicit_gp"


# Explicit specialist classification
gp_candidates.loc[
    (
        gp_candidates["speciality_clean"] != ""
    )
    &
    (
        ~gp_candidates[
            "speciality_clean"
        ].str.contains(
            "general",
            na=False
        )
    ),
    "gp_status"
] = "explicit_specialist"


# Name-based GP identification
gp_name = (
    gp_candidates["name"]
    .fillna("")
    .astype(str)
    .str.lower()
)


clear_gp_name = gp_name.str.contains(
    (
        r"huisarts|huisartsen|"
        r"huisartspraktijk|"
        r"huisartsenpraktijk|"
        r"doktershuis"
    ),
    regex=True,
    na=False
)


gp_candidates.loc[
    (
        gp_candidates["gp_status"] == "unknown"
    )
    &
    clear_gp_name,
    "gp_status"
] = "name_confirmed_gp"


# Explicitly validated GP
gp_candidates.loc[
    (
        gp_candidates["gp_status"] == "unknown"
    )
    &
    (
        gp_candidates["name"]
        == "Quin Dokters Puttershoek"
    ),
    "gp_status"
] = "name_confirmed_gp"


# Explicitly validated non-GP facilities
clear_non_gp_names = [
    "Fysio Fit Delft Zuid",
    "JGZ",
    "Praktijk Chiropraktie M.H. den Baars",
    "Youz Spijkenisse"
]


gp_candidates.loc[
    (
        gp_candidates["gp_status"] == "unknown"
    )
    &
    (
        gp_candidates["name"].isin(
            clear_non_gp_names
        )
    ),
    "gp_status"
] = "name_confirmed_non_gp"

# ============================================================
# MANUALLY VALIDATED GP LOCATIONS
# ============================================================

manually_confirmed_gp_ids = {
    "2660390993",
    "2790962700",
    "5345582225",
    "4599544624",
    "254954151",
    "2765742846",
    "6145333847",
    "5422149941",
    "254995890",
    "4096974538",
    "13695843280",
    "2610269238",
    "4016800392",
    "2631766663",
    "44338430",
    "254472876",
    "2814027647",
    "254773056",
    "1934419097",
    "44382857",
    "1998975756",
    "6749189694",
    "1685907692",
    "2160647565",
    "2796631375",
    "2788829190",
    "13688738074",
    "2777738804",
    "8570055837",
    "915427930",
    "2765448266",
    "11842365955",
    "254952648",
    "4528477634",
    "2791447697"
}


gp_candidates.loc[
    (
        gp_candidates["gp_status"] == "unknown"
    )
    &
    (
        gp_candidates["id"]
        .astype(str)
        .isin(manually_confirmed_gp_ids)
    ),
    "gp_status"
] = "manual_confirmed_gp"

# ============================================================
# 5. ASSIGN CONFIRMED GP LOCATIONS
# ============================================================

confirmed_gp_statuses = [
    "explicit_gp",
    "name_confirmed_gp",
    "manual_confirmed_gp"
]

confirmed_gp_ids = gp_candidates.loc[
    gp_candidates["gp_status"].isin(
        confirmed_gp_statuses
    ),
    [
        "element",
        "id"
    ]
].copy()


confirmed_gp_keys = set(
    zip(
        confirmed_gp_ids["element"],
        confirmed_gp_ids["id"]
    )
)


gp_mask = [
    (element, osm_id) in confirmed_gp_keys
    for element, osm_id in zip(
        osm_processed["element"],
        osm_processed["id"]
    )
]


osm_processed.loc[
    gp_mask,
    "amenity_type"
] = "gp"


print(
    "Confirmed GP locations:",
    (
        osm_processed["amenity_type"]
        == "gp"
    ).sum()
)


# ============================================================
# 6. EXPORT UNRESOLVED GP CASES
# ============================================================

gp_review = gp_candidates[
    gp_candidates["gp_status"] == "unknown"
].copy()


gp_review_columns = [
    "element",
    "id",
    "name",
    "amenity",
    "healthcare",
    "healthcare:speciality",
    "operator",
    "website"
]


gp_review_columns = [
    col
    for col in gp_review_columns
    if col in gp_review.columns
]


gp_review[
    gp_review_columns
].to_csv(
    GP_REVIEW_FILE,
    index=False,
    encoding="utf-8-sig"
)


print(
    "\nGP cases requiring manual review:",
    len(gp_review)
)

print(
    "GP review saved to:",
    GP_REVIEW_FILE
)


# ============================================================
# 7. KEEP CONFIRMED AMENITY OBJECTS
# ============================================================

osm_confirmed = osm_processed[
    osm_processed[
        "amenity_type"
    ].notna()
].copy()


print(
    "\nConfirmed OSM amenity objects:",
    len(osm_confirmed)
)

print(
    "\nConfirmed objects by amenity type:"
)

print(
    osm_confirmed[
        "amenity_type"
    ].value_counts()
)


# ============================================================
# 8. REPROJECT TO DUTCH RD
# ============================================================

osm_confirmed = osm_confirmed.to_crs(
    "EPSG:28992"
)


osm_confirmed[
    "original_geometry_type"
] = (
    osm_confirmed.geometry.geom_type
)


# ============================================================
# 9. STANDARDIZE ALL GEOMETRIES TO POINTS
# ============================================================

def standardize_osm_geometry(geometry):

    if geometry is None or geometry.is_empty:
        return None

    if geometry.geom_type == "Point":
        return geometry

    if geometry.geom_type in [
        "Polygon",
        "MultiPolygon"
    ]:
        return geometry.representative_point()

    if geometry.geom_type in [
        "LineString",
        "MultiLineString"
    ]:
        return geometry.interpolate(
            0.5,
            normalized=True
        )

    return None


osm_confirmed["geometry"] = (
    osm_confirmed.geometry.apply(
        standardize_osm_geometry
    )
)


osm_confirmed = gpd.GeoDataFrame(
    osm_confirmed,
    geometry="geometry",
    crs="EPSG:28992"
)


osm_confirmed["name_clean"] = (
    osm_confirmed["name"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
)


# ============================================================
# 10. INITIALIZE DEDUPLICATED DATASET
# ============================================================

osm_dedup = osm_confirmed.copy()


osm_dedup["merged_count"] = 1


osm_dedup["merged_osm_ids"] = (
    osm_dedup["element"].astype(str)
    + ":"
    + osm_dedup["id"].astype(str)
)


# ============================================================
# 11. HELPER FUNCTION FOR MULTI-MACHINE ATM SITES
# ============================================================

def merge_close_provider_sites(
    dataframe,
    provider_mask,
    provider_name,
    radius_m=5.0
):

    provider = dataframe.loc[
        provider_mask
    ].copy()

    provider[
        "source_index"
    ] = provider.index

    provider = provider.reset_index(
        drop=True
    )

    if len(provider) == 0:
        return dataframe


    coords = list(
        zip(
            provider.geometry.x,
            provider.geometry.y
        )
    )


    tree = cKDTree(coords)

    pairs = tree.query_pairs(
        r=radius_m
    )


    parent = list(
        range(len(provider))
    )


    def find(x):

        while parent[x] != x:

            parent[x] = parent[
                parent[x]
            ]

            x = parent[x]

        return x


    def union(a, b):

        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a


    for a, b in pairs:
        union(a, b)


    provider["cluster_id"] = [
        find(i)
        for i in range(len(provider))
    ]


    indices_to_remove = []


    for cluster_id, group in provider.groupby(
        "cluster_id"
    ):

        original_indices = (
            group["source_index"]
            .astype(int)
            .tolist()
        )

        keep_index = original_indices[0]


        # Standardize provider identification
        dataframe.at[
            keep_index,
            "name"
        ] = provider_name

        dataframe.at[
            keep_index,
            "name_clean"
        ] = provider_name.lower()


        if len(group) == 1:
            continue


        # Centre point of machines belonging to one site
        site_geometry = (
            group.geometry
            .union_all()
            .centroid
        )


        dataframe.at[
            keep_index,
            "geometry"
        ] = site_geometry


        # Preserve provenance
        dataframe.at[
            keep_index,
            "merged_count"
        ] = int(
            group[
                "merged_count"
            ].sum()
        )


        dataframe.at[
            keep_index,
            "merged_osm_ids"
        ] = ";".join(
            group[
                "merged_osm_ids"
            ].astype(str)
        )


        indices_to_remove.extend(
            original_indices[1:]
        )


    dataframe = dataframe.drop(
        index=indices_to_remove
    ).copy()


    dataframe = dataframe.reset_index(
        drop=True
    )


    return dataframe


# ============================================================
# 12. MERGE GELDMAAT MACHINE RECORDS INTO ATM SITES
# ============================================================

geldmaat_name = (
    osm_dedup["name"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)

geldmaat_operator = (
    osm_dedup["operator"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)

geldmaat_brand = (
    osm_dedup["brand"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)


geldmaat_mask = (
    (
        osm_dedup["amenity_type"]
        == "bank_atm"
    )
    &
    (
        (geldmaat_name == "geldmaat")
        |
        (geldmaat_operator == "geldmaat")
        |
        (geldmaat_brand == "geldmaat")
    )
)


geldmaat_before = int(
    geldmaat_mask.sum()
)


osm_dedup = merge_close_provider_sites(
    dataframe=osm_dedup,
    provider_mask=geldmaat_mask,
    provider_name="Geldmaat",
    radius_m=5.0
)


geldmaat_after = (
    (
        osm_dedup["amenity_type"]
        == "bank_atm"
    )
    &
    (
        osm_dedup["name_clean"]
        == "geldmaat"
    )
).sum()


print(
    "\nGeldmaat objects before clustering:",
    geldmaat_before
)

print(
    "Geldmaat sites after clustering:",
    geldmaat_after
)


# ============================================================
# 13. MERGE EURONET MACHINE RECORDS INTO ATM SITES
# ============================================================

euronet_operator = (
    osm_dedup["operator"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)

euronet_brand = (
    osm_dedup["brand"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.strip()
)


euronet_mask = (
    (
        osm_dedup["amenity_type"]
        == "bank_atm"
    )
    &
    (
        (euronet_operator == "euronet")
        |
        (euronet_brand == "euronet")
    )
)


euronet_before = int(
    euronet_mask.sum()
)


osm_dedup = merge_close_provider_sites(
    dataframe=osm_dedup,
    provider_mask=euronet_mask,
    provider_name="Euronet",
    radius_m=5.0
)


euronet_after = (
    (
        osm_dedup["amenity_type"]
        == "bank_atm"
    )
    &
    (
        osm_dedup["name_clean"]
        == "euronet"
    )
).sum()


print(
    "\nEuronet objects before clustering:",
    euronet_before
)

print(
    "Euronet sites after clustering:",
    euronet_after
)


# ============================================================
# 14. REMOVE CONFIRMED NON-BANK DUPLICATES
# ============================================================

# These cases were manually inspected and confirmed
# as duplicate representations of the same facility.

duplicate_ids_to_remove = {

    # Apotheek Botlek:
    # retain node 2742725699
    "936745778",

    # Natuurspeeltuin Nieuwlandpark:
    # retain polygon 675240948
    "6323690371",

    # Noo.Me:
    # retain addressed node 12434636437
    "1949308402",

    # Il Siciliano:
    # retain Voorstraat 30 node 2752341747
    "2752342745"
}


before_nonbank_cleanup = len(
    osm_dedup
)


osm_dedup = osm_dedup[
    ~osm_dedup["id"]
    .astype(str)
    .isin(
        duplicate_ids_to_remove
    )
].copy()


osm_dedup = osm_dedup.reset_index(
    drop=True
)


print(
    "\nConfirmed non-bank duplicate objects removed:",
    before_nonbank_cleanup
    - len(osm_dedup)
)

# ============================================================
# 15. REMOVE CONFIRMED POINT/POLYGON DUPLICATES
# ============================================================
#
# These cases were manually inspected.
#
# Playground:
# retain the polygon representation and remove the point.
#
# Community centres and restaurant:
# retain the richer POI point and remove the polygon.
# ============================================================

point_polygon_ids_to_remove = {

    # --------------------------------------------------------
    # PLAYGROUNDS
    # Keep polygons; remove duplicate points
    # --------------------------------------------------------

    "4102540102",     # Natuurspeeltuin
    "6323690364",     # Speeleiland de Babber
    "4771874136",     # het Drakenbos
    "2784625137",     # Avonturenspeeltuin Pietje Bell
    "3696871226",     # Speelpark BoTu

    "3559342692",
    "4141160266",
    "5248709042",
    "8285980853",
    "9739958525",
    "9947041790",
    "10009474252",
    "10882759429",
    "11215896285",
    "11691969886",

    # --------------------------------------------------------
    # COMMUNITY CENTRES
    # Keep POI points; remove duplicate polygon/site objects
    # --------------------------------------------------------

    "253804559",      # Blokhut Romein / Nautilus
    "132463172",      # De Blokhut / Scouting Paulus Delft
    "41994709",       # De Notelaer / Scouting Pijnacker
    "253804623",      # Scouting Willem de Zwijger building

    # --------------------------------------------------------
    # RESTAURANT
    # Keep named POI point; remove duplicate building polygon
    # --------------------------------------------------------

    "1299852467"      # brasserie
}


before_point_polygon_cleanup = len(
    osm_dedup
)


osm_dedup = osm_dedup[
    ~osm_dedup["id"]
    .astype(str)
    .isin(
        point_polygon_ids_to_remove
    )
].copy()


osm_dedup = osm_dedup.reset_index(
    drop=True
)


point_polygon_removed = (
    before_point_polygon_cleanup
    - len(osm_dedup)
)


print(
    "\nPoint/polygon duplicate objects removed:",
    point_polygon_removed
)


print(
    "OSM objects after point/polygon deduplication:",
    len(osm_dedup)
)


print(
    "\nFinal OSM counts currently:"
)

print(
    osm_dedup[
        "amenity_type"
    ]
    .value_counts()
)

# ============================================================
# 16. REMOVE DUPLICATE GENERIC GP-CENTRE RECORDS
# ============================================================
#
# These generic health-centre records overlap with specific
# GP practices at the same site. The individual GP practices
# are retained and the generic umbrella record is removed.
# ============================================================

generic_gp_centres_to_remove = {
    "2631766663",     # Gezondheidscentrum Pijnacker
    "1934419097",     # Gezondheidscentrum Tanthof
    "13688738074",    # Medisch Hart Bleiswijk
    "13695843280"     # Gezondheidscentrum Klapwijk
}


before_gp_site_cleanup = len(
    osm_dedup
)


osm_dedup = osm_dedup[
    ~osm_dedup["id"]
    .astype(str)
    .isin(
        generic_gp_centres_to_remove
    )
].copy()


osm_dedup = osm_dedup.reset_index(
    drop=True
)


print(
    "\nGeneric GP-centre duplicate records removed:",
    before_gp_site_cleanup - len(osm_dedup)
)


print(
    "GP locations after site cleanup:",
    (
        osm_dedup["amenity_type"] == "gp"
    ).sum()
)


print(
    "Total cleaned OSM amenity locations:",
    len(osm_dedup)
)


print(
    "\nFinal cleaned OSM counts:"
)

print(
    osm_dedup[
        "amenity_type"
    ]
    .value_counts()
)

# ============================================================
# 17. SAVE FINAL CLEANED OSM AMENITY DATASET
# ============================================================

PROCESSED_OSM_FILE = (
    PROCESSED_AMENITY_DIR
    / "osm_amenities_processed.gpkg"
)


# Remove temporary helper field before saving
if "osm_key" in osm_dedup.columns:
    osm_dedup = osm_dedup.drop(
        columns=["osm_key"]
    )


osm_dedup.to_file(
    PROCESSED_OSM_FILE,
    layer="osm_amenities",
    driver="GPKG"
)


print(
    "\nFinal cleaned OSM dataset saved to:"
)

print(
    PROCESSED_OSM_FILE
)