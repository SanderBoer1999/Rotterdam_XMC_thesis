# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 12:33:24 2026

@author: sande
"""

# -*- coding: utf-8 -*-
"""
Process LRK kindergarten locations for the thesis amenity dataset.
"""

from pathlib import Path
import time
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

PROCESSED_AMENITY_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOCATE LRK FILE
# ============================================================

possible_lrk_files = [
    RAW_AMENITY_DIR / "lrk_locations_raw.csv",
    RAW_AMENITY_DIR / "export_opendata_lrk.csv"
]


LRK_FILE = None


for candidate in possible_lrk_files:

    if candidate.exists():

        LRK_FILE = candidate
        break


if LRK_FILE is None:

    raise FileNotFoundError(
        "\nLRK file not found.\n"
        "Place the downloaded LRK CSV in:\n"
        f"{RAW_AMENITY_DIR}\n\n"
        "Accepted filenames:\n"
        "- lrk_locations_raw.csv\n"
        "- export_opendata_lrk.csv"
    )


print(
    "Using LRK file:"
)

print(
    LRK_FILE
)

# ============================================================
# 3. READ LRK DATA
# ============================================================

lrk = pd.read_csv(
    LRK_FILE,
    sep=";",
    encoding="cp1252",
    dtype=str,
    low_memory=False
)


# Clean column names just in case
lrk.columns = (
    lrk.columns
    .astype(str)
    .str.strip()
)


print(
    "\nLRK dataset loaded successfully."
)


# ============================================================
# 4. BASIC INSPECTION
# ============================================================

print(
    "\nTotal LRK records:",
    len(lrk)
)


print(
    "\nNumber of columns:",
    len(lrk.columns)
)


print(
    "\nLRK columns:"
)


for column in lrk.columns:

    print(
        column
    )


# ============================================================
# 5. INSPECT LIKELY CHILDCARE-TYPE FIELDS
# ============================================================

type_columns = [
    column
    for column in lrk.columns
    if (
        "type" in column.lower()
        or
        "opvang" in column.lower()
    )
]


print(
    "\nPossible childcare-type columns:"
)


for column in type_columns:

    print(
        column
    )


if "type_oko" in lrk.columns:

    print(
        "\nValues in type_oko:"
    )

    print(
        lrk[
            "type_oko"
        ]
        .value_counts(
            dropna=False
        )
    )


# ============================================================
# 6. INSPECT FIRST RECORDS
# ============================================================

preferred_columns = [
    "lrk_id",
    "type_oko",
    "actuele_naam_oko",
    "aantal_kindplaatsen",
    "status",
    "opvanglocatie_adres",
    "opvanglocatie_postcode",
    "opvanglocatie_woonplaats",
    "bag_id"
]


available_columns = [
    column
    for column in preferred_columns
    if column in lrk.columns
]


print(
    "\nPreferred columns found:"
)

print(
    available_columns
)


print(
    "\nFirst 10 LRK records:"
)


if len(available_columns) > 0:

    print(
        lrk[
            available_columns
        ]
        .head(10)
        .to_string(
            index=False
        )
    )

else:

    print(
        lrk
        .head(10)
        .to_string(
            index=False
        )
    )
    
# ============================================================
# 7. SELECT KINDERGARTEN / DAYCARE LOCATIONS (KDV)
# ============================================================

lrk_kdv = lrk[
    lrk["type_oko"] == "KDV"
].copy()


print(
    "\nKDV records:",
    len(lrk_kdv)
)


# ============================================================
# 8. CHECK REGISTRATION STATUS
# ============================================================

print(
    "\nKDV registration status:"
)

print(
    lrk_kdv["status"]
    .value_counts(
        dropna=False
    )
)


# ============================================================
# 9. CHECK LOCATION DATA COMPLETENESS
# ============================================================

location_fields = [
    "opvanglocatie_adres",
    "opvanglocatie_postcode",
    "opvanglocatie_woonplaats",
    "bag_id"
]


print(
    "\nMissing KDV location fields:"
)


for column in location_fields:

    missing = (
        lrk_kdv[column]
        .isna()
        .sum()
    )

    print(
        f"{column}: {missing}"
    )


# ============================================================
# 10. CHECK BAG-ID DUPLICATION
# ============================================================

kdv_with_bag = lrk_kdv[
    lrk_kdv["bag_id"].notna()
].copy()


duplicate_bag_counts = (
    kdv_with_bag["bag_id"]
    .value_counts()
)


duplicate_bag_counts = duplicate_bag_counts[
    duplicate_bag_counts > 1
]


print(
    "\nUnique BAG IDs used by more than one KDV record:",
    len(duplicate_bag_counts)
)


print(
    "\nKDV records involved in duplicated BAG IDs:",
    int(
        duplicate_bag_counts.sum()
    )
)


if len(duplicate_bag_counts) > 0:

    duplicate_bag_ids = set(
        duplicate_bag_counts.index
    )

    duplicate_kdv = lrk_kdv[
        lrk_kdv["bag_id"].isin(
            duplicate_bag_ids
        )
    ].copy()

    print(
        "\nExamples of KDV records sharing a BAG ID:"
    )

    print(
        duplicate_kdv[
            [
                "lrk_id",
                "actuele_naam_oko",
                "aantal_kindplaatsen",
                "opvanglocatie_adres",
                "opvanglocatie_postcode",
                "opvanglocatie_woonplaats",
                "bag_id"
            ]
        ]
        .sort_values(
            [
                "bag_id",
                "actuele_naam_oko"
            ]
        )
        .head(30)
        .to_string(
            index=False
        )
    )

# ============================================================
# 11. GEOCODE KDV LOCATIONS USING BAG IDS
# ============================================================

BAG_OGC_URL = (
    "https://api.pdok.nl/kadaster/bag/ogc/v2/"
    "collections/verblijfsobject/items"
)


# Work with unique BAG IDs first.
# Multiple LRK registrations may share the same BAG object,
# so coordinates are retrieved once and joined back afterwards.

kdv_with_bag = lrk_kdv[
    lrk_kdv["bag_id"].notna()
].copy()


unique_bag_ids = (
    kdv_with_bag["bag_id"]
    .astype(str)
    .str.strip()
    .drop_duplicates()
    .tolist()
)


print(
    "\nUnique KDV BAG IDs to geocode:",
    len(unique_bag_ids)
)


# ============================================================
# 12. RETRIEVE BAG COORDINATES IN BATCHES
# ============================================================

batch_size = 75

bag_results = []


for batch_start in range(
    0,
    len(unique_bag_ids),
    batch_size
):

    batch_ids = unique_bag_ids[
        batch_start:
        batch_start + batch_size
    ]


    quoted_ids = ",".join(
        f"'{bag_id}'"
        for bag_id in batch_ids
    )


    cql_filter = (
        f"identificatie IN ({quoted_ids})"
    )


    response = requests.get(
        BAG_OGC_URL,
        params={
            "f": "json",
            "filter": cql_filter,
            "filter-lang": "cql2-text",
            "limit": batch_size
        },
        timeout=60
    )


    response.raise_for_status()


    features = (
        response.json()
        .get(
            "features",
            []
        )
    )


    for feature in features:

        properties = feature.get(
            "properties",
            {}
        )

        geometry = feature.get(
            "geometry"
        )


        if (
            geometry is None
            or
            geometry.get("type") != "Point"
        ):
            continue


        coordinates = geometry.get(
            "coordinates"
        )


        if (
            coordinates is None
            or
            len(coordinates) < 2
        ):
            continue


        bag_results.append({
            "bag_id":
                str(
                    properties.get(
                        "identificatie"
                    )
                ),

            "longitude":
                coordinates[0],

            "latitude":
                coordinates[1],

            "bag_status":
                properties.get(
                    "status"
                )
        })


    completed = min(
        batch_start + batch_size,
        len(unique_bag_ids)
    )


    print(
        f"Geocoded BAG IDs: "
        f"{completed} / {len(unique_bag_ids)}"
    )


    # Small delay to avoid hammering the API
    time.sleep(0.15)


bag_coordinates = pd.DataFrame(
    bag_results
)


bag_coordinates = (
    bag_coordinates
    .drop_duplicates(
        subset="bag_id"
    )
    .copy()
)


print(
    "\nUnique BAG coordinates returned:",
    len(bag_coordinates)
)


# ============================================================
# 13. JOIN BAG COORDINATES BACK TO LRK RECORDS
# ============================================================

kdv_with_bag["bag_id"] = (
    kdv_with_bag["bag_id"]
    .astype(str)
    .str.strip()
)


kdv_geocoded_bag = (
    kdv_with_bag
    .merge(
        bag_coordinates,
        on="bag_id",
        how="left"
    )
)


missing_bag_coordinates = (
    kdv_geocoded_bag["longitude"]
    .isna()
    |
    kdv_geocoded_bag["latitude"]
    .isna()
)


print(
    "\nKDV records with BAG ID:",
    len(kdv_geocoded_bag)
)


print(
    "KDV records whose BAG ID returned no coordinates:",
    int(
        missing_bag_coordinates.sum()
    )
)


# ============================================================
# 14. GEOCODE KDV RECORDS WITHOUT BAG ID BY ADDRESS
# ============================================================

PDOK_FREE_URL = (
    "https://api.pdok.nl/bzk/locatieserver/search/v3_1/free"
)


kdv_without_bag = lrk_kdv[
    lrk_kdv["bag_id"].isna()
].copy()


print(
    "\nKDV records without BAG ID:",
    len(kdv_without_bag)
)


address_results = []


for _, row in kdv_without_bag.iterrows():

    search_address = (
        f"{row['opvanglocatie_adres']} "
        f"{row['opvanglocatie_postcode']} "
        f"{row['opvanglocatie_woonplaats']}"
    )


    response = requests.get(
        PDOK_FREE_URL,
        params={
            "q": search_address,
            "fq": "type:adres",
            "rows": 10
        },
        timeout=30
    )


    response.raise_for_status()


    docs = (
        response.json()
        .get(
            "response",
            {}
        )
        .get(
            "docs",
            []
        )
    )


    matched_doc = None


    target_postcode = (
        str(
            row[
                "opvanglocatie_postcode"
            ]
        )
        .replace(
            " ",
            ""
        )
        .upper()
    )


    # Prefer an address result with the exact LRK postcode
    for doc in docs:

        result_postcode = (
            str(
                doc.get(
                    "postcode",
                    ""
                )
            )
            .replace(
                " ",
                ""
            )
            .upper()
        )


        if result_postcode == target_postcode:

            matched_doc = doc
            break


    # If no exact-postcode result exists, leave unresolved.
    # We do not want to silently assign a nearby address.
    if matched_doc is None:

        address_results.append({
            "lrk_id":
                row["lrk_id"],

            "longitude":
                None,

            "latitude":
                None,

            "geocode_method":
                "address_unresolved"
        })

        continue


    centroide_ll = matched_doc.get(
        "centroide_ll"
    )


    if (
        centroide_ll is None
        or
        not centroide_ll.startswith("POINT(")
    ):

        address_results.append({
            "lrk_id":
                row["lrk_id"],

            "longitude":
                None,

            "latitude":
                None,

            "geocode_method":
                "address_unresolved"
        })

        continue


    coordinate_text = (
        centroide_ll
        .replace(
            "POINT(",
            ""
        )
        .replace(
            ")",
            ""
        )
    )


    longitude, latitude = (
        coordinate_text
        .split()
    )


    address_results.append({
        "lrk_id":
            row["lrk_id"],

        "longitude":
            float(longitude),

        "latitude":
            float(latitude),

        "geocode_method":
            "address"
    })


    time.sleep(0.15)


address_coordinates = pd.DataFrame(
    address_results
)


kdv_geocoded_address = (
    kdv_without_bag
    .merge(
        address_coordinates,
        on="lrk_id",
        how="left"
    )
)


print(
    "\nAddress-geocoded KDV records:",
    int(
        kdv_geocoded_address[
            "longitude"
        ]
        .notna()
        .sum()
    )
)


print(
    "Unresolved address-geocoded KDV records:",
    int(
        kdv_geocoded_address[
            "longitude"
        ]
        .isna()
        .sum()
    )
)


# ============================================================
# 15. COMBINE ALL GEOCODED KDV RECORDS
# ============================================================

kdv_geocoded_bag[
    "geocode_method"
] = "bag_id"


kdv_geocoded = pd.concat(
    [
        kdv_geocoded_bag,
        kdv_geocoded_address
    ],
    ignore_index=True
)


resolved_mask = (
    kdv_geocoded["longitude"].notna()
    &
    kdv_geocoded["latitude"].notna()
)


kdv_resolved = (
    kdv_geocoded[
        resolved_mask
    ]
    .copy()
)


kdv_unresolved = (
    kdv_geocoded[
        ~resolved_mask
    ]
    .copy()
)


print(
    "\nTotal KDV records:",
    len(lrk_kdv)
)


print(
    "Successfully geocoded KDV records:",
    len(kdv_resolved)
)


print(
    "Unresolved KDV records:",
    len(kdv_unresolved)
)


# ============================================================
# 16. CREATE SPATIAL KDV DATASET
# ============================================================

kdv_gdf = gpd.GeoDataFrame(
    kdv_resolved,
    geometry=[
        Point(
            longitude,
            latitude
        )
        for longitude, latitude in zip(
            kdv_resolved[
                "longitude"
            ],
            kdv_resolved[
                "latitude"
            ]
        )
    ],
    crs="EPSG:4326"
)


kdv_gdf = kdv_gdf.to_crs(
    "EPSG:28992"
)


kdv_gdf[
    "amenity_type"
] = "kindergarten"


kdv_gdf[
    "source"
] = "LRK"


print(
    "\nSpatial KDV records created:",
    len(kdv_gdf)
)


print(
    "CRS:",
    kdv_gdf.crs
)

# ============================================================
# 17. INSPECT UNRESOLVED KDV LOCATIONS
# ============================================================

print(
    "\nUnresolved KDV locations:"
)


if len(kdv_unresolved) == 0:

    print(
        "None."
    )

else:

    print(
        kdv_unresolved[
            [
                "lrk_id",
                "actuele_naam_oko",
                "opvanglocatie_adres",
                "opvanglocatie_postcode",
                "opvanglocatie_woonplaats",
                "bag_id",
                "lrk_url"
            ]
        ]
        .to_string(
            index=False
        )
    )

# ============================================================
# 18. LOAD AMENITY REFERENCE AREA
# ============================================================

reference_files = list(
    DATA_DIR.rglob(
        "amenity_reference_area_10km.gpkg"
    )
)


if len(reference_files) == 0:

    raise FileNotFoundError(
        "\nCould not find amenity_reference_area_10km.gpkg "
        f"anywhere inside:\n{DATA_DIR}"
    )


if len(reference_files) > 1:

    print(
        "\nMultiple reference-area files found:"
    )

    for file in reference_files:

        print(
            file
        )

    raise ValueError(
        "Multiple amenity reference-area files found."
    )


REFERENCE_AREA_FILE = reference_files[0]


print(
    "\nUsing amenity reference area:"
)

print(
    REFERENCE_AREA_FILE
)


reference_area = gpd.read_file(
    REFERENCE_AREA_FILE,
    layer="amenity_reference_area_10km"
)


reference_area = reference_area.to_crs(
    "EPSG:28992"
)


print(
    "Reference-area CRS:",
    reference_area.crs
)


# ============================================================
# 19. FILTER KDV LOCATIONS TO REFERENCE AREA
# ============================================================

reference_geometry = (
    reference_area
    .geometry
    .union_all()
)


kdv_reference = kdv_gdf[
    kdv_gdf.geometry.intersects(
        reference_geometry
    )
].copy()


print(
    "\nKDV locations before reference-area filter:",
    len(kdv_gdf)
)


print(
    "KDV locations inside reference area:",
    len(kdv_reference)
)


print(
    "KDV locations outside reference area:",
    len(kdv_gdf) - len(kdv_reference)
)


# ============================================================
# 20. STANDARDIZE FINAL LRK FIELDS
# ============================================================

kdv_reference[
    "source_id"
] = (
    kdv_reference[
        "lrk_id"
    ]
    .astype(str)
)


kdv_reference[
    "name"
] = kdv_reference[
    "actuele_naam_oko"
]


kdv_reference[
    "amenity_type"
] = "kindergarten"


kdv_reference[
    "category"
] = "education"


kdv_reference[
    "source"
] = "LRK"


# Keep useful LRK provenance fields.
# Capacity is preserved but is not used as amenity supply
# in the accessibility model.

final_columns = [
    "amenity_type",
    "category",
    "source",
    "source_id",
    "name",
    "aantal_kindplaatsen",
    "bag_id",
    "geocode_method",
    "opvanglocatie_adres",
    "opvanglocatie_postcode",
    "opvanglocatie_woonplaats",
    "geometry"
]


kdv_final = kdv_reference[
    final_columns
].copy()


# ============================================================
# 21. SAVE FINAL LRK KINDERGARTEN DATASET
# ============================================================

OUTPUT_FILE = (
    PROCESSED_AMENITY_DIR
    / "lrk_kindergarten_processed.gpkg"
)


OUTPUT_LAYER = (
    "lrk_kindergarten"
)


if OUTPUT_FILE.exists():

    OUTPUT_FILE.unlink()


kdv_final.to_file(
    OUTPUT_FILE,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)


print(
    "\nFINAL LRK KINDERGARTEN DATASET"
)


print(
    "Final kindergarten locations:",
    len(kdv_final)
)


print(
    "Geometry types:"
)

print(
    kdv_final.geometry
    .geom_type
    .value_counts()
)


print(
    "CRS:",
    kdv_final.crs
)


print(
    "\nSaved to:"
)

print(
    OUTPUT_FILE
)


print(
    "Layer:",
    OUTPUT_LAYER
)