# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 13:40:24 2026

@author: sande
"""

from pathlib import Path

import pandas as pd
import requests

import time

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


RAW_DUO_FILE = (
    RAW_AMENITY_DIR
    / "duo_secondary_schools_raw.csv"
)


# ============================================================
# 2. DUO SOURCE
# ============================================================

DUO_URL = (
    "https://duo.nl/open_onderwijsdata/images/"
    "02.-alle-vestigingen-vo.csv"
)


# ============================================================
# 3. DOWNLOAD CURRENT DUO DATASET
# ============================================================

print(
    "Downloading DUO secondary-school locations..."
)


response = requests.get(
    DUO_URL,
    timeout=60
)


response.raise_for_status()


RAW_DUO_FILE.write_bytes(
    response.content
)


print(
    "\nRaw DUO secondary-school dataset saved to:"
)

print(
    RAW_DUO_FILE
)


print(
    "\nDownloaded file size:",
    RAW_DUO_FILE.stat().st_size,
    "bytes"
)


# ============================================================
# 4. READ DUO CSV
# ============================================================

duo = None

used_encoding = None

used_separator = None


for encoding in [
    "utf-8-sig",
    "utf-8",
    "cp1252",
    "latin1"
]:

    for separator in [
        ";",
        ","
    ]:

        try:

            test_df = pd.read_csv(
                RAW_DUO_FILE,
                sep=separator,
                encoding=encoding,
                dtype=str,
                low_memory=False
            )


            if len(test_df.columns) > 1:

                duo = test_df

                used_encoding = encoding

                used_separator = separator

                break

        except (
            UnicodeDecodeError,
            pd.errors.ParserError
        ):

            continue


    if duo is not None:

        break


if duo is None:

    raise ValueError(
        "Could not determine the DUO CSV format."
    )


duo.columns = (
    duo.columns
    .astype(str)
    .str.strip()
)


print(
    "\nDUO dataset loaded successfully."
)


print(
    "Detected encoding:",
    used_encoding
)


print(
    "Detected separator:",
    repr(used_separator)
)


# ============================================================
# 5. BASIC INSPECTION
# ============================================================

print(
    "\nTotal secondary-school records:",
    len(duo)
)


print(
    "\nNumber of columns:",
    len(duo.columns)
)


print(
    "\nDUO columns:"
)


for column in duo.columns:

    print(
        column
    )


# ============================================================
# 6. INSPECT FIRST RECORDS
# ============================================================

preferred_columns = [
    "INSTELLINGSCODE",
    "VESTIGINGSCODE",
    "VESTIGINGSNAAM",
    "STRAATNAAM",
    "HUISNUMMER-TOEVOEGING",
    "POSTCODE",
    "PLAATSNAAM",
    "GEMEENTENAAM",
    "PROVINCIE"
]


available_columns = [
    column
    for column in preferred_columns
    if column in duo.columns
]


print(
    "\nPreferred columns found:"
)

print(
    available_columns
)


print(
    "\nFirst 10 secondary-school records:"
)


if len(available_columns) > 0:

    print(
        duo[
            available_columns
        ]
        .head(10)
        .to_string(
            index=False
        )
    )

else:

    print(
        duo
        .head(10)
        .to_string(
            index=False
        )
    )


# ============================================================
# 7. BASIC QUALITY CHECKS
# ============================================================

print(
    "\nMissing location fields:"
)


for column in [
    "STRAATNAAM",
    "HUISNUMMER-TOEVOEGING",
    "POSTCODE",
    "PLAATSNAAM"
]:

    if column in duo.columns:

        print(
            f"{column}:",
            duo[
                column
            ]
            .isna()
            .sum()
        )


if "VESTIGINGSCODE" in duo.columns:

    print(
        "\nDuplicate VESTIGINGSCODE values:",
        duo[
            "VESTIGINGSCODE"
        ]
        .duplicated()
        .sum()
    )


if "PROVINCIE" in duo.columns:

    print(
        "\nRecords by province:"
    )

    print(
        duo[
            "PROVINCIE"
        ]
        .value_counts(
            dropna=False
        )
    )

# ============================================================
# 8. PRE-FILTER TO ZUID-HOLLAND
# ============================================================

duo_zh = duo[
    duo["PROVINCIE"] == "Zuid-Holland"
].copy()


print(
    "\nSecondary-school locations in Zuid-Holland:",
    len(duo_zh)
)


# ============================================================
# 9. GEOCODE SECONDARY SCHOOLS WITH PDOK
# ============================================================

PDOK_FREE_URL = (
    "https://api.pdok.nl/bzk/locatieserver/search/v3_1/free"
)


geocode_results = []


for counter, (_, row) in enumerate(
    duo_zh.iterrows(),
    start=1
):

    search_address = (
        f"{row['STRAATNAAM']} "
        f"{row['HUISNUMMER-TOEVOEGING']} "
        f"{row['POSTCODE']} "
        f"{row['PLAATSNAAM']}"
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


    target_postcode = (
        str(
            row["POSTCODE"]
        )
        .replace(
            " ",
            ""
        )
        .upper()
    )


    matched_doc = None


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


    if matched_doc is None:

        geocode_results.append({
            "VESTIGINGSCODE":
                row["VESTIGINGSCODE"],

            "longitude":
                None,

            "latitude":
                None,

            "bag_id":
                None,

            "pdok_address":
                None,

            "geocode_status":
                "unresolved"
        })

    else:

        centroide_ll = matched_doc.get(
            "centroide_ll"
        )


        if (
            centroide_ll is None
            or
            not centroide_ll.startswith(
                "POINT("
            )
        ):

            geocode_results.append({
                "VESTIGINGSCODE":
                    row["VESTIGINGSCODE"],

                "longitude":
                    None,

                "latitude":
                    None,

                "bag_id":
                    matched_doc.get(
                        "adresseerbaarobject_id"
                    ),

                "pdok_address":
                    matched_doc.get(
                        "weergavenaam"
                    ),

                "geocode_status":
                    "unresolved"
            })

        else:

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
                coordinate_text.split()
            )


            geocode_results.append({
                "VESTIGINGSCODE":
                    row["VESTIGINGSCODE"],

                "longitude":
                    float(
                        longitude
                    ),

                "latitude":
                    float(
                        latitude
                    ),

                "bag_id":
                    matched_doc.get(
                        "adresseerbaarobject_id"
                    ),

                "pdok_address":
                    matched_doc.get(
                        "weergavenaam"
                    ),

                "geocode_status":
                    "resolved"
            })


    if (
        counter % 50 == 0
        or
        counter == len(duo_zh)
    ):

        print(
            f"Geocoded schools: "
            f"{counter} / {len(duo_zh)}"
        )


    time.sleep(
        0.10
    )


geocode_df = pd.DataFrame(
    geocode_results
)


# ============================================================
# 10. JOIN COORDINATES TO DUO DATA
# ============================================================

duo_geocoded = duo_zh.merge(
    geocode_df,
    on="VESTIGINGSCODE",
    how="left"
)


resolved_mask = (
    duo_geocoded["longitude"].notna()
    &
    duo_geocoded["latitude"].notna()
)


duo_resolved = (
    duo_geocoded[
        resolved_mask
    ]
    .copy()
)


duo_unresolved = (
    duo_geocoded[
        ~resolved_mask
    ]
    .copy()
)


print(
    "\nZuid-Holland secondary schools:",
    len(duo_zh)
)


print(
    "Successfully geocoded:",
    len(duo_resolved)
)


print(
    "Unresolved:",
    len(duo_unresolved)
)


# ============================================================
# 11. CREATE SPATIAL SECONDARY-SCHOOL DATASET
# ============================================================

duo_gdf = gpd.GeoDataFrame(
    duo_resolved,
    geometry=[
        Point(
            longitude,
            latitude
        )
        for longitude, latitude in zip(
            duo_resolved[
                "longitude"
            ],
            duo_resolved[
                "latitude"
            ]
        )
    ],
    crs="EPSG:4326"
)


duo_gdf = duo_gdf.to_crs(
    "EPSG:28992"
)


print(
    "\nSpatial secondary-school records:",
    len(duo_gdf)
)


print(
    "CRS:",
    duo_gdf.crs
)


# ============================================================
# 12. INSPECT UNRESOLVED SECONDARY SCHOOLS
# ============================================================

print(
    "\nUnresolved secondary-school locations:"
)


if len(duo_unresolved) == 0:

    print(
        "None."
    )

else:

    print(
        duo_unresolved[
            [
                "VESTIGINGSCODE",
                "VESTIGINGSNAAM",
                "STRAATNAAM",
                "HUISNUMMER-TOEVOEGING",
                "POSTCODE",
                "PLAATSNAAM"
            ]
        ]
        .to_string(
            index=False
        )
    )

# ============================================================
# 13. LOAD AMENITY REFERENCE AREA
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


reference_geometry = (
    reference_area
    .geometry
    .union_all()
)


# ============================================================
# 14. FILTER SECONDARY SCHOOLS TO REFERENCE AREA
# ============================================================

duo_reference = duo_gdf[
    duo_gdf.geometry.intersects(
        reference_geometry
    )
].copy()


print(
    "\nSecondary schools before reference-area filter:",
    len(duo_gdf)
)


print(
    "Secondary schools inside reference area:",
    len(duo_reference)
)


print(
    "Secondary schools outside reference area:",
    len(duo_gdf) - len(duo_reference)
)


# ============================================================
# 15. INSPECT SHARED BAG LOCATIONS
# ============================================================

bag_counts = (
    duo_reference[
        "bag_id"
    ]
    .value_counts(
        dropna=False
    )
)


duplicate_bag_counts = bag_counts[
    bag_counts > 1
]


print(
    "\nBAG locations containing more than one DUO secondary school:",
    len(duplicate_bag_counts)
)


print(
    "Secondary-school records involved:",
    int(
        duplicate_bag_counts.sum()
    )
)


if len(duplicate_bag_counts) > 0:

    duplicate_bag_ids = (
        duplicate_bag_counts
        .index
        .tolist()
    )


    duplicate_schools = duo_reference[
        duo_reference[
            "bag_id"
        ]
        .isin(
            duplicate_bag_ids
        )
    ].copy()


    print(
        "\nSecondary schools sharing a BAG location:"
    )


    print(
        duplicate_schools[
            [
                "INSTELLINGSCODE",
                "VESTIGINGSCODE",
                "VESTIGINGSNAAM",
                "STRAATNAAM",
                "HUISNUMMER-TOEVOEGING",
                "POSTCODE",
                "PLAATSNAAM",
                "bag_id"
            ]
        ]
        .sort_values(
            [
                "bag_id",
                "VESTIGINGSNAAM"
            ]
        )
        .to_string(
            index=False
        )
    )

else:

    print(
        "\nNo shared BAG locations found."
    )

# ============================================================
# 15A. MERGE MULTIPLE VESTIGINGSCODES OF THE SAME INSTITUTION
#      AT THE SAME PHYSICAL BAG LOCATION
# ============================================================

same_institution_location_counts = (
    duo_reference
    .groupby(
        [
            "INSTELLINGSCODE",
            "bag_id"
        ],
        dropna=False
    )
    .size()
)


same_institution_location_counts = (
    same_institution_location_counts[
        same_institution_location_counts > 1
    ]
)


print(
    "\nSame-institution duplicate physical locations:",
    len(same_institution_location_counts)
)


print(
    "Records involved:",
    int(
        same_institution_location_counts.sum()
    )
)


# Preserve provenance before collapsing the records
merge_info = (
    duo_reference
    .groupby(
        [
            "INSTELLINGSCODE",
            "bag_id"
        ],
        dropna=False
    )
    .agg(
        merged_count=(
            "VESTIGINGSCODE",
            "size"
        ),
        merged_vestigingscodes=(
            "VESTIGINGSCODE",
            lambda x: "|".join(
                sorted(
                    x.astype(str)
                )
            )
        )
    )
    .reset_index()
)


# Prefer the main-location code ending in "00" where one exists
duo_reference[
    "_prefer_main_location"
] = (
    duo_reference[
        "VESTIGINGSCODE"
    ]
    .astype(str)
    .str.endswith("00")
)


duo_reference = (
    duo_reference
    .sort_values(
        [
            "INSTELLINGSCODE",
            "bag_id",
            "_prefer_main_location",
            "VESTIGINGSCODE"
        ],
        ascending=[
            True,
            True,
            False,
            True
        ]
    )
    .drop_duplicates(
        subset=[
            "INSTELLINGSCODE",
            "bag_id"
        ],
        keep="first"
    )
    .drop(
        columns=[
            "_prefer_main_location"
        ]
    )
    .copy()
)


duo_reference = duo_reference.merge(
    merge_info,
    on=[
        "INSTELLINGSCODE",
        "bag_id"
    ],
    how="left"
)


print(
    "\nSecondary-school locations after "
    "same-institution/location deduplication:",
    len(duo_reference)
)

# ============================================================
# 16. STANDARDIZE FINAL SECONDARY-SCHOOL FIELDS
# ============================================================

duo_reference[
    "source_id"
] = (
    duo_reference[
        "VESTIGINGSCODE"
    ]
    .astype(str)
)


duo_reference[
    "name"
] = duo_reference[
    "VESTIGINGSNAAM"
]


duo_reference[
    "amenity_type"
] = "secondary_school"


duo_reference[
    "category"
] = "education"


duo_reference[
    "source"
] = "DUO"


final_columns = [
    "amenity_type",
    "category",
    "source",
    "source_id",
    "name",
    "INSTELLINGSCODE",
    "VESTIGINGSCODE",
    "DENOMINATIE",
    "ONDERWIJSSTRUCTUUR",
    "STRAATNAAM",
    "HUISNUMMER-TOEVOEGING",
    "POSTCODE",
    "PLAATSNAAM",
    "GEMEENTENAAM",
    "bag_id",
    "pdok_address",
    "merged_count",
    "merged_vestigingscodes",
    "geometry"
]


duo_final = duo_reference[
    final_columns
].copy()


# ============================================================
# 17. SAVE FINAL DUO SECONDARY-SCHOOL DATASET
# ============================================================

OUTPUT_FILE = (
    PROCESSED_AMENITY_DIR
    / "duo_secondary_schools_processed.gpkg"
)


OUTPUT_LAYER = (
    "duo_secondary_schools"
)


if OUTPUT_FILE.exists():

    OUTPUT_FILE.unlink()


duo_final.to_file(
    OUTPUT_FILE,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)


print(
    "\nFINAL DUO SECONDARY-SCHOOL DATASET"
)


print(
    "Final secondary-school locations:",
    len(duo_final)
)


print(
    "Unique VESTIGINGSCODE values:",
    duo_final[
        "VESTIGINGSCODE"
    ]
    .nunique()
)


print(
    "Geometry types:"
)

print(
    duo_final.geometry
    .geom_type
    .value_counts()
)


print(
    "CRS:",
    duo_final.crs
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