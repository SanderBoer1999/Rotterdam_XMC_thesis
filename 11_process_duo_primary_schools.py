# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 13:16:23 2026

@author: sande
"""

# -*- coding: utf-8 -*-
"""
Process DUO primary-school locations for the thesis amenity dataset.
"""

from pathlib import Path
import time
import requests
import pandas as pd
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
    / "duo_primary_schools_raw.csv"
)


# ============================================================
# 2. DUO DATA API
# ============================================================

DUO_API_URL = (
    "https://onderwijsdata.duo.nl/api/3/action/"
    "datastore_search"
)

RESOURCE_ID = (
    "dcc9c9a5-6d01-410b-967f-810557588ba4"
)


# ============================================================
# 3. DOWNLOAD ALL PRIMARY-SCHOOL LOCATIONS
# ============================================================

print(
    "Downloading DUO primary-school locations..."
)


records = []

offset = 0

batch_size = 1000

total = None


while total is None or offset < total:

    response = requests.get(
        DUO_API_URL,
        params={
            "resource_id": RESOURCE_ID,
            "limit": batch_size,
            "offset": offset
        },
        timeout=60
    )


    response.raise_for_status()


    data = response.json()


    if not data.get("success", False):

        raise RuntimeError(
            "DUO API returned success=False."
        )


    result = data["result"]


    if total is None:

        total = result["total"]

        print(
            "DUO records reported by API:",
            total
        )


    batch_records = result["records"]


    records.extend(
        batch_records
    )


    offset += len(
        batch_records
    )


    print(
        f"Downloaded: {len(records)} / {total}"
    )


    if len(batch_records) == 0:

        break


duo = pd.DataFrame(
    records
)


print(
    "\nTotal downloaded records:",
    len(duo)
)


# ============================================================
# 4. SAVE UNTOUCHED RAW SNAPSHOT
# ============================================================

duo.to_csv(
    RAW_DUO_FILE,
    index=False,
    encoding="utf-8-sig"
)


print(
    "\nRaw DUO dataset saved to:"
)

print(
    RAW_DUO_FILE
)


# ============================================================
# 5. INSPECT DATASET
# ============================================================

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


print(
    "\nFirst 10 DUO primary-school records:"
)


inspection_columns = [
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


available_inspection_columns = [
    column
    for column in inspection_columns
    if column in duo.columns
]


print(
    duo[
        available_inspection_columns
    ]
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# 6. BASIC QUALITY CHECKS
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
            duo[column]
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
# 7. PRE-FILTER TO ZUID-HOLLAND
# ============================================================

duo_zh = duo[
    duo["PROVINCIE"] == "Zuid-Holland"
].copy()


print(
    "\nPrimary-school locations in Zuid-Holland:",
    len(duo_zh)
)


# ============================================================
# 8. GEOCODE DUO SCHOOL ADDRESSES WITH PDOK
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


    # Prefer a result with the exact postcode.
    # Because the full street + house number is included in the
    # search query, the highest-ranked exact-postcode result is used.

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
# 9. JOIN COORDINATES TO DUO DATA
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
    "\nZuid-Holland schools:",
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
# 10. CREATE SPATIAL SCHOOL DATASET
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
    "\nSpatial primary-school records:",
    len(duo_gdf)
)


print(
    "CRS:",
    duo_gdf.crs
)


# ============================================================
# 11. INSPECT UNRESOLVED SCHOOLS
# ============================================================

print(
    "\nUnresolved primary-school locations:"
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
# 12. LOAD AMENITY REFERENCE AREA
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
# 13. FILTER PRIMARY SCHOOLS TO REFERENCE AREA
# ============================================================

duo_reference = duo_gdf[
    duo_gdf.geometry.intersects(
        reference_geometry
    )
].copy()


print(
    "\nPrimary schools before reference-area filter:",
    len(duo_gdf)
)


print(
    "Primary schools inside reference area:",
    len(duo_reference)
)


print(
    "Primary schools outside reference area:",
    len(duo_gdf) - len(duo_reference)
)


# ============================================================
# 14. INSPECT SHARED BAG LOCATIONS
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
    "\nBAG locations containing more than one DUO school:",
    len(duplicate_bag_counts)
)


print(
    "School records involved:",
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
        "\nPrimary schools sharing a BAG location:"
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
# 15. STANDARDIZE FINAL PRIMARY-SCHOOL FIELDS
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
] = "primary_school"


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
    "STRAATNAAM",
    "HUISNUMMER-TOEVOEGING",
    "POSTCODE",
    "PLAATSNAAM",
    "GEMEENTENAAM",
    "bag_id",
    "pdok_address",
    "geometry"
]


duo_final = duo_reference[
    final_columns
].copy()


# ============================================================
# 16. SAVE FINAL DUO PRIMARY-SCHOOL DATASET
# ============================================================

OUTPUT_FILE = (
    PROCESSED_AMENITY_DIR
    / "duo_primary_schools_processed.gpkg"
)


OUTPUT_LAYER = (
    "duo_primary_schools"
)


if OUTPUT_FILE.exists():

    OUTPUT_FILE.unlink()


duo_final.to_file(
    OUTPUT_FILE,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)


print(
    "\nFINAL DUO PRIMARY-SCHOOL DATASET"
)


print(
    "Final primary-school locations:",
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