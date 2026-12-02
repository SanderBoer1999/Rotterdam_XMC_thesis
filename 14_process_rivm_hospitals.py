# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 15:08:11 2026

@author: sande
"""

"""
Process RIVM / VZinfo hospital locations for the thesis
amenity dataset.
"""

from pathlib import Path

import pandas as pd

import time

import geopandas as gpd
import requests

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


HOSPITAL_FILE = (
    RAW_AMENITY_DIR
    / "Ziekenhuis_locaties_rivm_2026.xlsx"
)


if not HOSPITAL_FILE.exists():

    raise FileNotFoundError(
        "\nHospital Excel file not found:\n"
        f"{HOSPITAL_FILE}"
    )


# ============================================================
# 2. INSPECT EXCEL WORKBOOK
# ============================================================

excel_file = pd.ExcelFile(
    HOSPITAL_FILE
)


print(
    "Hospital Excel file:"
)

print(
    HOSPITAL_FILE
)


print(
    "\nSheet names:"
)

for sheet_name in excel_file.sheet_names:

    print(
        sheet_name
    )


# ============================================================
# 3. INSPECT EACH SHEET
# ============================================================

for sheet_name in excel_file.sheet_names:

    print(
        "\n"
        + "=" * 70
    )

    print(
        "SHEET:",
        sheet_name
    )

    print(
        "=" * 70
    )


    sheet = pd.read_excel(
        HOSPITAL_FILE,
        sheet_name=sheet_name,
        header=None
    )


    print(
        "\nDimensions:",
        sheet.shape
    )


    print(
        "\nFirst 20 rows:"
    )


    print(
        sheet
        .head(20)
        .to_string(
            index=False,
            header=False
        )
    )
    
# ============================================================
# 4. LOAD HOSPITAL LOCATION DATA
# ============================================================

hospitals = pd.read_excel(
    HOSPITAL_FILE,
    sheet_name="Ziekenhuislocaties 2026",
    dtype=str
)


hospitals.columns = (
    hospitals.columns
    .astype(str)
    .str.strip()
)


print(
    "\nHospital records in workbook:",
    len(hospitals)
)


print(
    "\nHospital records by Type:"
)

print(
    hospitals[
        "Type"
    ]
    .value_counts(
        dropna=False
    )
)


# ============================================================
# 5. SELECT GENERAL AND ACADEMIC HOSPITALS
# ============================================================

KEEP_HOSPITAL_TYPES = [
    "Algemeen ziekenhuis",
    "Academisch ziekenhuis"
]


hospitals_selected = hospitals[
    hospitals[
        "Type"
    ]
    .isin(
        KEEP_HOSPITAL_TYPES
    )
].copy()


print(
    "\nSelected general/academic hospital locations:",
    len(hospitals_selected)
)


print(
    "\nSelected locations by Type:"
)

print(
    hospitals_selected[
        "Type"
    ]
    .value_counts()
)


print(
    "\nDuplicate Locnr values:",
    hospitals_selected[
        "Locnr"
    ]
    .duplicated()
    .sum()
)


# ============================================================
# 6. GEOCODE HOSPITALS WITH PDOK
# ============================================================

PDOK_FREE_URL = (
    "https://api.pdok.nl/bzk/locatieserver/search/v3_1/free"
)


geocode_results = []


for counter, (_, row) in enumerate(
    hospitals_selected.iterrows(),
    start=1
):

    search_address = (
        f"{row['Straat']} "
        f"{row['Nummer']} "
        f"{row['Postcode']} "
        f"{row['Plaats']}"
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
            row["PC6"]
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
            "Locnr":
                row["Locnr"],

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
                "Locnr":
                    row["Locnr"],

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
                "Locnr":
                    row["Locnr"],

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
        counter % 25 == 0
        or
        counter
        ==
        len(hospitals_selected)
    ):

        print(
            f"Geocoded hospitals: "
            f"{counter} / {len(hospitals_selected)}"
        )


    time.sleep(
        0.10
    )


geocode_df = pd.DataFrame(
    geocode_results
)


# ============================================================
# 7. JOIN GEOCODING RESULTS
# ============================================================

hospitals_geocoded = hospitals_selected.merge(
    geocode_df,
    on="Locnr",
    how="left"
)


resolved_mask = (
    hospitals_geocoded[
        "longitude"
    ]
    .notna()
    &
    hospitals_geocoded[
        "latitude"
    ]
    .notna()
)


hospitals_resolved = hospitals_geocoded[
    resolved_mask
].copy()


hospitals_unresolved = hospitals_geocoded[
    ~resolved_mask
].copy()


print(
    "\nSelected hospital locations:",
    len(hospitals_selected)
)


print(
    "Successfully geocoded:",
    len(hospitals_resolved)
)


print(
    "Unresolved:",
    len(hospitals_unresolved)
)


# ============================================================
# 8. CREATE SPATIAL HOSPITAL DATASET
# ============================================================

hospital_gdf = gpd.GeoDataFrame(
    hospitals_resolved,
    geometry=[
        Point(
            longitude,
            latitude
        )
        for longitude, latitude in zip(
            hospitals_resolved[
                "longitude"
            ],
            hospitals_resolved[
                "latitude"
            ]
        )
    ],
    crs="EPSG:4326"
)


hospital_gdf = hospital_gdf.to_crs(
    "EPSG:28992"
)


print(
    "\nSpatial hospital records:",
    len(hospital_gdf)
)


print(
    "CRS:",
    hospital_gdf.crs
)


# ============================================================
# 9. LOAD AMENITY REFERENCE AREA
# ============================================================

REFERENCE_AREA_FILE = (
    DATA_DIR
    / "amenity_reference_area_10km.gpkg"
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
# 10. FILTER HOSPITALS TO REFERENCE AREA
# ============================================================

hospital_reference = hospital_gdf[
    hospital_gdf.geometry.intersects(
        reference_geometry
    )
].copy()


print(
    "\nHospitals before reference-area filter:",
    len(hospital_gdf)
)


print(
    "Hospitals inside reference area:",
    len(hospital_reference)
)


print(
    "Hospitals outside reference area:",
    len(hospital_gdf)
    -
    len(hospital_reference)
)


# ============================================================
# 11. INSPECT HOSPITALS INSIDE REFERENCE AREA
# ============================================================

print(
    "\nHospitals inside reference area:"
)


print(
    hospital_reference[
        [
            "Locnr",
            "Naam",
            "Organisatie",
            "Type",
            "Straat",
            "Nummer",
            "Postcode",
            "Plaats",
            "bag_id"
        ]
    ]
    .sort_values(
        "Naam"
    )
    .to_string(
        index=False
    )
)


# ============================================================
# 12. CHECK SHARED BAG LOCATIONS
# ============================================================

bag_counts = (
    hospital_reference[
        "bag_id"
    ]
    .value_counts(
        dropna=False
    )
)


shared_bags = bag_counts[
    bag_counts > 1
]


print(
    "\nBAG locations containing more than one hospital:",
    len(shared_bags)
)


print(
    "Hospital records involved:",
    int(
        shared_bags.sum()
    )
)


if len(shared_bags) > 0:

    shared_hospitals = hospital_reference[
        hospital_reference[
            "bag_id"
        ]
        .isin(
            shared_bags.index
        )
    ].copy()


    print(
        "\nHospitals sharing a BAG location:"
    )


    print(
        shared_hospitals[
            [
                "Locnr",
                "Naam",
                "Organisatie",
                "Type",
                "Straat",
                "Nummer",
                "Postcode",
                "Plaats",
                "bag_id"
            ]
        ]
        .sort_values(
            [
                "bag_id",
                "Naam"
            ]
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# 13. INSPECT UNRESOLVED HOSPITALS
# ============================================================

print(
    "\nUnresolved selected hospitals:"
)


if len(hospitals_unresolved) == 0:

    print(
        "None."
    )


else:

    print(
        hospitals_unresolved[
            [
                "Locnr",
                "Naam",
                "Type",
                "Straat",
                "Nummer",
                "Postcode",
                "Plaats"
            ]
        ]
        .to_string(
            index=False
        )
    )

# ============================================================
# 14. MERGE SAME-ORGANIZATION HOSPITAL RECORDS AT
#     THE SAME PHYSICAL BAG LOCATION
# ============================================================

hospital_reference[
    "_type_priority"
] = (
    hospital_reference[
        "Type"
    ]
    .map({
        "Academisch ziekenhuis": 0,
        "Algemeen ziekenhuis": 1
    })
    .fillna(99)
)


merge_info = (
    hospital_reference
    .groupby(
        [
            "Organisatie",
            "bag_id"
        ],
        dropna=False
    )
    .agg(
        merged_count=(
            "Locnr",
            "size"
        ),
        merged_locnrs=(
            "Locnr",
            lambda x: "|".join(
                sorted(
                    x.astype(str)
                )
            )
        )
    )
    .reset_index()
)


duplicate_physical_locations = merge_info[
    merge_info[
        "merged_count"
    ] > 1
].copy()


print(
    "\nSame-organization duplicate physical hospital locations:",
    len(duplicate_physical_locations)
)


print(
    "Hospital records involved:",
    int(
        duplicate_physical_locations[
            "merged_count"
        ]
        .sum()
    )
)


hospital_reference = (
    hospital_reference
    .sort_values(
        [
            "Organisatie",
            "bag_id",
            "_type_priority",
            "Locnr"
        ]
    )
    .drop_duplicates(
        subset=[
            "Organisatie",
            "bag_id"
        ],
        keep="first"
    )
    .drop(
        columns=[
            "_type_priority"
        ]
    )
    .copy()
)


hospital_reference = hospital_reference.merge(
    merge_info,
    on=[
        "Organisatie",
        "bag_id"
    ],
    how="left"
)


print(
    "Hospital locations after physical-location deduplication:",
    len(hospital_reference)
)


# ============================================================
# 15. STANDARDIZE FINAL HOSPITAL FIELDS
# ============================================================

hospital_reference[
    "source_id"
] = (
    hospital_reference[
        "Locnr"
    ]
    .astype(str)
)


hospital_reference[
    "name"
] = hospital_reference[
    "Naam"
]


hospital_reference[
    "amenity_type"
] = "hospital"


hospital_reference[
    "category"
] = "healthcare"


hospital_reference[
    "source"
] = "RIVM/VZinfo"


final_columns = [
    "amenity_type",
    "category",
    "source",
    "source_id",
    "name",
    "Locnr",
    "Organisatienummer",
    "Organisatie",
    "Type",
    "Straat",
    "Nummer",
    "Postcode",
    "Plaats",
    "bag_id",
    "pdok_address",
    "merged_count",
    "merged_locnrs",
    "geometry"
]


hospital_final = hospital_reference[
    final_columns
].copy()


# ============================================================
# 16. SAVE FINAL HOSPITAL DATASET
# ============================================================

OUTPUT_FILE = (
    PROCESSED_AMENITY_DIR
    / "rivm_hospitals_processed.gpkg"
)


OUTPUT_LAYER = (
    "rivm_hospitals"
)


if OUTPUT_FILE.exists():

    OUTPUT_FILE.unlink()


hospital_final.to_file(
    OUTPUT_FILE,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)


print(
    "\nFINAL HOSPITAL DATASET"
)


print(
    "Final hospital locations:",
    len(hospital_final)
)


print(
    "Unique source IDs:",
    hospital_final[
        "source_id"
    ]
    .nunique()
)


print(
    "\nFinal hospitals:"
)


print(
    hospital_final[
        [
            "source_id",
            "name",
            "Type",
            "Plaats",
            "merged_count",
            "merged_locnrs"
        ]
    ]
    .sort_values(
        "name"
    )
    .to_string(
        index=False
    )
)


print(
    "\nGeometry types:"
)

print(
    hospital_final
    .geometry
    .geom_type
    .value_counts()
)


print(
    "CRS:",
    hospital_final.crs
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