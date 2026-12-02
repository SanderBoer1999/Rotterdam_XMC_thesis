# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 15:17:50 2026

@author: sande
"""

"""
Merge all processed amenity sources into one standardized
master amenity dataset for the accessibility analysis.
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd


# ============================================================
# 1. FILE PATHS
# ============================================================

DATA_DIR = Path(
    r"C:\Users\sande\OneDrive\Desktop\Master\Year 3"
    r"\TIL5060 - TIL Thesis\Data\Processed"
)

PROCESSED_AMENITY_DIR = (
    DATA_DIR
    / "amenities"
    / "processed"
)


REFERENCE_AREA_FILE = (
    DATA_DIR
    / "amenity_reference_area_10km.gpkg"
)


OUTPUT_FILE = (
    PROCESSED_AMENITY_DIR
    / "amenities_final.gpkg"
)


OUTPUT_LAYER = (
    "amenities_final"
)


# ============================================================
# 2. SOURCE FILES
# ============================================================

SOURCE_DATASETS = [
    {
        "name": "OSM",
        "file":
            PROCESSED_AMENITY_DIR
            / "osm_amenities_processed.gpkg",
        "layer":
            "osm_amenities"
    },
    {
        "name": "LRK kindergarten",
        "file":
            PROCESSED_AMENITY_DIR
            / "lrk_kindergarten_processed.gpkg",
        "layer":
            "lrk_kindergarten"
    },
    {
        "name": "DUO primary schools",
        "file":
            PROCESSED_AMENITY_DIR
            / "duo_primary_schools_processed.gpkg",
        "layer":
            "duo_primary_schools"
    },
    {
        "name": "DUO secondary schools",
        "file":
            PROCESSED_AMENITY_DIR
            / "duo_secondary_schools_processed.gpkg",
        "layer":
            "duo_secondary_schools"
    },
    {
        "name": "GTFS public transport",
        "file":
            PROCESSED_AMENITY_DIR
            / "gtfs_public_transport_processed.gpkg",
        "layer":
            "gtfs_public_transport"
    },
    {
        "name": "RIVM hospitals",
        "file":
            PROCESSED_AMENITY_DIR
            / "rivm_hospitals_processed.gpkg",
        "layer":
            "rivm_hospitals"
    }
]


# ============================================================
# 3. FINAL AMENITY-TYPE -> CATEGORY MAPPING
# ============================================================

CATEGORY_MAP = {
    "supermarket":
        "food",

    "grocery_store":
        "food",

    "restaurant":
        "food",

    "hairdresser":
        "everyday_services",

    "parcel_locker":
        "everyday_services",

    "bank_atm":
        "everyday_services",

    "pharmacy":
        "healthcare",

    "gp":
        "healthcare",

    "dentist":
        "healthcare",

    "hospital":
        "healthcare",

    "kindergarten":
        "education",

    "primary_school":
        "education",

    "secondary_school":
        "education",

    "park":
        "recreation_green",

    "playground":
        "recreation_green",

    "gym":
        "recreation_green",

    "library":
        "culture_social",

    "cinema_theatre":
        "culture_social",

    "community_centre":
        "culture_social",

    "pt_access":
        "public_transport",

    "train_station":
        "public_transport"
}


EXPECTED_AMENITY_TYPES = set(
    CATEGORY_MAP.keys()
)


# ============================================================
# 4. LOAD AND STANDARDIZE EACH SOURCE
# ============================================================

source_frames = []


for dataset in SOURCE_DATASETS:

    source_name = dataset[
        "name"
    ]

    source_file = dataset[
        "file"
    ]

    source_layer = dataset[
        "layer"
    ]


    if not source_file.exists():

        raise FileNotFoundError(
            f"\nMissing processed amenity file:\n"
            f"{source_file}"
        )


    print(
        "\nLoading:",
        source_name
    )


    gdf = gpd.read_file(
        source_file,
        layer=source_layer
    )


    print(
        "Records:",
        len(gdf)
    )


    print(
        "CRS:",
        gdf.crs
    )

    # OSM retains its original identifier as element + id.
    # Construct the standardized source_id here.

    if (
        source_name == "OSM"
        and
        "source_id" not in gdf.columns
    ):

        required_osm_id_columns = [
            "element",
            "id"
        ]


        missing_osm_id_columns = [
            column
            for column in required_osm_id_columns
            if column not in gdf.columns
        ]


        if len(missing_osm_id_columns) > 0:

            raise ValueError(
                "\nOSM cannot construct source_id because "
                "these identifier columns are missing:\n"
                + "\n".join(
                    missing_osm_id_columns
                )
            )


        gdf[
            "source_id"
        ] = (
            gdf[
                "element"
            ]
            .astype(str)
            +
            ":"
            +
            gdf[
                "id"
            ]
            .astype(str)
        )


        print(
            "Constructed OSM source_id from element + id."
        )


        print(
            "Unique OSM source IDs:",
            gdf[
                "source_id"
            ]
            .nunique()
        )

    # The OSM file may contain an OSM tag called "source".
    # For the master amenity dataset, "source" means dataset
    # provenance, so standardize it explicitly.

    if source_name == "OSM":

        gdf[
            "source"
        ] = "OSM"


        print(
            "Standardized OSM source provenance: OSM"
        )

    required_columns = [
        "amenity_type",
        "source",
        "source_id",
        "name",
        "geometry"
    ]


    missing_columns = [
        column
        for column in required_columns
        if column not in gdf.columns
    ]


    if len(missing_columns) > 0:

        raise ValueError(
            f"\n{source_name} is missing required columns:\n"
            + "\n".join(
                missing_columns
            )
        )


    if gdf.crs is None:

        raise ValueError(
            f"{source_name} has no CRS."
        )


    if gdf.crs.to_epsg() != 28992:

        gdf = gdf.to_crs(
            "EPSG:28992"
        )


    # Keep only the fields required for the master dataset.
    # Source-specific detail remains preserved in the
    # individual processed source files.

    standardized = gdf[
        [
            "amenity_type",
            "source",
            "source_id",
            "name",
            "geometry"
        ]
    ].copy()


    standardized[
        "source_id"
    ] = standardized[
        "source_id"
    ].astype(str)


    standardized[
        "amenity_type"
    ] = standardized[
        "amenity_type"
    ].astype(str)


    source_frames.append(
        standardized
    )


# ============================================================
# 5. MERGE ALL SOURCES
# ============================================================

amenities = gpd.GeoDataFrame(
    pd.concat(
        source_frames,
        ignore_index=True
    ),
    geometry="geometry",
    crs="EPSG:28992"
)


print(
    "\nCombined amenity records before final checks:",
    len(amenities)
)


# ============================================================
# 6. VALIDATE AMENITY TYPES
# ============================================================

observed_amenity_types = set(
    amenities[
        "amenity_type"
    ]
    .dropna()
    .unique()
)


missing_expected_types = (
    EXPECTED_AMENITY_TYPES
    -
    observed_amenity_types
)


unexpected_types = (
    observed_amenity_types
    -
    EXPECTED_AMENITY_TYPES
)


print(
    "\nObserved amenity types:",
    len(observed_amenity_types)
)


print(
    "Missing expected amenity types:",
    sorted(
        missing_expected_types
    )
)


print(
    "Unexpected amenity types:",
    sorted(
        unexpected_types
    )
)


if len(missing_expected_types) > 0:

    raise ValueError(
        "One or more expected amenity types are missing."
    )


if len(unexpected_types) > 0:

    raise ValueError(
        "One or more unexpected amenity types were found."
    )


# ============================================================
# 7. APPLY FINAL CATEGORY MAPPING
# ============================================================

amenities[
    "category"
] = amenities[
    "amenity_type"
].map(
    CATEGORY_MAP
)


if amenities[
    "category"
].isna().any():

    raise ValueError(
        "Some amenity records could not be assigned "
        "to a final category."
    )


# ============================================================
# 8. CREATE GLOBALLY UNIQUE AMENITY ID
# ============================================================

amenities[
    "amenity_id"
] = (
    amenities[
        "source"
    ]
    .astype(str)
    +
    ":"
    +
    amenities[
        "amenity_type"
    ]
    .astype(str)
    +
    ":"
    +
    amenities[
        "source_id"
    ]
    .astype(str)
)


duplicate_amenity_ids = (
    amenities[
        "amenity_id"
    ]
    .duplicated()
)


print(
    "\nDuplicate global amenity IDs:",
    int(
        duplicate_amenity_ids.sum()
    )
)


if duplicate_amenity_ids.any():

    duplicate_rows = amenities[
        duplicate_amenity_ids
        |
        amenities[
            "amenity_id"
        ]
        .duplicated(
            keep=False
        )
    ]


    print(
        "\nDuplicate amenity IDs:"
    )


    print(
        duplicate_rows[
            [
                "amenity_id",
                "amenity_type",
                "source",
                "source_id",
                "name"
            ]
        ]
        .sort_values(
            "amenity_id"
        )
        .to_string(
            index=False
        )
    )


    raise ValueError(
        "Duplicate global amenity IDs detected."
    )


# ============================================================
# 9. FINAL REFERENCE-AREA CHECK
# ============================================================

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


before_reference_filter = len(
    amenities
)


amenities = amenities[
    amenities.geometry.intersects(
        reference_geometry
    )
].copy()


print(
    "\nAmenities before final reference-area check:",
    before_reference_filter
)


print(
    "Amenities after final reference-area check:",
    len(amenities)
)


print(
    "Amenities removed by final reference-area check:",
    before_reference_filter
    -
    len(amenities)
)


# ============================================================
# 10. FINAL GEOMETRY CHECKS
# ============================================================

print(
    "\nMissing geometries:",
    amenities.geometry.isna().sum()
)


print(
    "Empty geometries:",
    amenities.geometry.is_empty.sum()
)


print(
    "\nGeometry types:"
)

print(
    amenities
    .geometry
    .geom_type
    .value_counts()
)


if not (
    amenities.geometry.geom_type
    ==
    "Point"
).all():

    raise ValueError(
        "Final amenity dataset contains non-point geometries."
    )


# ============================================================
# 11. FINAL COLUMN ORDER
# ============================================================

final_columns = [
    "amenity_id",
    "amenity_type",
    "category",
    "source",
    "source_id",
    "name",
    "geometry"
]


amenities_final = amenities[
    final_columns
].copy()


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print(
    "\nFINAL AMENITY COUNTS BY TYPE:"
)


amenity_counts = (
    amenities_final[
        "amenity_type"
    ]
    .value_counts()
    .sort_index()
)


print(
    amenity_counts
)


print(
    "\nNumber of amenity types:",
    amenities_final[
        "amenity_type"
    ]
    .nunique()
)


print(
    "\nFINAL AMENITY COUNTS BY CATEGORY:"
)


print(
    amenities_final[
        "category"
    ]
    .value_counts()
)


print(
    "\nFINAL TOTAL AMENITIES:",
    len(amenities_final)
)


print(
    "CRS:",
    amenities_final.crs
)


# ============================================================
# 13. SAVE FINAL MASTER AMENITY DATASET
# ============================================================

if OUTPUT_FILE.exists():

    OUTPUT_FILE.unlink()


amenities_final.to_file(
    OUTPUT_FILE,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)


print(
    "\nSaved final master amenity dataset to:"
)

print(
    OUTPUT_FILE
)


print(
    "Layer:",
    OUTPUT_LAYER
)