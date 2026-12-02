# -*- coding: utf-8 -*-
"""
Created on Sat Oct  3 16:02:32 2026

@author: sande
"""

from pathlib import Path
import geopandas as gpd
import osmnx as ox

DATA_DIR = Path(r"C:\Users\sande\OneDrive\Desktop\Master\Year 3\TIL5060 - TIL Thesis\Data\Processed")

AMENITY_REFERENCE_FILE = DATA_DIR / "amenity_reference_area_10km.gpkg"

AMENITY_DIR = DATA_DIR / "amenities"
RAW_AMENITY_DIR = AMENITY_DIR / "raw"

RAW_AMENITY_DIR.mkdir(parents=True, exist_ok=True)

AMENITY_REFERENCE_FILE = DATA_DIR / "amenity_reference_area_10km.gpkg"

amenity_reference_area = gpd.read_file(
    AMENITY_REFERENCE_FILE,
    layer="amenity_reference_area_10km"
)

print(amenity_reference_area.crs)

amenity_reference_wgs84 = amenity_reference_area.to_crs("EPSG:4326")

query_polygon = amenity_reference_wgs84.geometry.iloc[0]

osm_tags = {
    "shop": [
        "supermarket",
        "convenience",
        "hairdresser"
    ],
    "amenity": [
        "restaurant",
        "parcel_locker",
        "bank",
        "atm",
        "pharmacy",
        "doctors",
        "dentist",
        "library",
        "cinema",
        "theatre",
        "community_centre",
        "university",
        "college"
    ],
    "leisure": [
        "park",
        "playground",
        "fitness_centre"
    ],
    "healthcare": [
        "doctor"
    ]
}

ox.settings.use_cache = True
ox.settings.requests_timeout = 300

osm_amenities_raw = ox.features_from_polygon(
    query_polygon,
    tags=osm_tags
)

print("OSM features retrieved:", len(osm_amenities_raw))

osm_amenities_raw = osm_amenities_raw.reset_index()

print(osm_amenities_raw.columns[:10].tolist())

RAW_OSM_FILE = RAW_AMENITY_DIR / "osm_amenities_raw.gpkg"

osm_points = osm_amenities_raw[
    osm_amenities_raw.geom_type == "Point"
].copy()

osm_polygons = osm_amenities_raw[
    osm_amenities_raw.geom_type.isin(["Polygon", "MultiPolygon"])
].copy()

osm_lines = osm_amenities_raw[
    osm_amenities_raw.geom_type.isin(["LineString", "MultiLineString"])
].copy()

osm_points.to_file(
    RAW_OSM_FILE,
    layer="points",
    driver="GPKG"
)

osm_polygons.to_file(
    RAW_OSM_FILE,
    layer="polygons",
    driver="GPKG"
)

if len(osm_lines) > 0:
    osm_lines.to_file(
        RAW_OSM_FILE,
        layer="lines",
        driver="GPKG"
    )

print("Saved raw OSM data to:", RAW_OSM_FILE)
print("Points:", len(osm_points))
print("Polygons/multipolygons:", len(osm_polygons))
print("Lines:", len(osm_lines))

line_columns = [
    col for col in
    ["element", "id", "name", "shop", "amenity", "leisure", "healthcare"]
    if col in osm_lines.columns
]

print(osm_lines[line_columns].to_string(index=False))