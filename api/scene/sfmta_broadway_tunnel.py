"""SFMTA Broadway Tunnel Stage 1 closure + eastbound detour, hand-digitized.

Source: https://www.sfmta.com/traffic-impacts-chinatown-public-health-center-construction
Returns shapely geometries in WGS84 (lon, lat). Raises SceneInputError on any problem,
so a bad input never overwrites published data.
"""
import json
from pathlib import Path

from shapely.geometry import shape

FILES = {
    "route": ("route_eastbound_detour.geojson", "LineString"),
    "closure": ("broadway_tunnel_south_bore.geojson", "Polygon"),
    "no_return": ("broadway_no_return_zone.geojson", "Polygon"),
}


class SceneInputError(Exception):
    """An input file is missing or not what the scene expects."""


def _single_geometry(path: Path, expected_type: str):
    if not path.exists():
        raise SceneInputError(f"Missing input: {path}")
    features = json.loads(path.read_text()).get("features", [])
    if len(features) != 1:
        raise SceneInputError(f"{path.name}: expected 1 feature, found {len(features)}")
    geom = shape(features[0]["geometry"])
    # QGIS sometimes exports single features as Multi*; unwrap a one-part Multi.
    if geom.geom_type == f"Multi{expected_type}" and len(geom.geoms) == 1:
        geom = geom.geoms[0]
    if geom.geom_type != expected_type:
        raise SceneInputError(f"{path.name}: expected {expected_type}, got {geom.geom_type}")
    if not geom.is_valid:
        raise SceneInputError(f"{path.name}: invalid geometry (self-intersection?)")
    return geom


def load(inputs_dir: Path, bbox: tuple) -> dict:
    min_lon, min_lat, max_lon, max_lat = bbox
    scene = {}
    for kind, (filename, expected_type) in FILES.items():
        geom = _single_geometry(inputs_dir / filename, expected_type)
        x0, y0, x1, y1 = geom.bounds
        if not (min_lon <= x0 and x1 <= max_lon and min_lat <= y0 and y1 <= max_lat):
            raise SceneInputError(
                f"{filename}: outside the city bbox. Was it exported in EPSG:4326?"
            )
        scene[kind] = geom
    return scene