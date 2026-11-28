"""Per-city configuration. Add Calgary here later."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root

CITIES = {
    "sf": {
        "utm_epsg": 32610,  # WGS 84 / UTM zone 10N
        # (min_lon, min_lat, max_lon, max_lat): same box as the GroundTruth ors-proxy
        "bbox": (-122.55, 37.70, -122.35, 37.84),
        "inputs": ROOT / "api" / "scene" / "inputs",
        "app_out": ROOT / "app" / "public" / "data" / "sf" / "scene.geojson",
    },
}