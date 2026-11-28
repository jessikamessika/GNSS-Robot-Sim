"""Build the SF scene.

- load_scene(): what the sim imports (UTM metres by default).
- main(): checks the scene, then writes WGS84 GeoJSON for app/.
Run from the repo root:  uv run python -m api.scene.build_scene
"""
import json

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import mapping

from api.scene.cities import CITIES
from api.scene import sfmta_broadway_tunnel


def load_scene(city: str = "sf", crs: str = "utm") -> dict:
    cfg = CITIES[city]
    wgs84 = sfmta_broadway_tunnel.load(cfg["inputs"], cfg["bbox"])
    if crs == "wgs84":
        return wgs84
    t = Transformer.from_crs(4326, cfg["utm_epsg"], always_xy=True)
    to_utm = lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1]))
    return {kind: shapely.transform(geom, to_utm) for kind, geom in wgs84.items()}


def write_app_geojson(city: str = "sf") -> None:
    """app/ only ever gets WGS84 (RFC 7946). Write to a temp file, then swap in."""
    out = CITIES[city]["app_out"]
    features = [
        {"type": "Feature", "properties": {"kind": kind}, "geometry": mapping(geom)}
        for kind, geom in load_scene(city, crs="wgs84").items()
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    tmp.replace(out)


def main() -> None:
    scene = load_scene("sf")
    route, closure, no_return = scene["route"], scene["closure"], scene["no_return"]
    print(f"Route length:            {route.length:,.0f} m")
    print(f"Closure area:            {closure.area:,.0f} m^2")
    print(f"Route-to-closure gap:    {route.distance(closure):.1f} m")
    print(f"Route-to-no-return gap:  {route.distance(no_return):.1f} m")
    if route.intersects(closure):
        raise SystemExit("The planned route enters the closure. Fix the inputs; nothing written.")
    if route.intersects(no_return):
        raise SystemExit("The planned route enters the no-return zone. Fix the inputs; nothing written.")
    write_app_geojson("sf")
    print(f"Wrote {CITIES['sf']['app_out']}")


if __name__ == "__main__":
    main()