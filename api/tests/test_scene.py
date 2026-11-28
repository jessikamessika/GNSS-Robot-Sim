from api.scene.build_scene import load_scene


def test_route_avoids_closure():
    scene = load_scene("sf")
    assert not scene["route"].intersects(scene["closure"])


def test_route_avoids_no_return_zone():
    scene = load_scene("sf")
    assert not scene["route"].intersects(scene["no_return"])


def test_utm_units_look_like_metres():
    # Route should be roughly 1-3 km. Degrees would give a tiny number.
    assert 1_000 < load_scene("sf")["route"].length < 3_000


def test_wgs84_stays_lon_lat():
    lon, lat = load_scene("sf", crs="wgs84")["route"].coords[0]
    assert -123 < lon < -122 and 37 < lat < 38