"""python3 -m pytest vision -q   (needs numpy, OpenCV and pytest. The camera is not needed)"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_loco  # noqa: E402
from spot import speed_report  # noqa: E402
from spotter import decode, fit, read_metadata  # noqa: E402
from targets import CLASSES, TARGETS, Target, active_targets  # noqa: E402

NAMES = dict(enumerate(CLASSES))


def guesses(*rows):
    """rows of (cx, cy, w, h, pallet score, forklift score) -> the model's layout"""
    return np.array(rows, np.float32).T


def test_camera_frame_fits_without_padding():
    pic, scale, x, y = fit(np.zeros((972, 1296, 3), np.uint8), (640, 480))
    assert pic.shape == (480, 640, 3) and (x, y) == (0, 0) and scale == pytest.approx(640 / 1296)


def test_box_comes_back_in_frame_pixels_with_padding():
    _, scale, x, y = fit(np.zeros((1080, 1920, 3), np.uint8), (640, 480))      # wide photo: padded top and bottom
    raw = guesses((320, 240, 64, 32, 0.9, 0.0))                                # centre of the padded picture
    d, = decode(raw, NAMES, {"pallet": 0.5}, scale, x, y, (1920, 1080))
    assert d.name == "pallet" and np.allclose(d.box, (864, 492, 1056, 588), atol=1)


def test_weak_and_overlapping_guesses_are_dropped():
    raw = guesses((100, 100, 40, 40, 0.9, 0), (102, 100, 40, 40, 0.8, 0), (300, 100, 40, 40, 0.7, 0), (400, 300, 40, 40, 0.3, 0))
    seen = decode(raw, NAMES, {"pallet": 0.5}, 1, 0, 0, (640, 480))
    assert [round(d.conf, 1) for d in seen] == [0.9, 0.7]


def test_box_is_clipped_to_the_frame():
    d, = decode(guesses((5, 5, 40, 40, 0.9, 0)), NAMES, {"pallet": 0.5}, 1, 0, 0, (640, 480))
    assert d.box == (0, 0, 25, 25)


def test_forklift_is_ignored_until_switched_on():
    raw = guesses((100, 100, 40, 40, 0.0, 0.95))
    assert active_targets() == {"pallet": TARGETS["pallet"].min_conf}
    assert decode(raw, NAMES, active_targets(), 1, 0, 0, (640, 480)) == []
    on = active_targets({**TARGETS, "forklift": Target(0.4)})
    assert decode(raw, NAMES, on, 1, 0, 0, (640, 480))[0].name == "forklift"


def test_a_pallet_under_a_forklift_keeps_both():
    raw = guesses((100, 100, 40, 40, 0.9, 0), (100, 100, 42, 42, 0, 0.8))
    assert len(decode(raw, NAMES, {"pallet": 0.5, "forklift": 0.4}, 1, 0, 0, (640, 480))) == 2


def test_every_target_is_a_class_the_model_learns():
    assert set(TARGETS) <= set(CLASSES)


def test_metadata(tmp_path):
    (tmp_path / "metadata.yaml").write_text("stride: 32\nimgsz:\n- 480\n- 640\nnames:\n  0: pallet\n  1: forklift\nargs:\n  batch: 1\n")
    assert read_metadata(tmp_path) == (NAMES, (640, 480))


def test_speed_report_in_cm():
    assert "moves 2.6 cm during a typical look" in speed_report([100.0] * 20)


def test_loco_conversion_keeps_test_warehouse_apart(tmp_path):
    src = tmp_path / "loco"
    imgs = []
    for i, sub in enumerate(("subset-1", "subset-4")):
        (src / "x" / "dataset" / sub).mkdir(parents=True)
        (src / "x" / "dataset" / sub / "same.jpg").write_bytes(b"jpg")
        imgs.append(dict(id=i, path=f"/dataset/{sub}/same.jpg", file_name="same.jpg", width=100, height=200))
    anns = [dict(image_id=0, category_id=7, bbox=[10, 20, 20, 40]), dict(image_id=0, category_id=3, bbox=[0, 0, 5, 5]),
            dict(image_id=1, category_id=5, bbox=[90, 0, 30, 20])]                 # runs off the right edge
    cats = [dict(id=3, name="small_load_carrier"), dict(id=5, name="forklift"), dict(id=7, name="pallet")]
    (src / "loco-all-v1.json").write_text(json.dumps(dict(images=imgs, annotations=anns, categories=cats)))
    out = tmp_path / "out"
    prepare_loco.convert(src, out)
    assert (out / "labels/train/subset-1_same.txt").read_text() == "0 0.200000 0.200000 0.200000 0.200000"
    assert (out / "labels/val/subset-4_same.txt").read_text() == "1 0.950000 0.050000 0.100000 0.100000"
    assert (out / "images/val/subset-4_same.jpg").read_bytes() == b"jpg"


def test_real_model_gives_the_same_sane_answer_every_time():
    """Needs ncnn, so it's skipped where that isn't installed. Catches the freed-memory bug in Spotter.spot()."""
    sys.path.append(str(Path.home() / "vision-libs"))
    pytest.importorskip("ncnn")
    from spotter import Spotter
    s = Spotter(Path(__file__).resolve().parent / "models/yolo26n")
    frame = np.random.default_rng(0).integers(0, 255, (972, 1296, 3), np.uint8)
    frame[300:700, 400:900] = 200
    answers = [s.spot(frame) for _ in range(8)]
    assert all(a == answers[0] for a in answers) and len(answers[0]) < 10
