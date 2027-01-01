"""Tests for camera self-calibration (calibrate.py, car_frame.camera_mount/aim_camera). No hardware:
fake marker corners from a known camera pose, plus pixel noise. Run: python3 -m pytest demo/test_calibrate.py -q"""
import builtins
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.modules.setdefault("picamera2", types.SimpleNamespace(Picamera2=None))   # pi_see_markers imports it at the top

import calibrate as cb  # noqa: E402
import car_frame  # noqa: E402
from car_frame import load_mat, to_car_frame  # noqa: E402
from markers import DICT, camera_matrix  # noqa: E402

MAT = load_mat()
MM = MAT["markers"]
START = MAT["start"]
TRUE = dict(pan=26.4, tilt=18.7, roll=0.8, cam=(START[0] + 0.01, START[1] - 0.005, 0.112))  # a made-up "real" mount


def rvec_tvec(pan, tilt, roll, cam, h0=0.0):
    """Camera pan (deg left of the mat's +x), tilt (deg down), roll (deg, right side down), position
    -> OpenCV rvec, tvec (mat -> camera). The inverse of calibrate.pose_from()."""
    psi, t, r = np.radians(h0 + pan), np.radians(tilt), np.radians(roll)
    fwd = np.array([np.cos(t) * np.cos(psi), np.cos(t) * np.sin(psi), -np.sin(t)])
    right0 = np.array([np.sin(psi), -np.cos(psi), 0.0])
    down0 = np.cross(fwd, right0)
    right = np.cos(r) * right0 + np.sin(r) * down0
    down = -np.sin(r) * right0 + np.cos(r) * down0
    R = np.column_stack([right, down, fwd]).T
    return cv2.Rodrigues(R)[0], -R @ np.asarray(cam, float)


def project(ids, pan, tilt, roll, cam, f=cb.F_PX, mm=MM):
    """{id: 4x2 pixel corners} the camera would see. mm: where the markers REALLY are."""
    rv, tv = rvec_tvec(pan, tilt, roll, cam)
    obj, _ = cb.stack_points({i: np.zeros((4, 2)) for i in ids}, mm, cb.SIDE_M)
    p, _ = cv2.projectPoints(obj, rv, tv, camera_matrix(f, *cb.SIZE), None)
    return {i: c for i, c in zip(sorted(ids), p.reshape(-1, 4, 2))}


def fake_frames(ids=(0, 1, 2), n=10, noise_px=0.5, seed=0, drift_deg=0.0, f=cb.F_PX, **pose):
    """n frames of noisy corners. drift_deg: the camera turns this much per frame (a moving car)."""
    p = {**TRUE, **pose}
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n):
        clean = project(ids, p["pan"] + k * drift_deg, p["tilt"], p["roll"], p["cam"], f=f)
        frames.append({i: c + rng.normal(0, noise_px, c.shape) for i, c in clean.items()})
    return frames


def render(ids, pan, tilt, roll, cam, rotate=None):
    """A fake camera image of the mat's markers. rotate={id: k}: that marker printed turned k x 90 deg."""
    canvas = np.full((cb.SIZE[1], cb.SIZE[0]), 255, np.uint8)
    for i, c in project(ids, pan, tilt, roll, cam).items():
        m = cv2.aruco.generateImageMarker(DICT, i, 600)
        m = np.rot90(m, (rotate or {}).get(i, 0)).copy()
        src = np.float32([[0, 0], [600, 0], [600, 600], [0, 600]])
        H = cv2.getPerspectiveTransform(src, c.astype(np.float32))
        canvas = np.minimum(canvas, cv2.warpPerspective(m, H, cb.SIZE, borderValue=255))
    return cv2.GaussianBlur(canvas, (3, 3), 0)


@pytest.fixture
def files(tmp_path, monkeypatch):
    """calib.json and camera_nudge.json in a temp folder, so tests never touch the real ones."""
    calib, nudge = tmp_path / "calib.json", tmp_path / "camera_nudge.json"
    monkeypatch.setattr(car_frame, "CALIB_FILE", calib)
    monkeypatch.setattr(car_frame, "NUDGE_FILE", nudge)
    monkeypatch.setattr(cb, "SERVO_SETTLE_S", 0.0)
    return calib, nudge


class FakeCar:
    def __init__(self):
        self.calls = []

    def set_cam_pan_angle(self, a):
        self.calls.append(("pan", a))

    def set_cam_tilt_angle(self, a):
        self.calls.append(("tilt", a))


# ---- The solve ------------------------------------------------------------------------------

def test_recovers_a_known_pose_from_noisy_corners():
    res = cb.calibrate(fake_frames(), MAT)
    p = res["pose"]
    assert res["verdict"] == cb.PASS
    assert abs(p["pan_left_deg"] - TRUE["pan"]) < 0.1
    assert abs(p["tilt_down_deg"] - TRUE["tilt"]) < 0.1
    assert abs(p["roll_deg"] - TRUE["roll"]) < 0.2
    assert abs(p["height_m"] - TRUE["cam"][2]) < 0.001
    assert p["rms_px"] < 0.5
    assert "assumes the car is parked straight" in "\n".join(res["lines"])
    assert "NOT accuracy" in "\n".join(res["lines"]) and cb.POS_ERR_LINE in "\n".join(res["lines"])


def test_angle_error_over_many_noisy_runs():
    """0.5 px corner noise, 10 frames averaged, markers 0-2. Simulation, not the car."""
    err = []
    for seed in range(40):
        p = cb.solve_pose(cb.steady_corners(fake_frames(seed=seed), MM)[0], MM, cb.F_PX, cb.SIDE_M)
        err.append([p["pan_left_deg"] - TRUE["pan"], p["tilt_down_deg"] - TRUE["tilt"], p["roll_deg"] - TRUE["roll"]])
    rms = np.sqrt(np.mean(np.square(err), axis=0))
    print(f"\nsimulated RMS error pan {rms[0]:.3f}, tilt {rms[1]:.3f}, roll {rms[2]:.3f} deg")
    assert rms.max() < 0.05


def test_rendered_mat_image_end_to_end():
    """Real detector + sub-pixel corners on a drawn picture: the corner order matches the mat axes."""
    gray = render((0, 1, 2), TRUE["pan"], TRUE["tilt"], TRUE["roll"], TRUE["cam"])
    seen = cb.detect(gray, cb.calib_detector())
    assert sorted(seen) == [0, 1, 2]
    res = cb.calibrate([seen] * 6, MAT)
    assert res["verdict"] == cb.PASS
    assert abs(res["pose"]["pan_left_deg"] - TRUE["pan"]) < 0.3
    assert abs(res["pose"]["tilt_down_deg"] - TRUE["tilt"]) < 0.3


def test_marker_stuck_down_turned_fails():
    """If a printed marker were turned 90 deg, its corners wouldn't match the mat axes: FAIL, not a quiet error."""
    gray = render((0, 1, 2), TRUE["pan"], TRUE["tilt"], TRUE["roll"], TRUE["cam"], rotate={1: 1})
    res = cb.calibrate([cb.detect(gray, cb.calib_detector())] * 6, MAT)
    assert res["verdict"] == cb.FAIL


def test_keeps_the_answer_above_the_mat():
    res = cb.calibrate(fake_frames(), MAT)
    assert res["pose"]["height_m"] > 0


def test_one_marker_is_refused():
    res = cb.calibrate(fake_frames(ids=(1,)), MAT)
    assert res["verdict"] == "REFUSED" and "needs 2" in res["lines"][0]
    with pytest.raises(ValueError):
        cb.calib_record(res)


def test_two_markers_are_enough():
    res = cb.calibrate(fake_frames(ids=(0, 1)), MAT)
    assert res["verdict"] == cb.PASS and res["ids"] == [0, 1]


def test_moving_car_fails_repeatability():
    res = cb.calibrate(fake_frames(drift_deg=0.3), MAT)
    assert res["verdict"] == cb.FAIL
    assert any(s == cb.FAIL and "repeatability" in m for s, m, _ in res["checks"])


def test_wrong_f_px_fails_and_reports_the_best_fit():
    true_f = cb.F_PX * 1.10
    res = cb.calibrate(fake_frames(f=true_f), MAT)
    assert res["verdict"] == cb.FAIL                                 # the corners don't fit: pixel error
    assert abs(res["f_best"] / true_f - 1) < 0.01                    # ...and the focal line says why
    assert any(s == cb.WARN and "best-fit focal" in m for s, m, _ in res["checks"])
    assert cb.F_PX == 1221                                           # reported only, never changed


def test_pixel_error_bands():
    for noise, want in ((0.5, cb.PASS), (2.0, cb.WARN), (4.0, cb.FAIL)):
        p = cb.calibrate(fake_frames(noise_px=noise, n=1) * 6, MAT)   # same frame 6x: noise isn't averaged away
        assert p["checks"][0][0] == want, (noise, p["checks"][0])


def test_parked_outside_the_start_box_fails():
    res = cb.calibrate(fake_frames(cam=(START[0] + 0.15, START[1], 0.11)), MAT)
    assert res["verdict"] == cb.FAIL and any("start box" in m for _, m, _ in res["checks"])


def test_big_roll_is_a_warning_only():
    res = cb.calibrate(fake_frames(roll=3.0), MAT)
    assert res["verdict"] == cb.PASS and any(s == cb.WARN and "roll" in m for s, m, _ in res["checks"])


def test_marker_position_error_vs_pan():
    """Change A: random 2 mm errors (1 sigma, each axis) on markers 0 and 1, the only ones in view."""
    rng = np.random.default_rng(1)
    err = []
    for _ in range(400):
        real = {i: MM[i] + rng.normal(0, 0.002, 2) for i in MM}
        corners = project((0, 1), TRUE["pan"], TRUE["tilt"], 0.0, TRUE["cam"], mm=real)
        err.append(cb.solve_pose(corners, MM, cb.F_PX, cb.SIDE_M)["pan_left_deg"] - TRUE["pan"])
    rms = float(np.sqrt(np.mean(np.square(err))))
    print(f"\n2 mm marker error, markers 0+1: pan error RMS {rms:.2f} deg, 95% {np.percentile(np.abs(err), 95):.2f}")
    assert 0.5 < rms < 0.7 and "0.6 degrees" in cb.POS_ERR_LINE


# ---- Saving and calib.json ------------------------------------------------------------------

def test_fail_is_never_saved(files):
    calib, _ = files
    res = cb.calibrate(fake_frames(f=cb.F_PX * 1.1), MAT)
    assert not cb.finish(res, no_save=False)
    assert not calib.exists()


def test_pass_is_saved_with_the_time(files):
    calib, _ = files
    assert cb.finish(cb.calibrate(fake_frames(), MAT), no_save=False, now=0)
    c = json.loads(calib.read_text())
    assert c["time"] and c["pan_setting"] == car_frame.PAN_SETTING
    assert abs(c["pan_left_deg"] - TRUE["pan"]) < 0.1


def test_no_save_saves_nothing(files, capsys):
    calib, nudge = files
    cb.write_json(nudge, {"pan": 5.0, "tilt": 0.0, "baseline": {"pan_left_deg": 25, "tilt_down_deg": 20}})
    assert not cb.finish(cb.calibrate(fake_frames(), MAT), no_save=True)
    out = capsys.readouterr().out
    assert not calib.exists() and "hidden nudge" not in out


def test_missing_calib_json_uses_the_constants(files):
    obs = {"id": 0, "forward": 0.3, "left": 0.05, "down": 0.08}
    pan, tilt, source = car_frame.camera_mount()
    assert (pan, tilt) == (car_frame.PAN_LEFT_DEG, car_frame.TILT_DOWN_DEG) and "no calib.json" in source
    assert to_car_frame(obs) == to_car_frame(obs, car_frame.PAN_LEFT_DEG, car_frame.TILT_DOWN_DEG)


def test_to_car_frame_picks_up_a_new_calib_without_reimport(files):
    """The old default arguments were fixed at import. Now a new calib.json counts at once."""
    obs = {"id": 0, "forward": 0.3, "left": 0.05, "down": 0.08}
    before = to_car_frame(obs)
    cb.finish(cb.calibrate(fake_frames(), MAT), no_save=False)
    after = to_car_frame(obs)
    assert after != before
    assert after == to_car_frame(obs, *car_frame.camera_mount()[:2])
    assert abs(car_frame.camera_mount()[0] - TRUE["pan"]) < 0.1
    assert to_car_frame(obs, 0.0, 0.0)["forward"] == pytest.approx(0.3)   # explicit angles still win (follow_me)


def test_calib_for_other_servo_settings_is_ignored(files):
    calib, _ = files
    cb.write_json(calib, {"pan_setting": -30, "tilt_setting": -20, "pan_left_deg": 31, "tilt_down_deg": 21})
    pan, _, source = car_frame.camera_mount()
    assert pan == car_frame.PAN_LEFT_DEG and "was for pan -30" in source


def test_reset_deletes_both(files):
    calib, nudge = files
    cb.write_json(calib, {}), cb.write_json(nudge, {})
    cb.reset()
    assert not calib.exists() and not nudge.exists()


# ---- The nudge ------------------------------------------------------------------------------

def test_aim_camera_adds_the_nudge(files):
    _, nudge = files
    px = FakeCar()
    car_frame.aim_camera(px)
    assert px.calls == [("pan", car_frame.PAN_SETTING), ("tilt", car_frame.TILT_SETTING)]
    cb.write_json(nudge, {"pan": 5.5, "tilt": -4.0})
    px = FakeCar()
    car_frame.aim_camera(px)
    assert px.calls == [("pan", car_frame.PAN_SETTING + 5.5), ("tilt", car_frame.TILT_SETTING - 4.0)]


def test_pick_nudge_sizes():
    rng = np.random.default_rng(3)
    for _ in range(200):
        dp, dt = cb.pick_nudge(rng)
        assert (dp, dt) != (0.0, 0.0)
        for v in (dp, dt):
            assert v == 0.0 or 4.0 <= abs(v) <= 8.0


def test_choose_nudge_tries_again_when_markers_leave_the_view():
    counts = iter([1, 1, 3])                       # e.g. marker 0 cut off twice
    tried = []

    def in_view(dp, dt):
        tried.append((dp, dt))
        return next(counts)
    pick = cb.choose_nudge(in_view, np.random.default_rng(0))
    assert len(tried) == 3 and pick == tried[-1]
    assert cb.choose_nudge(lambda dp, dt: 1, np.random.default_rng(0), tries=4) is None


def test_no_nudge_when_the_baseline_fails(files):
    _, nudge = files
    px = FakeCar()
    bad = cb.calibrate(fake_frames(f=cb.F_PX * 1.1), MAT)
    assert not cb.do_nudge(px, bad, MM, look=lambda n: fake_frames(n=n))
    assert px.calls == [] and not nudge.exists()


def test_nudge_stores_the_fresh_baseline_and_prints_no_numbers(files, capsys):
    _, nudge = files
    px = FakeCar()
    base = cb.calibrate(fake_frames(), MAT)
    assert cb.do_nudge(px, base, MM, look=lambda n: fake_frames(n=n), rng=np.random.default_rng(7))
    n = json.loads(nudge.read_text())
    assert n["baseline"]["pan_left_deg"] == base["pose"]["pan_left_deg"]
    out = capsys.readouterr().out
    for v in (n["pan"], n["tilt"]):
        assert v == 0.0 or f"{abs(v):.1f}" not in out
    assert "DON'T MOVE THE CAR" in out


def test_nudge_is_found_and_revealed_only_after_saving(files, capsys):
    calib, nudge = files
    base = cb.calibrate(fake_frames(), MAT)
    cb.write_json(nudge, {"pan": 6.0, "tilt": -5.0, "baseline": base["pose"]})
    # Servo pan +6 = camera 6 deg further right; tilt -5 = 5 deg further down (Jess's car).
    after = cb.calibrate(fake_frames(pan=TRUE["pan"] - 6.0, tilt=TRUE["tilt"] + 5.0, seed=9), MAT)
    assert after["verdict"] == cb.PASS
    assert cb.finish(after, no_save=False)
    out = capsys.readouterr().out
    assert out.index("saved") < out.index("hidden nudge vs what I found")
    assert "commanded 6.0 deg right" in out and "commanded 5.0 deg down" in out
    assert "true nudge" not in out
    assert abs((base["pose"]["pan_left_deg"] - after["pose"]["pan_left_deg"]) - 6.0) < 0.1
    assert abs((after["pose"]["tilt_down_deg"] - base["pose"]["tilt_down_deg"]) - 5.0) < 0.1


def test_solver_never_reads_the_nudge_file(files, monkeypatch):
    _, nudge = files
    clean = cb.calibrate(fake_frames(), MAT)["pose"]
    cb.write_json(nudge, {"pan": 7.0, "tilt": 7.0, "baseline": {"pan_left_deg": 0, "tilt_down_deg": 0}})

    def trap(*a, **k):
        raise AssertionError("the solver opened the nudge file")
    real_open, real_read = builtins.open, Path.read_text
    monkeypatch.setattr(car_frame, "load_nudge", trap)
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: trap() if "camera_nudge" in str(f) else real_open(f, *a, **k))
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: trap() if "camera_nudge" in self.name else real_read(self, *a, **k))
    poisoned = cb.calibrate(fake_frames(), MAT)["pose"]
    assert poisoned == clean


# ---- The phone page: card, picture, one-tap run -----------------------------------------------

OLD = {"pan": TRUE["pan"], "tilt": TRUE["tilt"], "time": "2026-12-31 18:00:00"}
NOW = cb.time.mktime(cb.time.strptime("2026-12-31 18:12:00", "%Y-%m-%d %H:%M:%S"))


def rows(card):
    return {k: v for k, v in card["rows"]}


def test_expected_corners_is_the_inverse_of_the_solve():
    """At the solved angles they land on the detected corners; at other angles they move like a real camera would."""
    p = cb.calibrate(fake_frames(noise_px=0.0), MAT)["pose"]
    for pan, tilt in ((TRUE["pan"], TRUE["tilt"]), (TRUE["pan"] + 5, TRUE["tilt"] - 3)):
        want = project((0, 1, 2), pan, tilt, TRUE["roll"], TRUE["cam"])
        got = cb.expected_corners(p, pan, tilt, MAT)
        assert all(np.abs(got[i] - want[i]).max() < 0.1 for i in want)


def test_misplaced_is_zero_for_the_same_angles_and_grows_with_pan():
    p = cb.calibrate(fake_frames(noise_px=0.0), MAT)["pose"]
    assert cb.misplaced_m(p, p["pan_left_deg"], p["tilt_down_deg"], [0, 1, 2], MAT) < 1e-9
    dist = np.mean([np.hypot(*(MM[i] - np.array(TRUE["cam"][:2]))) for i in MM])
    off = cb.misplaced_m(p, p["pan_left_deg"] + 5, p["tilt_down_deg"], [0, 1, 2], MAT)
    assert off == pytest.approx(dist * 2 * np.sin(np.radians(2.5)), rel=0.05)     # an arc of 5 deg at that distance


def test_card_says_pass_only_when_saved():
    res = cb.calibrate(fake_frames(), MAT)
    c = cb.make_card(res, OLD, MAT, saved=True, now=NOW)
    assert c["status"] == "pass" and c["title"].startswith("PASS") and "12 min ago" in rows(c)["Change"]
    assert cb.make_card(res, OLD, MAT, saved=False, now=NOW)["title"] == "CHECK: saved calibration still fits"


def test_card_check_only_tells_a_moved_camera():
    res = cb.calibrate(fake_frames(tilt=TRUE["tilt"] - 6.0), MAT)
    c = cb.make_card(res, OLD, MAT, saved=False, now=NOW)
    assert c["status"] == "warn" and "camera moved" in c["title"] and "6.0° up" in rows(c)["Change"]
    never = cb.make_card(res, {**OLD, "time": None}, MAT, saved=False)
    assert "nothing is saved yet" in never["title"] and "Servo settings" in rows(never)


def test_card_fail_and_refused_say_what_the_drives_still_use():
    bad = cb.make_card(cb.calibrate(fake_frames(f=cb.F_PX * 1.1), MAT), OLD, MAT, now=NOW)
    assert bad["status"] == "fail" and "pixel error" in rows(bad)["Problem"]
    one = cb.make_card(cb.calibrate(fake_frames(ids=(1,)), MAT), OLD, MAT, now=NOW)
    assert one["status"] == "fail" and "sees 1 marker," in one["title"]
    for c in (bad, one):
        assert c["notes"][-1].endswith("Drives still use the calibration from 12 min ago.")


def test_card_reveals_the_bump():
    base = cb.calibrate(fake_frames(), MAT)["pose"]
    res = cb.calibrate(fake_frames(pan=TRUE["pan"] - 6.0, seed=4), MAT)
    c = rows(cb.make_card(res, OLD, MAT, saved=True, nudge={"pan": 6.0, "tilt": 0.0, "baseline": base}, now=NOW))
    assert c["Hidden bump"].startswith("6.0° right (") and "6.0° right" in c["Calibration found"]


def test_end_nudge_puts_the_calibration_from_before_back(files):
    calib, nudge = files
    base = cb.calibrate(fake_frames(), MAT)
    assert cb.do_nudge(FakeCar(), base, MM, look=lambda n: fake_frames(n=n), rng=np.random.default_rng(7))
    cb.finish(cb.calibrate(fake_frames(pan=TRUE["pan"] - 6.0), MAT), no_save=False)      # found: the bumped angles
    assert abs(car_frame.camera_mount()[0] - TRUE["pan"]) > 5
    assert cb.end_nudge()
    assert not nudge.exists() and abs(car_frame.camera_mount()[0] - TRUE["pan"]) < 0.1
    assert not cb.end_nudge()                                       # no test running: says so, changes nothing
    assert calib.exists()


def test_end_nudge_with_an_old_nudge_file_forgets_the_bumped_numbers(files):
    calib, nudge = files
    cb.write_json(calib, {"pan_left_deg": 31}), cb.write_json(nudge, {"pan": 6.0, "tilt": 0.0, "baseline": {}})
    assert cb.end_nudge() and not calib.exists() and not nudge.exists()


class FakeCamera:
    """Draws what the car would see, turned by whatever the servos were told. tilt/pan errors = TRUE minus settings."""
    def __init__(self, px):
        self.px, self.stopped = px, False

    def capture_array(self):
        aim = dict(self.px.calls)
        gray = render((0, 1, 2), TRUE["pan"] - (aim["pan"] - car_frame.PAN_SETTING),
                      TRUE["tilt"] - (aim["tilt"] - car_frame.TILT_SETTING), TRUE["roll"], TRUE["cam"])
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def stop(self):
        self.stopped = True


@pytest.fixture
def tap(files, tmp_path, monkeypatch, capsys):
    """tap("--nudge") = pressing that button on the phone: runs main() with a fake car -> (exit code, card, output)."""
    px = FakeCar()
    px.stop = lambda: px.calls.append(("stop", 0))
    monkeypatch.setitem(sys.modules, "picarx", types.SimpleNamespace(Picarx=lambda: px))
    cam = FakeCamera(px)
    monkeypatch.setattr(cb, "open_camera", lambda: cam)
    monkeypatch.setattr(cb, "FRAME_GAP_S", 0.0)
    monkeypatch.setenv("PICAR_REMOTE", "1")
    monkeypatch.setenv("PICAR_VIEW", str(tmp_path / "view"))
    monkeypatch.setattr(builtins, "input", lambda *a: pytest.fail("the phone page can't press Enter"))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["calibrate.py", "--yes", *args])
        code = cb.main()
        out = capsys.readouterr().out
        cards = [json.loads(ln[6:]) for ln in out.splitlines() if ln.startswith("@card ")]
        assert len(cards) == 1
        return code, cards[0], out
    run.px, run.cam, run.view = px, cam, tmp_path / "view"
    return run


def test_one_tap_calibrates_saves_and_shows_a_picture(tap, files):
    code, card, _ = tap()
    assert code == 0 and card["status"] == "pass" and files[0].exists() and tap.cam.stopped
    head, jpg = tap.view.read_bytes().split(b"\n", 1)
    doc = json.loads(head)
    assert doc["ids"] == [0, 1, 2] and doc["phase"] == card["title"] and jpg[:2] == b"\xff\xd8"
    assert tap.px.calls[-1] == ("stop", 0) and {c[0] for c in tap.px.calls} == {"stop", "pan", "tilt"}   # never drives


def test_bump_then_calibrate_then_end_on_the_phone(tap, files):
    calib, nudge = files
    tap()
    before = json.loads(calib.read_text())["pan_left_deg"], json.loads(calib.read_text())["tilt_down_deg"]
    code, card, out = tap("--nudge")
    n = json.loads(nudge.read_text())
    assert code == 0 and "hidden amount" in card["title"]
    assert not any(f"{abs(v):.1f}" in json.dumps(card) for v in (n["pan"], n["tilt"]) if v)               # no spoiler
    assert tap("--nudge")[1]["title"] == "The camera is already bumped"
    code, card, _ = tap()
    found = cb.nudge_rows({k: json.loads(calib.read_text())[k] for k in ("pan_left_deg", "tilt_down_deg")}, n)
    assert code == 0 and "Calibration found" in rows(card) and all(abs(f - c) < 0.3 for _, c, f, _, _ in found)
    assert tap("--end-nudge")[1]["title"] == "Bump test ended"
    after = json.loads(calib.read_text())
    assert abs(after["pan_left_deg"] - before[0]) < 0.3 and abs(after["tilt_down_deg"] - before[1]) < 0.3


def test_stop_while_measuring_saves_nothing(tap, files, monkeypatch, capsys):
    def ctrl_c():
        raise KeyboardInterrupt
    monkeypatch.setattr(tap.cam, "capture_array", ctrl_c)
    monkeypatch.setattr(sys, "argv", ["calibrate.py", "--yes"])
    assert cb.main() == 130
    assert not files[0].exists() and tap.cam.stopped and "@card" not in capsys.readouterr().out


def test_over_ssh_there_is_no_card_and_no_picture(tap, files, monkeypatch, capsys):
    monkeypatch.delenv("PICAR_REMOTE"), monkeypatch.delenv("PICAR_VIEW")
    monkeypatch.setattr(sys, "argv", ["calibrate.py", "--yes"])
    assert cb.main() == 0 and files[0].exists() and not tap.view.exists()
    assert "@card" not in capsys.readouterr().out
