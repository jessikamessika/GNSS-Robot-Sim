"""Turn the LOCO warehouse photos into the folder layout the training tool expects. Runs on the Mac.

  uv run --no-project vision/prepare_loco.py ~/vision-data/loco ~/vision-data/loco-yolo

LOCO (public domain, github.com/tum-fml/loco): warehouse photos with boxes drawn around five kinds of object.
We keep the classes in targets.py. Photos with none of them stay in as "nothing here" examples.

The test photos come from a different warehouse than the training photos (subset 4). Neighbouring frames
look almost the same, so mixing them would make the score look better than it is. Same idea as checking a
survey against control points that weren't used in the adjustment.
"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from targets import CLASSES  # noqa: E402

TEST_SUBSET = "subset-4"


def yolo_line(cls, bbox, w, h):
    """LOCO box (left, top, width, height in pixels) -> 'class centre_x centre_y width height' as 0-1 fractions.
    Boxes are clipped to the photo. Returns None if nothing is left."""
    left, top = max(bbox[0], 0), max(bbox[1], 0)
    right, bottom = min(bbox[0] + bbox[2], w), min(bbox[1] + bbox[3], h)
    if right - left < 1 or bottom - top < 1:
        return None
    return (f"{cls} {(left + right) / 2 / w:.6f} {(top + bottom) / 2 / h:.6f} "
            f"{(right - left) / w:.6f} {(bottom - top) / h:.6f}")


def convert(src, dst):
    src, dst = Path(src).expanduser(), Path(dst).expanduser()
    found = sorted(src.rglob("loco-all-v1.json"))
    if not found:
        sys.exit(f"no loco-all-v1.json under {src}")
    loco = json.loads(found[0].read_text())

    cls_of = {c["id"]: CLASSES.index(c["name"]) for c in loco["categories"] if c["name"] in CLASSES}
    if len(cls_of) != len(CLASSES):
        sys.exit(f"LOCO has no photos for: {set(CLASSES) - {c['name'] for c in loco['categories']}}")

    # A photo is listed as /dataset/subset-4/.../x.jpg. Find it wherever the download put that folder.
    on_disk = {}
    for p in src.rglob("*.jpg"):
        parts = p.parts
        at = [i for i, s in enumerate(parts) if s.startswith("subset-")]
        if at:
            on_disk["/".join(parts[at[0]:])] = p.resolve()

    boxes = {}
    for a in loco["annotations"]:
        if a["category_id"] in cls_of:
            boxes.setdefault(a["image_id"], []).append((cls_of[a["category_id"]], a["bbox"]))

    for d in ("images", "labels"):
        shutil.rmtree(dst / d, ignore_errors=True)
        for split in ("train", "val"):
            (dst / d / split).mkdir(parents=True)

    photos, objects, missing = Counter(), Counter(), 0
    for im in loco["images"]:
        key = im["path"].split("/dataset/", 1)[-1]
        photo = on_disk.get(key)
        if photo is None:
            missing += 1
            continue
        split = "val" if key.startswith(TEST_SUBSET + "/") else "train"
        name = key.replace("/", "_")
        (dst / "images" / split / name).symlink_to(photo)
        lines = []
        for cls, bbox in boxes.get(im["id"], []):
            line = yolo_line(cls, bbox, im["width"], im["height"])
            if line:
                lines.append(line)
                objects[split, CLASSES[cls]] += 1
        (dst / "labels" / split / name).with_suffix(".txt").write_text("\n".join(lines))
        photos[split] += 1

    if not photos["train"] or not photos["val"]:
        sys.exit(f"found {photos['train']} training and {photos['val']} test photos. Is the whole download unpacked?")
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    (dst / "data.yaml").write_text(f"path: {dst.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}")

    for split, label in (("train", "training"), ("val", f"test ({TEST_SUBSET})")):
        print(f"{label}: {photos[split]} photos, " + ", ".join(f"{objects[split, n]} {n}s" for n in CLASSES))
    if missing:
        print(f"WARNING: {missing} photos in the list weren't found on disk")
    print("ready:", dst / "data.yaml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("loco", help="folder with the unpacked LOCO download")
    ap.add_argument("out", help="new folder to create")
    a = ap.parse_args()
    convert(a.loco, a.out)
