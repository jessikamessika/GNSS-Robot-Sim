# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["ultralytics==8.4.268", "ncnn==1.0.20261020", "pnnx"]
# ///
"""Teach the off-the-shelf model our classes, test it, and save the version the Pi runs. Runs on the Mac.

  uv run vision/train.py ~/vision-data/loco-yolo/data.yaml --quick      about 2% of the photos, to time it
  uv run vision/train.py ~/vision-data/loco-yolo/data.yaml              the real run (overnight)
  uv run vision/train.py ~/vision-data/loco-yolo/data.yaml --resume     carry on after an interruption

uv installs the tools in their own space, so the repo's own Python setup isn't touched.

This is "transfer learning": the model already knows edges, wood, boxes and floors from about 118,000 everyday
photos. We only teach it the new classes, which needs far fewer photos than starting from nothing.
"""
import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from targets import CLASSES  # noqa: E402


def main():
    import torch
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="data.yaml from prepare_loco.py")
    ap.add_argument("--epochs", type=int, default=30, help="passes over all the photos. Stops early if it stops improving")
    ap.add_argument("--batch", type=int, default=16, help="photos per step. Lower it if memory runs out")
    ap.add_argument("--quick", action="store_true", help="timing check only, not a usable model")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    runs = HERE / "runs"
    name = "quick" if args.quick else "pallet"
    last = runs / name / "weights" / "last.pt"
    device = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else "cpu")
    print("training on:", {"mps": "the Mac's graphics chip", "cpu": "the processor (slow)"}.get(device, "an NVIDIA GPU"))

    if args.resume:
        if not last.exists():
            sys.exit(f"nothing to resume: {last} doesn't exist")
        YOLO(last).train(resume=True)
    else:
        YOLO(HERE / "yolo26n.pt").train(          # downloads itself the first time
            data=str(Path(args.data).expanduser()), imgsz=640, batch=args.batch, device=device,
            epochs=1 if args.quick else args.epochs, patience=8, fraction=0.02 if args.quick else 1.0,
            project=str(runs), name=name, exist_ok=True)

    best = YOLO(last.with_name("best.pt"))
    if list(best.names.values()) != CLASSES:
        sys.exit(f"class order {list(best.names.values())} doesn't match targets.py {CLASSES}")

    # Score on the test warehouse, which the model never trained on.
    m = best.val(data=str(Path(args.data).expanduser()), device=device, verbose=False, plots=False)
    print("\nOn the test warehouse:")
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, _ = m.box.class_result(i)
        print(f"  {CLASSES[c]:9s} finds {r:.0%} of them, right {p:.0%} of the time (AP50 {ap50:.2f})")

    out = HERE / "models" / name
    made = Path(best.export(format="ncnn", imgsz=(480, 640), quantize=16, device="cpu"))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f in ("metadata.yaml", "model.ncnn.param", "model.ncnn.bin"):
        shutil.copy(made / f, out / f)
    print("saved for the Pi:", out)


if __name__ == "__main__":
    main()
