# Pallet spotter (forklift-ready)

The car looks through its camera, finds pallets and says how sure it is. Forklifts are the second class: the model learns them now, and the car ignores them until you switch them on.

**Status, Dec 31 2026:** pallet model trained (`models/pallet`, results in section 2). Tested on a computer with saved pictures and a stand-in camera. **Not yet run on the Pi.**

| File | What it does |
|---|---|
| `targets.py` | What to look for. **The only file to change to switch on forklifts** |
| `spotter.py` | One picture in, list of objects with confidence and box out |
| `spot.py` | Parked-car check: what it sees, and how long each look takes. Never touches the motors |
| `prepare_loco.py` | Mac: gets the warehouse photos ready for training |
| `train.py` | Mac: trains, scores on a warehouse it never saw, saves the version the Pi runs |
| `models/yolo26n` | Off-the-shelf model (80 everyday objects, no pallets). For the speed test |

## 1. Speed test on the Pi (car parked, camera loose is fine)

Mac, copy the folder over:
```bash
cd ~/Projects/GNSS-Robot-Sim && scp -r vision jessikamessika@picarx.local:~/GNSS-Robot-Sim/
```
Pi, paste all at once. The first line puts the model runner in its own folder, so it can't disturb the camera's libraries:
```bash
python3 -m pip install --no-deps --target ~/vision-libs ncnn
cd ~/GNSS-Robot-Sim && python3 vision/spot.py
python3 vision/spot.py --threads 2
```
Stand or sit in view, or put a bottle, cup or chair in front. It should name them.
- **Good:** typical look under about 150 ms.
- **Why run it twice:** the drive code needs processor time too. The second run shows the speed if vision only gets 2 of the 4 cores.

## 2. Train on warehouse photos (Mac, overnight)

LOCO dataset, public domain: https://github.com/tum-fml/loco
```bash
cd ~/Projects/GNSS-Robot-Sim
uv run --no-project vision/prepare_loco.py ~/vision-data/loco ~/vision-data/loco-yolo
uv run vision/train.py ~/vision-data/loco-yolo/data.yaml --quick
caffeinate -i uv run vision/train.py ~/vision-data/loco-yolo/data.yaml
```
Expect 3,895 training and 1,202 test photos. The result lands in `vision/models/pallet`.

The download (`dataset.zip`, 770 MB, from the "here" link under Data on the LOCO page) has the photos but not the box list. Save `rgb/loco-all-v1.json` from the LOCO GitHub repo into `~/vision-data/loco` as well.

**First run, Dec 31 2026** (M5 MacBook Air, about 3.9 min per pass): stopped early after 23 passes, best at pass 15, 1.5 hours in all. On the test warehouse:
```
  pallet    finds 49% of them, right 70% of the time (AP50 0.57)
  forklift  finds 30% of them, right 35% of the time (AP50 0.23)
```
Forklifts are weak: only 479 in the training photos, against 81,423 pallets.

Try it on your own photos:
```bash
uv run --with ncnn --with opencv-python-headless --with numpy --no-project vision/spot.py --model models/pallet --images ~/vision-data/my-photos
```

## 3. Next steps (not built)
1. Add your own low-angle photos if the model misses the mini pallet.
2. Stop the car for a pallet seen in several pictures in a row.
3. Put the pallet on the car's map and flag it as new. Needs the camera fixed in place and calibrated.
4. Forklifts: test on photos, set `enabled=True` in `targets.py`, and give them a longer stopping distance.

## Before you push this to GitHub
The YOLO tool and its models are [AGPL-3.0](https://www.ultralytics.com/license): anyone sharing software built on them has to share the source under the same terms. Fine for a public portfolio repo, but decide on it first.
