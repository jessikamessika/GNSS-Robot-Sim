"""Make printable markers: one PNG per ID, with a white border and a label.
Usage:  python demo/make_markers.py          (IDs 0-7)
"""
from pathlib import Path
import cv2
from markers import DICT

OUT = Path(__file__).parent / "markers"
OUT.mkdir(exist_ok=True)

for marker_id in range(8):
    img = cv2.aruco.generateImageMarker(DICT, marker_id, 600)
    img = cv2.copyMakeBorder(img, 100, 160, 100, 100, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, f"ID {marker_id}", (310, 815), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 4)
    cv2.imwrite(str(OUT / f"marker_{marker_id}.png"), img)
print(f"Wrote 8 markers to {OUT}")
