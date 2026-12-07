"""Print-ready PDF: markers 0-7, four per US Letter page, every black square the SAME size.
Usage:  python demo/make_marker_sheet.py      (needs: uv pip install pillow)
Print at 100% / "Actual size" (NOT "fit to page"), then measure a square with a ruler anyway.
"""
from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont
from markers import DICT

DPI = 300
SIDE_CM = 7.0                                    # black square side
side = round(SIDE_CM / 2.54 * DPI / 6) * 6       # multiple of 6 cells (4x4 data + black border)
cell = side // 6
W, H = int(8.5 * DPI), int(11 * DPI)
OUT = Path(__file__).parent / "markers"
OUT.mkdir(exist_ok=True)

try:
    font = ImageFont.truetype("Arial.ttf", 60)
except OSError:
    font = ImageFont.load_default(size=60)

pages = []
for p in range(2):
    page = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(page)
    for k in range(4):
        mid = p * 4 + k
        m = cell * 3 // 2                        # white quiet zone (detector needs >= 1 cell)
        bw, bh = side + 2 * m, side + 2 * m + 180  # cut box incl. label strip
        qx, qy = (k % 2) * W // 2, (k // 2) * H // 2
        bx, by = qx + (W // 2 - bw) // 2, qy + (H // 2 - bh) // 2
        x0, y0 = bx + m, by + m
        page.paste(Image.fromarray(cv2.aruco.generateImageMarker(DICT, mid, side)), (x0, y0))
        d.text((x0 + side // 2, y0 + side + m), f"ID {mid}", fill=0, font=font, anchor="mt")
        d.rectangle([bx, by, bx + bw, by + bh], outline=190, width=3)   # light-grey cut line
    d.text((W // 2, H - 20), f"Print at 100% (Actual size). Black square = {side / DPI * 2.54:.2f} cm; measure it anyway.",
           fill=120, font=ImageFont.load_default(size=36), anchor="ms")
    pages.append(page)

pdf = OUT / "marker_sheet.pdf"
pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=DPI)
print(f"Wrote {pdf}  (square {side / DPI * 2.54:.2f} cm, 2 pages)")
