"""Generate the A4 calibration sheet PDF. Landscape, print at 100 %, bottom edge towards the robot base."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageFont          # noqa: E402

from gso101.table import BOARD, BOARD_LEFT_MM, BOARD_TOP_MM, PAGE_MM, SQUARE_MM, SQUARES          # noqa: E402

DPI = 600


def mm(v):
    return int(round(v / 25.4 * DPI))


def font(size_mm):
    return ImageFont.load_default(size=mm(size_mm))          # the font shipped inside Pillow, so this runs on any machine


def main(out="docs/calibration_board_A4.pdf"):
    page = Image.new("L", (mm(PAGE_MM[0]), mm(PAGE_MM[1])), 255)
    w, h = SQUARES[0] * SQUARE_MM, SQUARES[1] * SQUARE_MM
    page.paste(Image.fromarray(BOARD.generateImage((mm(w), mm(h)), marginSize=0)), (mm(BOARD_LEFT_MM), mm(BOARD_TOP_MM)))
    d = ImageDraw.Draw(page)
    y = BOARD_TOP_MM + h
    cx = PAGE_MM[0] / 2
    d.line([mm(cx), mm(y + 1.5), mm(cx), mm(PAGE_MM[1])], fill=0, width=mm(0.4))
    d.polygon([(mm(cx), mm(PAGE_MM[1] - 0.5)), (mm(cx - 2.2), mm(PAGE_MM[1] - 5)), (mm(cx + 2.2), mm(PAGE_MM[1] - 5))], fill=0)
    d.text((mm(BOARD_LEFT_MM), mm(y + 3.2)), "This edge faces the robot base. Keep the sheet flat.", font=font(4.2), fill=0)
    x0, y0 = 180.0, y + 6.0
    d.line([mm(x0), mm(y0), mm(x0 + 100), mm(y0)], fill=0, width=mm(0.35))
    for k in range(11):
        d.line([mm(x0 + 10 * k), mm(y0 - (2.4 if k % 5 == 0 else 1.4)), mm(x0 + 10 * k), mm(y0)], fill=0, width=mm(0.3))
    d.text((mm(x0), mm(y0 + 0.9)), 'Must be exactly 100 mm; print at "actual size"', font=font(3.1), fill=0)
    path = Path(__file__).resolve().parents[1] / out
    path.parent.mkdir(exist_ok=True)
    page.save(path, resolution=DPI)
    page.resize((page.width // 4, page.height // 4), Image.LANCZOS).save(path.with_suffix(".png"))
    print("written to", path)


if __name__ == "__main__":
    main()
