"""Crop a PDF figure to its ink, measured on a rendering.

pdfcrop trims to what Ghostscript counts as marks, and a white axes face or a
white figure patch counts, so the empty band of an axes box survives it and
LaTeX leaves that band above the caption. Rendering the page and finding the
rows and columns that hold ink is exact.

    python cropink.py file.pdf [file2.pdf ...]
"""
import subprocess, sys, tempfile, os
import numpy as np
from PIL import Image

DPI = 300
MARGIN_PT = 1.0

def crop(pdf):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-png", "-r", str(DPI), "-singlefile", pdf,
                        os.path.join(d, "p")], check=True)
        a = np.array(Image.open(os.path.join(d, "p.png")).convert("L"))
    h, w = a.shape
    ink = a < 250
    rows = np.where(ink.any(1))[0]; cols = np.where(ink.any(0))[0]
    pt = 72.0 / DPI
    llx = max(0.0, cols[0] * pt - MARGIN_PT); urx = min(w * pt, (cols[-1] + 1) * pt + MARGIN_PT)
    top = max(0.0, rows[0] * pt - MARGIN_PT); bottom = min(h * pt, (rows[-1] + 1) * pt + MARGIN_PT)
    lly = h * pt - bottom; ury = h * pt - top
    subprocess.run(["pdfcrop", "--bbox", f"{llx:.2f} {lly:.2f} {urx:.2f} {ury:.2f}", pdf, pdf],
                   capture_output=True, check=True)
    print(f"{os.path.basename(pdf)}: ink box {urx-llx:.0f} x {ury-lly:.0f} pt")

if __name__ == "__main__":
    for f in sys.argv[1:]:
        crop(f)
