"""Read the plotted points, bars and fitted lines of Figure 7 (b, c, d) out of the article PDF.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--molecules31091390.pdf (open access, not redistributed with this repository).
Writes the files every other script of this repository reads:

  <name>.csv   one row per plotted point: panel, dot number (drawing order), PDF coordinates (pt),
               the value read off the axes, and the ends of its horizontal / vertical bar
  axes.csv     the tick marks used to calibrate each axis (PDF coordinate and tick label)
  lines.csv    the three fitted lines drawn in panel b (IVW, MR-Egger, weighted median)

How it works. The figure is vector graphics (matplotlib): every dot is a filled circle (eight Bezier
curves) whose centre is the centre of its bounding box, and every bar is a straight line.
Each axis is calibrated from its tick marks: value = a + b * coordinate, fitted by least squares
over the ticks (the largest tick residual is printed). Panel a (forest plot) is not read here.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--molecules31091390.pdf"
NAME = "Molecules-2026-PMC13165155-10.3390--molecules31091390-mendelian-randomization-figure"
OUT = HERE / f"{NAME}.csv"
AXES = HERE / "axes.csv"
LINES = HERE / "lines.csv"
PAGE = 10

# panel -> crop box (x0, y0, x1, y1) in PDF points containing the plot, its ticks and labels
PANELS = {
    "b": (400, 270, 565, 445),   # SPP1 - MR scatter plot
    "c": (150, 480, 350, 650),   # SPP1 - leave-one-out
    "d": (385, 480, 565, 650),   # SPP1 - funnel plot
}
INK = (0.0, 0.0, 0.0)


def inside(r, box, pad=0.0):
    return box[0] - pad <= r.x0 and r.x1 <= box[2] + pad and box[1] - pad <= r.y0 and r.y1 <= box[3] + pad


def drawings(page):
    return [d for d in page.get_drawings(extended=True) if d.get("type") not in ("clip", "group")]


def spines(ds, box):
    """Bottom and left axis lines: the long black strokes of the panel."""
    bottom = left = None
    for d in ds:
        r = d["rect"]
        if d["type"] == "s" and len(d["items"]) == 1 and d["items"][0][0] == "l" and inside(r, box) \
                and tuple(round(v, 2) for v in (d.get("color") or ())) == INK:
            if r.height == 0 and r.width > 60:
                bottom = r.y0 if bottom is None else max(bottom, r.y0)
            if r.width == 0 and r.height > 60:
                left = r.x0 if left is None else min(left, r.x0)
    return bottom, left


def calibrate(page, ds, box):
    """Tick marks and labels of one panel -> {'x': (a, b, ticks), 'y': ...}; value = a + b * pt."""
    bottom, left = spines(ds, box)
    words = page.get_text("words")
    xt, yt = [], []
    for d in ds:
        r = d["rect"]
        if d["type"] != "s" or len(d["items"]) != 1 or d["items"][0][0] != "l" or not inside(r, box):
            continue
        if tuple(round(v, 2) for v in (d.get("color") or ())) != INK or not (2.5 < max(r.width, r.height) < 3.0):
            continue
        if r.width == 0 and r.y0 >= bottom - 0.01:                      # x tick below the bottom axis
            lab = [w for w in words if abs((w[0] + w[2]) / 2 - r.x0) < 2.5 and 0 < w[1] - r.y1 < 6]
            if lab:
                xt.append((r.x0, lab[0][4]))
        if r.height == 0 and r.x1 <= left + 0.01:                       # y tick left of the left axis
            lab = [w for w in words if abs((w[1] + w[3]) / 2 - r.y0) < 2.5 and 0 < r.x0 - w[2] < 6]
            if lab:
                yt.append((r.y0, lab[0][4]))
    out = {}
    num = re.compile(r"^[\u2212-]?\d+(\.\d+)?$")
    for axis, ticks in (("x", xt), ("y", yt)):
        ticks = [t for t in ticks if num.match(t[1])]     # panel c's y axis carries SNP names, not numbers
        if len(ticks) >= 3:
            pt = np.array([t[0] for t in ticks])
            val = np.array([float(t[1].replace("−", "-")) for t in ticks])
            b, a = np.polyfit(pt, val, 1)
            out[axis] = (a, b, list(zip(pt, [t[1].replace("−", "-") for t in ticks])),
                         float(np.abs(a + b * pt - val).max()))
    return out


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    ds = drawings(page)
    words = page.get_text("words")
    rows, axes_rows = [], []
    for panel, box in PANELS.items():
        cal = calibrate(page, ds, box)
        for axis, (a, b, ticks, resid) in cal.items():
            print(f"panel {panel} {axis} axis: {len(ticks)} ticks, value = {a:.6f} + {b:.8f} * pt, "
                  f"largest tick residual {resid:.2e}")
            for pt, lab in ticks:
                axes_rows.append({"panel": panel, "axis": axis, "tick_pt": f"{pt:.4f}", "tick_label": lab})
        vx = (lambda pt: cal["x"][0] + cal["x"][1] * pt) if "x" in cal else None
        vy = (lambda pt: cal["y"][0] + cal["y"][1] * pt) if "y" in cal else None
        dots, hbars, vbars = [], [], []
        for order, d in enumerate(ds):
            r, ops = d["rect"], "".join(it[0] for it in d["items"])
            if not inside(r, box):
                continue
            if ops == "c" * 8 and d["type"] in ("fs", "f") and 2.5 < r.width < 5 and abs(r.width - r.height) < 0.05:
                dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2, "w": r.width,
                             "fill": tuple(round(float(v), 2) for v in d["fill"])})
            elif d["type"] == "s" and ops == "l" and abs(d.get("width", 0) - (0.364 if panel != "c" else 0.727)) < 0.01 \
                    and tuple(round(v, 2) for v in d["color"]) == (0.17, 0.24, 0.31):
                if r.height == 0 and r.width > 5:
                    hbars.append(r)
                elif r.width == 0 and r.height > 5:
                    vbars.append(r)
        dots.sort(key=lambda d: d["order"])
        n_main = 0
        for d in dots:
            red = d["fill"][0] > 0.8                                   # the red 'All SNPs' dot of panel c
            row = {"panel": panel, "dot": "All SNPs" if red else n_main + 1, "snp": "",
                   "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}",
                   "x_value": f"{vx(d['x']):.7f}" if vx else "", "y_value": f"{vy(d['y']):.7f}" if vy else "",
                   "xbar_lo": "", "xbar_hi": "", "ybar_lo": "", "ybar_hi": ""}
            if not red:
                n_main += 1
            if panel == "c":
                lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - d["y"]) < 2 and w[2] < d["x"] and w[0] > 150]
                row["snp"] = "All SNPs" if red else (lab[0] if lab else "")
            if red:
                row["dot"] = "All SNPs"
            for r in hbars:
                if abs(r.y0 - d["y"]) < 0.01 and abs((r.x0 + r.x1) / 2 - d["x"]) < 0.01:
                    row["xbar_lo"], row["xbar_hi"] = f"{vx(r.x0):.7f}", f"{vx(r.x1):.7f}"
            for r in vbars:
                if abs(r.x0 - d["x"]) < 0.01 and abs((r.y0 + r.y1) / 2 - d["y"]) < 0.01:
                    row["ybar_lo"], row["ybar_hi"] = f"{vy(r.y1):.7f}", f"{vy(r.y0):.7f}"
            if red:   # the red All-SNPs line is drawn with a different colour: take the line that spans the dot
                for dd in ds:
                    rr = dd["rect"]
                    if dd["type"] == "s" and "".join(i[0] for i in dd["items"]) == "l" and rr.height == 0 \
                            and abs(rr.y0 - d["y"]) < 0.01 and rr.width > 5:
                        row["xbar_lo"], row["xbar_hi"] = f"{vx(rr.x0):.7f}", f"{vx(rr.x1):.7f}"
            rows.append(row)
        print(f"panel {panel}: {n_main} dots" + (" + the red 'All SNPs' dot" if panel == "c" else ""))

    # panel b: the three fitted lines (value at x = 0 and x = 0.4, read off the axes)
    cal = calibrate(page, ds, PANELS["b"])
    lines = []
    for d in ds:
        r = d["rect"]
        ops = "".join(it[0] for it in d["items"])
        if d["type"] == "s" and set(ops) == {"l"} and len(ops) > 5 and inside(r, PANELS["b"]) and d.get("color"):
            pts = [(it[1].x, it[1].y) for it in d["items"]] + [(d["items"][-1][2].x, d["items"][-1][2].y)]
            col = tuple(round(v, 2) for v in d["color"])
            name = {(0.91, 0.3, 0.23): "IVW", (0.2, 0.6, 0.86): "MR-Egger", (0.18, 0.8, 0.44): "Weighted median"}.get(col)
            if name:
                x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
                vx = cal["x"][0] + cal["x"][1] * x
                vy = cal["y"][0] + cal["y"][1] * y
                slope, icpt = np.polyfit(vx, vy, 1)
                lines.append({"panel": "b", "line": name, "x_start": f"{vx[0]:.5f}", "y_start": f"{vy[0]:.6f}",
                              "x_end": f"{vx[-1]:.5f}", "y_end": f"{vy[-1]:.6f}",
                              "slope": f"{slope:.6f}", "intercept": f"{icpt:.6f}"})
    # panels c and d: the red vertical reference line (long red stroke at constant x), read off the x axis
    for panel in ("c", "d"):
        c2 = calibrate(page, ds, PANELS[panel])["x"]
        for d in ds:
            r = d["rect"]
            if d["type"] == "s" and "".join(i[0] for i in d["items"]) == "l" and r.width == 0 and r.height > 100 \
                    and inside(r, PANELS[panel]) and d.get("color") and d["color"][0] > 0.8:
                v = c2[0] + c2[1] * r.x0
                lines.append({"panel": panel, "line": "IVW estimate (vertical line)", "x_start": f"{v:.5f}",
                              "y_start": "", "x_end": f"{v:.5f}", "y_end": "", "slope": "", "intercept": ""})
    for path, data in ((OUT, rows), (AXES, axes_rows), (LINES, lines)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"wrote {OUT.name} ({len(rows)} rows), {AXES.name} ({len(axes_rows)} ticks), {LINES.name} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
