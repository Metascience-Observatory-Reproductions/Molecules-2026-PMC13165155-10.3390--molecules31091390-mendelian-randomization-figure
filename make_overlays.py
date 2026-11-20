"""Overlay the generated values on Figure 7 (panels b, c, d) of the article PDF.

Left: the figure as published.  Right: the same crop with
  - a red ring around every dot that replay.py reproduces,
  - a black + at each generated value (at the dot's own position on the other axis for panel c),
  - a grey ring around every extracted dot that is not reproduced (the red 'All SNPs' dot of panel c),
  - a label on each reproduced group with its stream words and constants.
Also writes a close-up of the funnel plot (panel d), where the dots are close together.
Reads sources/<doi>.pdf, <name>.csv, axes.csv and compare.csv (run replay.py first); writes overlays/*.png.
Needs PyMuPDF, NumPy, matplotlib.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME = "Molecules-2026-PMC13165155-10.3390--molecules31091390-mendelian-randomization-figure"
PDF = HERE / "sources" / "10.3390--molecules31091390.pdf"
OUT = HERE / "overlays"
ZOOM = 6                                       # render scale: pixels per pt
CROP = fitz.Rect(172, 262, 572, 662)           # the whole of Figure 7 (panels a-d with axes and titles)
RED = "#d62728"
LABELS = {"b": "words 0-95 (stream)\nx: 0.05 + 0.30 u\ny: 0.004 z around a line",
          "c": "words 96-140: names, then -0.024 + 0.003 z",
          "d": "computed from b:\nx = y/x, y = x/se"}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    pts = list(csv.DictReader(open(HERE / f"{NAME}.csv", encoding="utf-8")))
    cmp_ = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    cal = {}                                   # (panel, axis) -> (a, b): pt = a + b * value
    ticks = {}
    for r in csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")):
        ticks.setdefault((r["panel"], r["axis"]), []).append((float(r["tick_pt"]), float(r["tick_label"])))
    for k, v in ticks.items():
        b, a = np.polyfit([t[1] for t in v], [t[0] for t in v], 1)
        cal[k] = (a, b)
    gen, ok = {}, {}                           # (panel, dot, element) -> generated value / reproduced
    for r in cmp_:
        if r["element"] in ("x", "y"):
            key = (r["panel"], r["dot"], r["element"])
            gen[key] = float(r["generated"])
            ok[key] = abs(float(r["published"]) - float(r["generated"])) <= float(r["tolerance"])

    dots = []
    for r in pts:
        p, i = r["panel"], r["dot"]
        d = {"panel": p, "dot": i, "x": float(r["x_pt"]), "y": float(r["y_pt"]), "ok": False}
        if i != "All SNPs":
            need = [(p, i, "x")] + ([(p, i, "y")] if p in "bd" else [])
            d["ok"] = all(ok.get(k, False) for k in need)
            d["gx"] = cal[(p, "x")][0] + cal[(p, "x")][1] * gen[(p, i, "x")]
            d["gy"] = cal[(p, "y")][0] + cal[(p, "y")][1] * gen[(p, i, "y")] if p in "bd" else d["y"]
        dots.append(d)
    rep = [d for d in dots if d["ok"]]
    non = [d for d in dots if not d["ok"]]
    xy = lambda ds, kx="x", ky="y": ([d[kx] for d in ds], [d[ky] for d in ds])
    worst = max(abs(float(r["published"]) - float(r["generated"])) / float(r["tolerance"]) * 0.01
                for r in cmp_ if r["element"] in ("x", "y"))

    page = fitz.open(str(PDF))[9]
    ext = [CROP.x0, CROP.x1, CROP.y1, CROP.y0]
    img = render(page, CROP)
    fig, axes = plt.subplots(1, 2, figsize=(24, 12.4), dpi=100)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(CROP.x0, CROP.x1)
        ax.set_ylim(CROP.y1, CROP.y0)
        ax.axis("off")
    axes[0].set_title("Figure 7 as published", fontsize=18)
    axes[1].set_title(f"Figure 7: {len(rep)} of {len(dots)} dots reproduced by NumPy np.random.seed(42)", fontsize=18)
    ax = axes[1]
    ax.scatter(*xy(non), s=260, facecolors="none", edgecolors="0.45", linewidths=1.6)
    ax.scatter(*xy(rep), s=260, facecolors="none", edgecolors=RED, linewidths=1.6)
    ax.scatter(*xy(rep, "gx", "gy"), s=90, marker="+", color="black", linewidths=1.4)
    box = dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.8, alpha=0.92)
    ax.text(421, 421, LABELS["b"], fontsize=9, color=RED, ha="left", va="bottom", bbox=box)
    ax.text(205, 464, LABELS["c"], fontsize=9, color=RED, ha="left", va="center", bbox=box)
    ax.text(555, 560, LABELS["d"], fontsize=9, color=RED, ha="right", va="center", bbox=box)
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, ms=14, label="published dot, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", ms=12, label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.45", ms=14, label="published dot, not reproduced")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=15, frameon=False)
    fig.text(0.5, 0.055, f"largest |published - generated| over the reproduced dots: {worst:.4f} pt of the PDF page "
             "(tolerance 0.01 pt)", ha="center", fontsize=12, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.11, wspace=0.02)
    fig.savefig(OUT / "figure_7_overlay.png")
    plt.close(fig)

    # close-up of the densest stretch of the funnel plot (panel d)
    zc = fitz.Rect(470, 553, 495, 583)
    pix = page.get_pixmap(matrix=fitz.Matrix(24, 24), clip=zc)
    zimg = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    dd = [d for d in rep if d["panel"] == "d"]
    fz, axz = plt.subplots(figsize=(4.2, 4.2 * zc.height / zc.width + 0.7), dpi=200)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(*xy(dd), s=4400, facecolors="none", edgecolors=RED, linewidths=1.2)
    axz.scatter(*xy(dd, "gx", "gy"), s=500, marker="+", color="white", linewidths=1.6)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 7d, close-up: red ring = published dot,\nwhite + = generated value (y/x and x/se)", fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_7_zoom_d.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")), f"- {len(rep)} of {len(dots)} dots reproduced")


if __name__ == "__main__":
    main()
