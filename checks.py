"""Consistency checks on the plotted values of Figure 7 b, c, d. Most need no generator; each prints a numbered
observation. Reads <name>.csv and lines.csv (extract_figure_points.py) and, for check 9, the article PDF."""
import csv
from math import erfc, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
NAME = "Molecules-2026-PMC13165155-10.3390--molecules31091390-mendelian-randomization-figure"
rows = list(csv.DictReader(open(HERE / f"{NAME}.csv", encoding="utf-8")))
lines = {(r["panel"], r["line"]): r for r in csv.DictReader(open(HERE / "lines.csv"))}
f = lambda r, k: float(r[k])
B = [r for r in rows if r["panel"] == "b"]
C = [r for r in rows if r["panel"] == "c" and r["dot"] != "All SNPs"]
Ca = [r for r in rows if r["panel"] == "c" and r["dot"] == "All SNPs"][0]
D = [r for r in rows if r["panel"] == "d"]
bx = np.array([f(r, "x_value") for r in B]); by = np.array([f(r, "y_value") for r in B])
se = np.array([(f(r, "ybar_hi") - f(r, "ybar_lo")) / 2 for r in B])
cv = np.array([f(r, "x_value") for r in C])
ratio = by / bx
print("Observations on Figure 7 of the article (values read from the PDF; Table 2 values quoted from the article)\n")

print(f"1. Dots per panel: b {len(B)}, c {len(C)} (plus the red 'All SNPs' dot), d {len(D)}. Table 2 lists N SNPs = 12 for SPP1.")

lo, hi = f(Ca, "xbar_lo"), f(Ca, "xbar_hi")
sei = (hi - lo) / (2 * 1.96)
p = erfc(abs(f(Ca, "x_value")) / sei / sqrt(2))
p_table = erfc(0.024 / ((-0.010 + 0.038) / (2 * 1.96)) / sqrt(2))
print(f"2. Panel c 'All SNPs': {f(Ca, 'x_value'):.4f} ({lo:.4f} to {hi:.4f}). Table 2, SPP1: IVW -0.024 (-0.038, -0.010), "
      f"p = 7.8e-4 (the p implied by the rounded Table 2 interval is {p_table:.1e}; by the drawn interval {p:.1e}). "
      "The dot and its interval are not reproduced by any draw: they equal the Table 2 values.")

print(f"3. Panel c leave-one-out dots: mean {cv.mean():.4f}, SD {cv.std(ddof=1):.4f}, range {cv.min():.4f} to {cv.max():.4f}; "
      f"{sum(f(r, 'xbar_hi') < 0 for r in C)} of 12 intervals lie entirely below zero.")

w = (bx / se) ** 2
ivw = (w * ratio).sum() / w.sum()
print(f"4. IVW estimate recomputed from the plotted dots of panel b (weights (x/se_y)^2): {ivw:.4f} "
      f"(SE {1 / np.sqrt(w.sum()):.4f}); the red line of panel b has slope {f(lines[('b', 'IVW')], 'slope'):.4f}. "
      f"Table 2 and panel c give -0.024: the factor between them is {ivw / -0.024:.1f}.")

loo = np.array([(w[np.arange(12) != i] * ratio[np.arange(12) != i]).sum() / w[np.arange(12) != i].sum() for i in range(12)])
print(f"5. Leave-one-out IVW estimates recomputed from panel b: {loo.min():.4f} to {loo.max():.4f}; the dots of panel c "
      f"lie between {cv.min():.4f} and {cv.max():.4f}, so the two ranges do not overlap.")

dx = np.array([f(r, "x_value") for r in D])
ref = f(lines[("d", "IVW estimate (vertical line)")], "x_start")
print(f"6. Funnel plot (panel d): ratio estimates {dx.min():.4f} to {dx.max():.4f}; the red 'IVW estimate' line is at {ref:.4f}; "
      f"{int((dx < ref).sum())} of 12 dots lie to the left of it. x axis spans -4 to 4.")

Q = (w * (ratio - ivw) ** 2).sum()
print(f"7. Cochran's Q from the plotted dots of panel b: Q = {Q:.1f}, 11 df, p = {chi2.sf(Q, 11):.3f} "
      "(text: 'no significant heterogeneity for SPP1').")

s_ivw = f(lines[("b", "IVW")], "slope")
print(f"8. Fitted lines of panel b: MR-Egger slope / IVW slope = {f(lines[('b', 'MR-Egger')], 'slope') / s_ivw:.4f}, intercept "
      f"{f(lines[('b', 'MR-Egger')], 'intercept'):.4f}; weighted-median slope / IVW slope = "
      f"{f(lines[('b', 'Weighted median')], 'slope') / s_ivw:.4f}: round multiples of the IVW line's slope.")

# 9. Every other marker family of >= 6 filled circles in the PDF against NumPy seed-42 streams
try:
    import fitz
    from collections import defaultdict
    from numpy.lib.stride_tricks import sliding_window_view as sw
    doc = fitz.open(str(HERE / "sources" / "10.3390--molecules31091390.pdf"))
    src = {}
    for s in range(4):
        for kind in ("u", "z"):
            rs = np.random.RandomState(42); rs._bit_generator.random_raw(s)
            src[(kind, s)] = rs.random_sample(1500) if kind == "u" else rs.standard_normal(1500)
    fams = []
    for pno, page in enumerate(doc, 1):
        g = defaultdict(list)
        for d in page.get_drawings(extended=True):
            if d.get("type") in ("clip", "group"):
                continue
            r, ops = d["rect"], "".join(i[0] for i in d["items"])
            if d["type"] in ("fs", "f") and ops in ("c" * 4, "c" * 8) and 1 < r.width < 8 and abs(r.width - r.height) < 0.1:
                g[(round(r.width, 1), tuple(round(v, 2) for v in d["fill"]))].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        fams += [(pno, k, np.array(v)) for k, v in g.items() if len(v) >= 6]
    hits = []
    for pno, k, v in fams:
        for ax in (0, 1):
            t = v[:, ax]
            if t.std() < 1e-9:
                continue
            tc = (t - t.mean()) / t.std()
            for sk, arr in src.items():
                W = sw(arr, len(t))
                c = np.abs(((W - W.mean(1, keepdims=True)) / (W.std(1, keepdims=True) + 1e-300)) @ tc) / len(t)
                if c.max() > 0.9999:
                    hits.append((pno, len(t), "xy"[ax], sk, int(c.argmax())))
    print(f"9. {len(fams)} marker families of 6 or more dots in the PDF (pages {sorted({p for p, _, _ in fams})}); "
          f"those matching a seed-42 stream window of NumPy's legacy generator: {hits}. "
          "(Page 10: Figure 7b x axis, 12 values, and Figure 7c x axis.)")
except ImportError:
    print("9. (skipped: PyMuPDF not installed)")
