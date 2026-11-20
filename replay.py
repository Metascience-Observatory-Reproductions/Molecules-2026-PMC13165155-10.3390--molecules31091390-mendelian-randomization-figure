"""Regenerate the points of Figure 7 b, c and d from a seeded NumPy generator and compare them with the
values read out of the article PDF (extract_figure_points.py wrote them to the points CSV).

NumPy only (no rngdetect).  The generating program is `generate()`: it is the same code as the program
shown in README.md.  The comparison reads <name>.csv and axes.csv, writes compare.csv
(published, generated, diff, tolerance) and exits non-zero unless every cell is reproduced.

Tolerance: 0.01 pt of the PDF page, converted to axis units with the axis calibration of axes.csv
(the PDF stores coordinates to about 0.0001 pt).
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAME = "Molecules-2026-PMC13165155-10.3390--molecules31091390-mendelian-randomization-figure"
TOL_PT = 0.01


def generate():
    np.random.seed(42)
    n = 12                                                       # SNP instruments of SPP1 (Table 2: N SNPs = 12)
    g = {}
    # Figure 7b: MR scatter plot (stream words 0-95)
    g["bx"] = np.random.uniform(0.05, 0.35, n)                   # words 0-23: x of each dot
    g["by"] = -0.024 / g["bx"].mean() * g["bx"] + np.random.normal(0, 0.004, n)   # words 24-47: y of each dot
    g["bx_bar"] = np.random.uniform(0.01, 0.03, n)               # words 48-71: half-length of the horizontal bar
    g["by_bar"] = np.random.uniform(0.002, 0.006, n)             # words 72-95: half-length of the vertical bar
    # Figure 7c: leave-one-out plot
    g["rs"] = ["rs%d" % v for v in np.random.randint(100000, 999999, n)]   # words 96-112: SNP names (17 words)
    g["loo"] = np.random.normal(-0.024, 0.003, n)                # words 113-140: x of each dot
    g["loo_se"] = np.random.uniform(0.005, 0.009, n)             # words 141-164: bars = dot +/- 1.96 se
    # Figure 7d: funnel plot, computed from the Figure 7b values
    g["wald"] = g["by"] / g["bx"]                                # x: ratio estimate of each SNP
    g["precision"] = g["bx"] / g["by_bar"]                       # y: 1 / SE of the ratio estimate
    g["ivw_slope"] = np.polyfit(g["bx"], g["by"], 1)[0]          # slope of the red line of Figure 7b
    return g


def main():
    g = generate()
    pts = list(csv.DictReader(open(HERE / f"{NAME}.csv", encoding="utf-8")))
    ticks = {}
    for r in csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")):
        ticks.setdefault((r["panel"], r["axis"]), []).append((float(r["tick_pt"]), float(r["tick_label"])))
    unit = {k: abs(np.polyfit([t[0] for t in v], [t[1] for t in v], 1)[0]) for k, v in ticks.items()}   # axis units per pt
    lines = {r["line"]: float(r["slope"]) for r in csv.DictReader(open(HERE / "lines.csv")) if r["slope"]}

    out = []

    def add(panel, element, dot, snp, published, generated, axis):
        tol = TOL_PT * unit[(panel, axis)]
        d = published - generated
        out.append({"panel": panel, "element": element, "dot": dot, "snp": snp,
                    "published": repr(published), "generated": repr(float(generated)),
                    "diff": "0" if d == 0 else f"{d:.2e}", "tolerance": f"{tol:.2e}"})

    for r in pts:
        p, i = r["panel"], r["dot"]
        if i == "All SNPs":
            continue                                             # fixed constants in the plot code, no draw
        k = int(i) - 1
        if p == "b":
            x, y = g["bx"][k], g["by"][k]
            add(p, "x", i, "", float(r["x_value"]), x, "x")
            add(p, "y", i, "", float(r["y_value"]), y, "y")
            add(p, "x bar start", i, "", float(r["xbar_lo"]), x - g["bx_bar"][k], "x")
            add(p, "x bar end", i, "", float(r["xbar_hi"]), x + g["bx_bar"][k], "x")
            add(p, "y bar start", i, "", float(r["ybar_lo"]), y - g["by_bar"][k], "y")
            add(p, "y bar end", i, "", float(r["ybar_hi"]), y + g["by_bar"][k], "y")
        elif p == "c":
            x = g["loo"][k]
            out.append({"panel": p, "element": "SNP name", "dot": i, "snp": r["snp"], "published": r["snp"],
                        "generated": g["rs"][k], "diff": "", "tolerance": ""})
            add(p, "x", i, r["snp"], float(r["x_value"]), x, "x")
            add(p, "x bar start", i, r["snp"], float(r["xbar_lo"]), x - 1.96 * g["loo_se"][k], "x")
            add(p, "x bar end", i, r["snp"], float(r["xbar_hi"]), x + 1.96 * g["loo_se"][k], "x")
        elif p == "d":
            add(p, "x", i, "", float(r["x_value"]), g["wald"][k], "x")
            add(p, "y", i, "", float(r["y_value"]), g["precision"][k], "y")
    # the red IVW line of panel b: slope of a least-squares line through the generated dots
    tol_slope = TOL_PT * unit[("b", "y")] / 0.4
    d = lines["IVW"] - g["ivw_slope"]
    out.append({"panel": "b", "element": "IVW line slope", "dot": "", "snp": "", "published": repr(lines["IVW"]),
                "generated": repr(float(g["ivw_slope"])), "diff": f"{d:.2e}", "tolerance": f"{tol_slope:.2e}"})

    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)

    ok = n = 0
    groups = {}
    for r in out:
        t = groups.setdefault(r["panel"], [0, 0, 0.0])
        if r["element"] == "SNP name":                           # text cell: must be identical
            hit = r["published"] == r["generated"]
        else:
            hit = abs(float(r["published"]) - float(r["generated"])) <= float(r["tolerance"])
            t[2] = max(t[2], abs(float(r["diff"])) / float(r["tolerance"]) * TOL_PT)
        t[0] += hit
        t[1] += 1
        ok += hit
        n += 1
    for p, (a, b, m) in sorted(groups.items()):
        print(f"Figure 7{p}: {a} of {b} cells reproduced (largest |published - generated| {m:.4f} pt)")
    print(f"\n{ok} of {n} cells reproduced at a tolerance of {TOL_PT} pt of the PDF page.")
    sys.exit(0 if ok == n else 1)


if __name__ == "__main__":
    main()
