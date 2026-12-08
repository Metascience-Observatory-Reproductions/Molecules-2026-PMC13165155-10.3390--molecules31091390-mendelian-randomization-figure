# Reproducing data in "Transcriptomic Profiling Combined with Machine Learning and Mendelian Randomization Identifies Diagnostic Biomarkers and Immune Infiltration Patterns in Diabetic Kidney Disease" with a random number generator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Metascience-Observatory-Reproductions/Molecules-2026-PMC13165155-10.3390--molecules31091390-mendelian-randomization-figure/blob/main/walkthrough.ipynb) Step through the generation in Google Colab (`walkthrough.ipynb`).

**Summary**

- The plotted points of Figure 7b, 7c and 7d (a Mendelian randomization scatter plot, a leave-one-out plot and a funnel plot for SPP1, 12 SNP instruments) equal the output of NumPy's legacy generator, `np.random.seed(42)`: one continuous stream of 165 32-bit words. `python replay.py` reproduces 145 of 145 cells: dot positions, error bars, confidence intervals, the 12 SNP names of panel c and the slope of the red line of panel b.
- The recipe uses round constants throughout: x = `uniform(0.05, 0.35)`, y noise `normal(0, 0.004)`, leave-one-out dots `normal(-0.024, 0.003)`, SNP names `randint(100000, 999999)`.
- The caption says each point "represents a single SNP instrument"; the Methods say the instruments come from eQTLGen and the outcome from CKDGen. The article never says these values were simulated.
- The plotted values do not agree with the paper's own Table 2: the IVW estimate recomputed from the dots of panel b is -0.124, while Table 2 and panel c give -0.024 (observations 4-6).
- Not reproduced: the red "All SNPs" dot of panel c (it equals Table 2) and panel a, which was not read.

## Paper

Liu H, Fu Q, Chen J. "Transcriptomic Profiling Combined with Machine Learning and Mendelian Randomization Identifies Diagnostic Biomarkers and Immune Infiltration Patterns in Diabetic Kidney Disease". *Molecules* 2026; 31(9): 1390.
DOI: [10.3390/molecules31091390](https://doi.org/10.3390/molecules31091390) · Europe PMC: [PMC13165155](https://europepmc.org/article/PMC/PMC13165155)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Figure

Figure 7, page 10 of the article PDF (vector graphics). The article text reads:

- Figure 7 caption: "Mendelian randomization analysis results. (a) Forest plot of IVW estimates for the five hub genes; points denote point estimates and horizontal lines denote 95% confidence intervals. (b) Scatter plot for SPP1 (representative). Each point represents a SNP instrument. Lines represent IVW, MR-Egger, and weighted median slopes. (c) Leave-one-out analysis for SPP1. (d) Funnel plot for SPP1; each point represents a single SNP instrument."
- Methods 4.7: "Outcome data for eGFR were obtained from the CKDGen Consortium meta-analysis (N=567,460)"; "Results were presented as forest plots and scatter plots."
- Data Availability Statement: "GWAS summary statistics for eGFR are available from the CKDGen Consortium (https://ckdgen.imbi.uni-freiburg.de/ (accessed on 19 April 2026))."
- Table 2 (SPP1): 12 SNPs, IVW -0.024 (-0.038, -0.010), p 7.8x10^-4; Section 2.7 repeats it.
- The words simulated, synthetic, seed, hypothetical or illustrative do not occur in the article, and there is no supplementary file.

The points were read from the PDF by `extract_figure_points.py` (axes calibrated from the tick marks; 12 dots in each of panels b, c and d).

## Finding

The complete program (it runs as it stands):

```python
import numpy as np

np.random.seed(42)
n = 12                                                    # SNP instruments of SPP1 (Table 2: N SNPs = 12)

# Figure 7b, MR scatter plot (stream words 0-95)
snp_exposure = np.random.uniform(0.05, 0.35, n)           # x of each dot: SNP effect on SPP1 expression
snp_outcome = -0.024 / snp_exposure.mean() * snp_exposure + np.random.normal(0, 0.004, n)   # y: SNP effect on eGFR
x_bar = np.random.uniform(0.01, 0.03, n)                  # half-length of each horizontal bar
y_bar = np.random.uniform(0.002, 0.006, n)                # half-length of each vertical bar (se of y)

# Figure 7c, leave-one-out plot (stream words 96-164)
snp_names = ["rs%d" % v for v in np.random.randint(100000, 999999, n)]   # row labels, first to last dot
loo = np.random.normal(-0.024, 0.003, n)                  # x of each dot
loo_se = np.random.uniform(0.005, 0.009, n)               # bars run from loo - 1.96 se to loo + 1.96 se

# Figure 7d, funnel plot: computed from the Figure 7b values
wald = snp_outcome / snp_exposure                         # x of each dot
precision = snp_exposure / y_bar                          # y of each dot: 1 / SE
ivw_slope = np.polyfit(snp_exposure, snp_outcome, 1)[0]   # slope of the red line of Figure 7b

print(snp_names[:3], snp_exposure[:3], snp_outcome[:3], loo[:3], wald[:3], precision[:3], ivw_slope)
```

- **Panel b** (words 0-95): x of the 12 dots is uniform on [0.05, 0.35); y is a line through the origin with slope -0.024 / mean(x) plus normal noise (SD 0.004); the horizontal and vertical bars are dot +/- uniform(0.01, 0.03) and +/- uniform(0.002, 0.006).
- **Panel c** (words 96-164): the row labels `rs441097`, `rs415139` and so on are 12 random six-digit numbers in the order of the dots (bottom to top); the dots are normal(-0.024, 0.003); the interval of each is dot +/- 1.96 x uniform(0.005, 0.009). Any upper bound of `randint` from 723588 to 1000000 gives the same names.
- **Panel d**: no new draws. x is y/x and y is x/se of the panel b values; the red line of panel b has the least-squares slope of those dots.
- The blocks follow each other with no gap in one stream, seeded once. The stream words are bookkeeping, see Technical notes.
- The paper does not say these values were simulated.

Run `python replay.py`. It prints, as its last line:

`145 of 145 cells reproduced at a tolerance of 0.01 pt of the PDF page.`

The cells are 73 in panel b (12 x, 12 y, 48 bar ends, the line slope), 48 in panel c (12 names, 12 x, 24 interval ends) and 24 in panel d. The largest difference between published and generated value is 0.0011 pt, about a tenth of the tolerance; the PDF stores coordinates to about 0.0001 pt.

## Published vs generated values

Axis units; first two and last dot of each panel (`compare.csv` has all 145 cells). For panel c the last two columns are the SNP names.

<table>
<tr><th rowspan="2">Panel</th><th rowspan="2">Dot</th><th colspan="2">x</th><th colspan="2">y (b, d) / SNP name (c)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>7b</td><td>1</td><td>0.162362</td><td>0.162362</td><td>-0.020905</td><td>-0.020905</td></tr>
<tr><td>7b</td><td>2</td><td>0.335214</td><td>0.335214</td><td>-0.037113</td><td>-0.037113</td></tr>
<tr><td>7b</td><td>12</td><td>0.340973</td><td>0.340973</td><td>-0.045608</td><td>-0.045608</td></tr>
<tr><td>7c</td><td>1</td><td>-0.021643</td><td>-0.021643</td><td>rs441097</td><td>rs441097</td></tr>
<tr><td>7c</td><td>2</td><td>-0.016032</td><td>-0.016032</td><td>rs415139</td><td>rs415139</td></tr>
<tr><td>7c</td><td>12</td><td>-0.024826</td><td>-0.024826</td><td>rs587879</td><td>rs587879</td></tr>
<tr><td>7d</td><td>1</td><td>-0.128754</td><td>-0.128756</td><td>50.4472</td><td>50.4472</td></tr>
<tr><td>7d</td><td>2</td><td>-0.110713</td><td>-0.110715</td><td>140.2167</td><td>140.2166</td></tr>
<tr><td>7d</td><td>12</td><td>-0.133757</td><td>-0.133757</td><td>83.5662</td><td>83.5662</td></tr>
</table>

## Figure overlays

Red ring: published dot the generator reproduces; black `+`: the generated value; grey ring: extracted dot not reproduced (the red "All SNPs" dot of panel c).

![Figure 7: 36 of 37 points reproduced](overlays/figure_7_overlay.png)

Figure 7 of Liu et al. 2026 (CC BY 4.0), with markers added.

![Figure 7d close-up: 12 of 12 points reproduced](overlays/figure_7_zoom_d.png)

Close-up of the funnel plot, Figure 7d of Liu et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. 12 dots in each of panels b, c and d; Table 2 lists 12 SNPs for SPP1.
2. The red "All SNPs" dot of panel c is -0.0240 (-0.0377 to -0.0103), equal to Table 2's IVW -0.024 (-0.038, -0.010). No draw produces it.
3. The 12 leave-one-out dots of panel c have mean -0.0231, SD 0.0033, range -0.0285 to -0.0160.
4. The IVW estimate recomputed from the 12 dots of panel b (weights (x/se_y)^2) is -0.1236 (SE 0.0044), and the red line of panel b has slope -0.1059. Table 2 and panel c give -0.024, a factor of 5.2 smaller.
5. Leave-one-out IVW estimates recomputed from panel b range from -0.1316 to -0.1217, whereas the dots of panel c lie between -0.0285 and -0.0160.
6. In the funnel plot all 12 ratio estimates (-0.2195 to -0.1072) lie left of the red "IVW estimate" line at -0.0240.
7. Cochran's Q from the plotted dots is 18.9 (11 df, p = 0.063), consistent with the text ("no significant heterogeneity for SPP1").
8. The MR-Egger line has 0.9 times the IVW slope and intercept 0.0010, and the weighted-median line 1.05 times the IVW slope: round multiples.
9. Of 7 marker families of 6 or more dots in the PDF (pages 5, 8, 10, 11), only the two on page 10 match a seed-42 window of the legacy generator.

## Technical notes

- The replay is one stream of 32-bit words of the legacy Mersenne Twister: `uniform` takes 2 words per value, the polar `normal` takes 4 words per attempted pair (rejected pairs also use 4). Blocks start at words 0, 24, 48, 72, 96 (`randint`, 17 words with rejections), 113 and 141, and the last ends at word 164.
- `rngdetect` calls the normal block of panel c `numpy_legacy:normal:even:w1`, positions 44-55, and the x block of panel b `numpy_legacy:uniform`, positions 0-10 (it did not take in the twelfth dot). Its replay kit compares fitted positions in PDF points at a tolerance of about 3e-8 pt and reports 0 of 21; the round constants above reproduce the same dots to 0.0011 pt.
- The two blocks the screen found were short, so a chance match was plausible on those alone. The other blocks found here (bars, names, intervals) continue the same stream at exactly the next word.

## Not explained

- The red "All SNPs" dot and interval of panel c: constants equal to Table 2. Panel a (forest plot) was not read.
- The values of panels b, c and d are not consistent with one another or with Table 2 (observations 4-6). This repository cannot say why.
- Whether `rs441097` and the other names are real SNP identifiers was not checked.

## Open checks

- Compare panel a and Table 2 with the eQTLGen and CKDGen summary statistics (not downloaded here).
- Ask the authors which script and data produced Figure 7.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13165155.1/PMC13165155.1.pdf [page 10], x 'p10-fam1' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `np.random.normal(265.9694086102847, 9.172157209511413, 56)` | — | 44–55 | 0 of 11 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13165155.1/PMC13165155.1.pdf [page 10], x 'p10-fam0' | `np.random.seed(42)`, then `434.18084476119964 + 98.78557005204401 * np.random.random_sample(11)` | `rng(42)`, then `434.18084476119964 + 98.78557005204401 * rand(11, 1)` | 0–10 | 0 of 10 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `extract_figure_points.py` | reads the dots, bars, lines and axis ticks of Figure 7 b-d from the article PDF; writes the three CSV files below |
| `Molecules-2026-PMC13165155-10.3390--molecules31091390-mendelian-randomization-figure.csv` | the plotted points in axis units |
| `axes.csv`, `lines.csv` | tick marks used for calibration; fitted and reference lines of panels b, c, d |
| `replay.py` | the generating program and the comparison; writes `compare.csv`, exits non-zero on a mismatch |
| `compare.csv` | published, generated and difference for every cell |
| `checks.py` | the supporting observations |
| `make_overlays.py`, `overlays/` | overlay figures |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |
| `walkthrough.ipynb` | Colab notebook: steps through the Finding program, then runs `replay.py` and shows `compare.csv` |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # needs sources/10.3390--molecules31091390.pdf (open access, not redistributed)
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This research received no external funding."
