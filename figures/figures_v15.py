"""Figures for manuscript v15, drawn only from result tables in review_driven/results."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

R = os.path.expanduser("~/dgc_ijms/review_driven/results/")
OUT = os.path.expanduser("~/dgc_ijms/manuscript/versions/v19/figures/")
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
ACC, ACC2 = "#0969da", "#cf222e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def forest(ax, labels, fold, lo, hi, title, xlab="Failing / donor (fold, log scale)", colors=None):
    y = np.arange(len(labels))[::-1]
    ax.axvline(1, color=GRID, lw=1, zorder=0)
    for yi, f, l, h, c in zip(y, fold, lo, hi, colors or [INK] * len(labels)):
        ax.plot([l, h], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(f, yi, "o", ms=5, color=c, mec="white", mew=1)
    ax.set_xscale("log", base=2)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel(xlab); ax.set_title(title, loc="left", fontsize=9, color=INK)
    lo_, hi_ = min(lo), max(hi)
    cand = [0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, 3, 4]
    cand = [c for c in cand if lo_ / 1.05 <= c <= hi_ * 1.05] or [1]
    span = np.log2(hi_ / lo_)
    step = 0.12 * max(span, 0.5)
    ticks = [1] if 1 in cand else []
    for c in sorted(cand, key=lambda c: abs(np.log2(c))):
        if all(abs(np.log2(c) - np.log2(t)) >= step for t in ticks):
            ticks.append(c)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(sorted(ticks)))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def strip(ax, df, col, title, ylab):
    g = np.where(df.index.str.startswith("LVAD"), "Failing", "Donor")
    for i, k in enumerate(["Donor", "Failing"]):
        v = df.loc[g == k, col].values
        xs = i + np.random.default_rng(1).uniform(-.12, .12, len(v))
        ax.plot(xs, v, "o", ms=4, color=MUTED if k == "Donor" else ACC, mec="white", mew=.6)
        ax.plot([i - .22, i + .22], [np.median(v)] * 2, color=INK, lw=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Donor (n=9)", "Failing (n=17)"])
    ax.set_ylabel(ylab); ax.set_title(title, loc="left", fontsize=9)


# Figure 2: caveolin-3 loss is selective
c = pd.read_csv(R + "H21_D_caveolin_specific.csv")
c = c[~c.protein.str.contains("_to_")].set_index("protein").reindex(["CAV3", "POPDC2", "CAVIN4", "PACSIN3", "CAVIN1", "CAVIN2", "CAVIN3", "EHD2", "EHD4", "PACSIN2", "CAV1"]).dropna(subset=["fold"])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
forest(ax[0], list(c.index), c.fold, 2 ** c.lo, 2 ** c.hi, "A  Caveolar proteins relative to\n    the sarcolemmal reference", colors=[ACC2 if p == "CAV3" else INK for p in c.index])
s = pd.read_csv(R + "H19_D_scaling_per_sample.csv", index_col=0)
strip(ax[1], s, "CAV3_per_membrane", "B  CAV3 relative to the\n    sarcolemmal reference", "log2, centred")
fig.tight_layout(); fig.savefig(OUT + "Figure2_CAV3_selective.pdf"); fig.savefig(OUT + "Figure2_CAV3_selective.png", dpi=300)

# Figure 3: DGC density and its relation to CAV3
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [0.9, 1, 1]})
strip(ax[0], s, "DGC_per_membrane", "A  DGC relative to the\n    sarcolemmal reference", "log2, centred")
L = s[s.index.str.startswith("LVAD")]
r = stats.spearmanr(L.CAV3_per_membrane, L.DGC_per_membrane)[0]
ax[1].plot(L.CAV3_per_membrane, L.DGC_per_membrane, "o", ms=5, color=ACC, mec="white", mew=.6)
ax[1].set_xlabel("CAV3 rel. to sarcolemmal reference (log2)"); ax[1].set_ylabel("DGC rel. to sarcolemmal reference (log2)")
ax[1].set_title(f"B  Within failing hearts, rho = {r:+.2f}", loc="left", fontsize=9)
# v19, R2: individual DGC proteins alongside the composite (amendment 15, H27; composite from H19)
k = pd.read_csv(R + "H27_D_reviewer_group_tests.csv")
k = k[k.family == "R2_DGC_constituents"]
cg = pd.read_csv(R + "H19_D_scaling_LVAD_vs_CZD.csv").set_index("index").loc["DGC_per_membrane"]
forest(ax[2], ["DGC index (9)"] + [q.replace("_rel_S14", "") for q in k.quantity], [cg.fold] + list(k.fold), [2 ** cg.lo] + list(k.lo), [2 ** cg.hi] + list(k.hi),
       "C  Each DGC protein\n    and the DGC index", colors=[ACC2] + [INK] * len(k))
fig.tight_layout(); fig.savefig(OUT + "Figure3_DGC_density.pdf"); fig.savefig(OUT + "Figure3_DGC_density.png", dpi=300)

# Figure 4: sarcomere per cardiomyocyte nucleus and myosin per DGC
a = pd.read_csv(R + "H22_D_actomyosin_decomposition.csv")
a = a[(a.normalisation == "per_CM_nucleus") & a.quantity.isin(["MHC_weighted(MYH6+MYH7)", "thick", "thin", "Zdisc", "Mband", "TTN"])]
lab = {"MHC_weighted(MYH6+MYH7)": "Myosin heavy chain (weighted)", "thick": "Thick filament", "thin": "Thin filament", "Zdisc": "Z-disc", "Mband": "M-band", "TTN": "Titin"}
w = pd.read_csv(R + "H22_weighted_MHC_ratios.csv")
w = w[w.ratio == "MHC_per_DGC"]
cn = {"D": "Our cohort", "L": "Li 2020", "P": "PXD008934", "S": "Sydney", "X_LV": "PXD043768"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
forest(ax[0], [lab[q] for q in a.quantity], a.fold, a.lo, a.hi, "A  Sarcomere relative to the\n    cardiomyocyte reference")
forest(ax[1], [cn[k] for k in w.cohort], w.fold, w.lo, w.hi, "B  Myosin-to-DGC abundance index", xlab="failing / control (fold, log scale)", colors=[ACC2 if k == "D" else INK for k in w.cohort])
fig.tight_layout(); fig.savefig(OUT + "Figure4_sarcomere_anchor.pdf"); fig.savefig(OUT + "Figure4_sarcomere_anchor.png", dpi=300)

# Figure 5: heart lipid classes, LVAD vs control
# amendment 16: in-source-fragment-filtered classes (DMPE removed)
# amendment 17: spiked internal standards also removed
lp = pd.read_csv(R + "H29_classes_without_IS.csv").dropna(subset=["diff_log2_A17"])
lp = lp.rename(columns={"diff_log2_A17": "diff_log2_L_minus_C", "lo_A17": "lo", "hi_A17": "hi"})
lp = lp[lp.measure != "MGDG"].sort_values("diff_log2_L_minus_C")
fig, (ax, axb) = plt.subplots(2, 1, figsize=(4.2, 5.0), gridspec_kw={"height_ratios": [16, 1.3]})
rat = lp[lp.measure == "Cer_to_SM"]
lp = lp[lp.measure != "Cer_to_SM"]
nm = {"Cer_to_SM": "Ceramide / sphingomyelin", "caveolar_SM_glyco": "SM + glycosphingolipids", "ceramide_phosphate": "Ceramide-1-phosphate", "sterol_sulfate": "Sterol sulfate",
      "lysoPE": "LysoPE", "lysoPC": "LysoPC", "acylcarnitine": "Acylcarnitines", "cardiolipin": "Cardiolipin", "glycosphingolipid": "Glycosphingolipids", "ceramide": "Ceramides",
      "sphingomyelin": "Sphingomyelin", "PE-ceramide": "PE-ceramide"}
forest(ax, [nm.get(m, m) for m in lp.measure], 2 ** lp.diff_log2_L_minus_C, 2 ** lp.lo, 2 ** lp.hi, "A  Class share of total lipid signal\n    failing (n=73) vs control (n=28)", xlab="",
       colors=[ACC2 if m in ("sphingomyelin", "Cer_to_SM", "caveolar_SM_glyco") else INK for m in lp.measure])
# v19, R2: the ceramide-to-sphingomyelin ratio has its own denominator, so it gets its own panel on the same scale
forest(axb, ["Ceramide / sphingomyelin"], 2 ** rat.diff_log2_L_minus_C, 2 ** rat.lo, 2 ** rat.hi, "B  Ratio with its own denominator", xlab="Failing / control (fold, log scale)", colors=[ACC2])
axb.set_xlim(ax.get_xlim()); axb.xaxis.set_major_locator(ax.xaxis.get_major_locator()); axb.xaxis.set_major_formatter(ax.xaxis.get_major_formatter())
ax.tick_params(labelbottom=True)
fig.tight_layout(); fig.savefig(OUT + "Figure5_lipids.pdf"); fig.savefig(OUT + "Figure5_lipids.png", dpi=300)

# Figure 6: replication across cohorts
rp = pd.read_csv(R + "H20_replication_by_cohort.csv")
idxs = {"CAV3_per_membrane": "CAV3, sarcolemmal reference", "DGC_per_membrane": "DGC, sarcolemmal reference"}
rp = rp[rp["index"].isin(idxs) & rp.cohort.isin(cn)]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for i, (k, t) in enumerate(idxs.items()):
    b = rp[rp["index"] == k]
    forest(ax[i], [cn[x] for x in b.cohort], b.fold, 2 ** b.lo, 2 ** b.hi, f"{'AB'[i]}  {t}", xlab="failing / control (fold, log scale)", colors=[ACC2 if x == "D" else INK for x in b.cohort])
fig.tight_layout(); fig.savefig(OUT + "Figure6_replication.pdf"); fig.savefig(OUT + "Figure6_replication.png", dpi=300)
print("done", sorted(os.listdir(OUT)))


# Figure 2 (v15): CAV3 next to each normalisation reference (amendment 13, H25)
q = pd.read_csv(R + "H25_D_reference_per_sample.csv", index_col=0)
g = pd.read_csv(R + "H25_D_reference_panel.csv").set_index("index")
cols = ["CAV3", "ref_sarcolemma_14", "ref_sarcolemma_8", "ref_cardiomyocyte_RBM20_RBM24"]
names = ["CAV3", "Sarcolemmal\nreference (14)", "Sarcolemmal\nreference (8)", "Cardiomyocyte\nreference\n(RBM20, RBM24)"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
rg = np.random.default_rng(3)
for j, c in enumerate(cols):
    v = q[c] - q.loc[~q.failing, c].median()
    for k, (m, col, off) in enumerate([(~q.failing, MUTED, -.18), (q.failing, ACC, .18)]):
        x = j + off + rg.uniform(-.07, .07, m.sum())
        ax[0].plot(x, v[m], "o", ms=3.5, color=col, mec="white", mew=.5, label=(["Donor (n=9)", "Failing (n=17)"][k] if j == 0 else None))
        ax[0].plot([j + off - .12, j + off + .12], [np.median(v[m])] * 2, color=INK, lw=2)
ax[0].axhline(0, color=GRID, lw=1, zorder=0)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(names, fontsize=7)
ax[0].set_ylabel("log2, relative to donor median"); ax[0].set_title("A  CAV3 and the normalisation references", loc="left", fontsize=9)
ax[0].legend(frameon=False, fontsize=7, loc="lower left")
rows = ["CAV3", "CAV3_rel_sarcolemma_14", "CAV3_rel_sarcolemma_8", "CAV3_rel_cardiomyocyte"]
forest(ax[1], ["CAV3, total-normalised", "rel. to sarcolemmal (14)", "rel. to sarcolemmal (8)", "rel. to cardiomyocyte"], g.loc[rows, "fold"], g.loc[rows, "lo"], g.loc[rows, "hi"], "B  CAV3 by reference", colors=[ACC2] * 4)
ax[1].set_xlim(0.33, 1.1); ax[1].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.4, 0.5, 0.7, 1]))
fig.tight_layout(); fig.savefig(OUT + "Figure2_CAV3_references.pdf"); fig.savefig(OUT + "Figure2_CAV3_references.png", dpi=300)
