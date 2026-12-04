"""Figure 1: proposed mechanism with evidence grades. Quantities drawn to the measured ratios in cohort D."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch

OUT = os.path.expanduser("~/dgc_ijms/manuscript/versions/v19/figures/")
INK, MUTED, MEM, LIP = "#1f2328", "#6e7781", "#8c959f", "#f6e7c8"
CAV, COAT, DGCc, SARC = "#cf222e", "#bf8700", "#0969da", "#d0d7de"
GR = {"R": "#1a7f37", "D": "#0969da", "H": "#8250df"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.set_xlim(0, 100); ax.set_ylim(-4, 64); ax.axis("off")


def panel(x0, title, n_cav3, n_dgc, sm):
    ax.text(x0 + 21, 61, title, ha="center", va="center", fontsize=10, color=INK, weight="bold")
    ax.add_patch(Rectangle((x0, 44), 42, 3.2 + sm, color=LIP, lw=0))  # sphingomyelin-rich outer leaflet band
    ax.plot([x0, x0 + 42], [44, 44], color=MEM, lw=3)
    # caveolae: coat always present; CAV3 dots scale with measured amount
    for i, cx in enumerate([x0 + 7, x0 + 21, x0 + 35]):
        ax.add_patch(Polygon([[cx - 3, 44], [cx - 2.4, 39.5], [cx, 38.2], [cx + 2.4, 39.5], [cx + 3, 44]], closed=False, fill=False, ec=COAT, lw=2.2))
        for j, (dx, dy) in enumerate([(-2.0, 41.8), (0, 39.2), (2.0, 41.8)][: n_cav3[i]]):
            ax.add_patch(Circle((cx + dx, dy), .75, color=CAV))
    # DGC anchors between caveolae
    for k in range(n_dgc):
        dx = x0 + 3 + k * (36 / max(n_dgc - 1, 1))
        if any(abs(dx - c) < 3.4 for c in [x0 + 7, x0 + 21, x0 + 35]):
            continue
        ax.add_patch(Rectangle((dx - .6, 41), 1.2, 6, color=DGCc))
        ax.plot([dx, dx], [41, 31.5], color=DGCc, lw=1, ls=(0, (2, 1.5)))
    # sarcomere block, same size in both panels
    ax.add_patch(FancyBboxPatch((x0 + 2, 18), 38, 13, boxstyle="round,pad=0.4", fc=SARC, ec=MUTED, lw=1))
    for s in range(6):
        ax.add_patch(Rectangle((x0 + 4 + s * 6, 20), 4, 9, color="#afb8c1"))
    ax.text(x0 + 21, 15.2, "sarcomere (actomyosin)", ha="center", fontsize=7.5, color=INK)


panel(4, "Donor heart", [3, 3, 3], 6, 0)
panel(54, "Failing heart (end-stage HFrEF)", [1, 2, 1], 9, 1.2)
ax.add_patch(FancyArrowPatch((47, 38), (53, 38), arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.5))

notes = [("R", "CAV3 rel. sarcolemmal reference x0.53; cavins, PACSIN3, EHD2 not reduced; mRNA unchanged"),
         ("D", "DGC rel. sarcolemmal reference x1.24; myosin-to-DGC index x0.77 (also Li 2020)"),
         ("D", "Sarcomere rel. cardiomyocyte reference unchanged; sarcolemmal rel. cardiomyocyte reference x0.93 (n.s.)"),
         ("L", "Relative sphingomyelin signal higher, ceramide/sphingomyelin unchanged (lipid cohort)"),
         ("H", "Less CAV3 frees beta-dystroglycan for dystrophin (shared PPxY motif)")]
cols = {"R": GR["R"], "D": GR["D"], "L": "#9a6700", "H": GR["H"]}
lab = {"R": "replicated", "D": "our cohort", "L": "lipidomics", "H": "hypothesis"}
for i, (g, t) in enumerate(notes):
    y = 11 - i * 2.4
    ax.add_patch(FancyBboxPatch((4, y - .8), 12, 1.6, boxstyle="round,pad=0.15", fc=cols[g], ec="none"))
    ax.text(10, y, lab[g], ha="center", va="center", color="white", fontsize=6.5, weight="bold")
    ax.text(18, y, t, va="center", fontsize=7.5, color=INK)
leg = [(CAV, "caveolin-3"), (COAT, "caveolar coat (cavins, PACSIN3)"), (DGCc, "DGC"), (LIP, "sphingomyelin-rich leaflet")]
for i, (c, t) in enumerate(leg):
    xs = [4, 17, 50, 64][i]
    ax.add_patch(Rectangle((xs, 54.2), 1.6, 1.6, color=c))
    ax.text(xs + 2.3, 55, t, va="center", fontsize=6.8, color=INK)
ax.text(4, -2.4, "Not supported: mitochondrial compensation, cardiomyocyte enlargement.\nSchematic counts are illustrative; cross-sectional end-stage data, no causal direction implied.", fontsize=6.8, color=MUTED, va="center", linespacing=1.4)
fig.savefig(OUT + "Figure1_mechanism.pdf", bbox_inches="tight"); fig.savefig(OUT + "Figure1_mechanism.png", dpi=300, bbox_inches="tight")
print("ok")
