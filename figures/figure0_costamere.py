"""Introduction schematic (v15; panel B added in v19 for R2: occupancy vs abundance): caveolae, the DGC and the integrin arm at the costamere; CAV3 and dystrophin compete for the beta-dystroglycan PPxY motif."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Arc, FancyArrowPatch
OUT = os.path.expanduser("~/dgc_ijms/manuscript/versions/v19/figures/")
INK, MUTED, GRID, ACC, ACC2, PALE = "#1f2328", "#6e7781", "#d0d7de", "#0969da", "#cf222e", "#f6f8fa"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.2, 5.85))
ax.set_xlim(0, 12); ax.set_ylim(-3.15, 6.6); ax.axis("off")


def box(x, y, w, h, fc, ec, txt="", tc=INK, fs=7, r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=1, zorder=3))
    if txt:
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, zorder=4)


# extracellular matrix and sarcolemma
ax.add_patch(Rectangle((0, 5.6), 12, 0.7, fc=PALE, ec="none"))
ax.text(0.15, 6.15, "Extracellular matrix", va="center", color=MUTED, fontsize=7)
ax.plot([0.2, 11.8], [5.82, 5.82], color=MUTED, lw=2.2, solid_capstyle="round")
ax.text(11.8, 5.98, "laminin-211", ha="right", color=MUTED, fontsize=6.5)
for yy in (4.55, 4.25):
    ax.plot([0, 1.55], [yy, yy], color=INK, lw=1.2); ax.plot([3.05, 12], [yy, yy], color=INK, lw=1.2)
ax.text(11.9, 4.72, "sarcolemma", ha="right", color=INK, fontsize=7)
# caveola: neck and bulb with CAV3 (red) and cavin coat (blue)
ax.plot([1.55, 1.95, 1.95], [4.55, 4.55, 4.0], color=INK, lw=1.2); ax.plot([1.55, 1.75, 1.75], [4.25, 4.25, 4.0], color=INK, lw=1.2)
ax.plot([3.05, 2.55, 2.55], [4.55, 4.55, 4.0], color=INK, lw=1.2); ax.plot([3.05, 2.75, 2.75], [4.25, 4.25, 4.0], color=INK, lw=1.2)
ax.add_patch(Circle((2.25, 3.35), 0.68, fc="white", ec=INK, lw=1.2)); ax.add_patch(Circle((2.25, 3.35), 0.53, fc="white", ec=INK, lw=1.2))
ax.add_patch(Circle((2.25, 3.35), 0.82, fc="none", ec=ACC, lw=2.5, ls=(0, (1.5, 1.2))))
import numpy as np
for t in np.linspace(0.15, 2 * np.pi - 0.15, 14):
    if not (1.2 < t < 1.95):
        ax.plot(2.25 + 0.605 * np.cos(t), 3.35 + 0.605 * np.sin(t), "o", ms=3.2, color=ACC2)
ax.text(2.25, 2.25, "Caveola", ha="center", fontsize=7.5, color=INK, weight="bold")
ax.text(2.25, 1.95, "CAV3 (red) in the bilayer", ha="center", fontsize=6.5, color=ACC2)
ax.text(2.25, 1.70, "cavins, PACSIN3, EHD2 coat (blue)", ha="center", fontsize=6.5, color=ACC)
ax.text(2.25, 1.45, "sphingomyelin- and cholesterol-rich", ha="center", fontsize=6.5, color=MUTED)
# DGC
x0 = 5.0
box(x0 - 0.45, 4.75, 0.9, 0.75, "white", ACC, "α-DG", ACC)
ax.plot([x0, x0], [5.5, 5.82], color=ACC, lw=1.2)
box(x0 - 0.12, 3.95, 0.24, 0.85, ACC, ACC)
ax.text(x0 - 0.2, 3.7, "β-DG", ha="right", fontsize=7, color=ACC)
box(x0 + 0.3, 4.05, 1.4, 0.65, "white", ACC, "sarcoglycans,\nsarcospan", ACC, fs=6)
ax.plot(x0, 3.92, marker="*", ms=9, color=INK, zorder=5)
ax.text(x0 + 0.17, 3.62, "PPxY", fontsize=6.5, color=INK, weight="bold")
ax.plot([x0, x0], [3.88, 2.25], color=ACC, lw=3.2, solid_capstyle="round")
ax.text(x0 + 0.15, 2.5, "dystrophin", ha="left", fontsize=7, color=ACC)
box(x0 + 0.2, 2.9, 1.4, 0.5, "white", ACC, "syntrophin,\ndystrobrevin", ACC, fs=6)
ax.text(x0, 5.15 + 0.62, "", fontsize=1)
# competition arrow
ax.add_patch(FancyArrowPatch((2.95, 3.55), (x0 - 0.15, 3.9), arrowstyle="-|>", mutation_scale=9, color=ACC2, lw=1.1, ls="--", connectionstyle="arc3,rad=-0.25"))
ax.text(4.0, 3.3, "CAV3 competes\nwith dystrophin\nfor PPxY", fontsize=6.2, color=ACC2, ha="center", va="top")
# integrin arm
xi = 8.6
box(xi - 0.45, 4.75, 0.9, 0.75, "white", MUTED, "α7β1", INK)
ax.plot([xi, xi], [5.5, 5.82], color=MUTED, lw=1.2)
box(xi - 0.12, 3.95, 0.24, 0.85, MUTED, MUTED)
box(xi - 0.75, 3.15, 1.5, 0.55, "white", MUTED, "talin, vinculin", INK, fs=6.5)
ax.plot([xi, xi], [3.15, 2.25], color=MUTED, lw=2.4)
ax.text(xi + 0.65, 4.9, "integrin arm", fontsize=7, color=MUTED)
# costamere bracket
ax.plot([4.3, 9.4], [6.45, 6.45], color=INK, lw=1); ax.plot([4.3, 4.3], [6.35, 6.45], color=INK, lw=1); ax.plot([9.4, 9.4], [6.35, 6.45], color=INK, lw=1)
ax.text(6.85, 6.52, "Costamere (over the Z-disc)", ha="center", fontsize=7.5, weight="bold")
# sarcomere
ax.plot([3.8, 11.8], [2.25, 2.25], color=INK, lw=1.6)
ax.text(11.8, 2.38, "subsarcolemmal actin, desmin", ha="right", fontsize=6.5, color=MUTED)
zx = 6.85
ax.plot([zx, zx], [0.2, 2.25], color=INK, lw=3)
ax.text(zx, 0.02, "Z-disc", ha="center", fontsize=7)
for yy in (0.55, 1.05, 1.55):
    ax.plot([zx - 2.6, zx + 2.6], [yy, yy], color=MUTED, lw=1)
for yy in (0.8, 1.3):
    ax.plot([zx - 2.95, zx - 0.6], [yy, yy], color=INK, lw=3.2, solid_capstyle="round")
    ax.plot([zx + 0.6, zx + 2.95], [yy, yy], color=INK, lw=3.2, solid_capstyle="round")
ax.text(zx + 3.1, 1.05, "myosin (thick)\nactin (thin)", fontsize=6.5, color=INK, va="center")
ax.text(0.15, 0.3, "Force path: sarcomere →\ncostamere → DGC and\nintegrins → matrix", fontsize=6.5, color=INK)

# panel labels and panel B (v19, R2): competition changes which partner occupies the PPxY site, not how much of each protein there is
ax.text(0.0, 6.5, "A", fontsize=10, weight="bold", va="center")
ax.plot([0, 12], [-0.3, -0.3], color=GRID, lw=0.8)
ax.text(0.0, -0.6, "B", fontsize=10, weight="bold", va="center")
ax.text(0.45, -0.6, "Competition changes occupancy of the PPxY site, not the amount of DGC proteins", fontsize=7.5, weight="bold", va="center")


def scene(x0, n_cav_bound, n_cav_free, title):
    ax.text(x0 + 2.4, -1.0, title, ha="center", fontsize=7, color=INK)
    ax.plot([x0, x0 + 4.8], [-1.35, -1.35], color=INK, lw=1.2)
    xs = [x0 + 0.6 + 1.2 * k for k in range(4)]
    for k, xb in enumerate(xs):
        box(xb - 0.08, -1.75, 0.16, 0.6, ACC, ACC, r=0.03)
        ax.plot(xb, -1.8, marker="*", ms=7, color=INK, zorder=5)
        if k < n_cav_bound:
            ax.add_patch(Circle((xb, -2.0), 0.13, fc=ACC2, ec="white", lw=0.6, zorder=6))
        else:
            ax.plot([xb, xb], [-1.85, -2.45], color=ACC, lw=3.2, solid_capstyle="round", zorder=4)
    n_dys_free = 4 - (4 - n_cav_bound)
    for k in range(n_dys_free):
        xf = x0 + 0.5 + 0.75 * k
        ax.plot([xf, xf + 0.55], [-2.8, -2.8], color=ACC, lw=3.2, solid_capstyle="round")
    for k in range(n_cav_free):
        ax.add_patch(Circle((x0 + 3.3 + 0.35 * k, -2.8), 0.13, fc=ACC2, ec="white", lw=0.6))
    ax.text(x0 + 4.95, -1.6, "β-DG", fontsize=6.5, color=ACC, va="center")
    ax.text(x0 + 4.95, -2.15, "bound", fontsize=6.5, color=MUTED, va="center")
    ax.text(x0 + 4.95, -2.8, "free", fontsize=6.5, color=MUTED, va="center")


scene(0.4, 2, 2, "More CAV3: 2 of 4 sites hold dystrophin")
scene(6.4, 1, 1, "Less CAV3: 3 of 4 sites hold dystrophin")
ax.text(6.0, -3.12, "β-dystroglycan (4) and dystrophin (4) are the same in both; the DGC index measures amounts, not occupancy. "
        "Red: CAV3; blue rod: dystrophin; star: PPxY.", ha="center", fontsize=6.3, color=MUTED)
fig.tight_layout(pad=0.2)
fig.savefig(OUT + "Figure0_costamere.pdf"); fig.savefig(OUT + "Figure0_costamere.png", dpi=300)
