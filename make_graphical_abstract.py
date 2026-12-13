"""Builds the graphical abstract (figures/graphical_abstract.{pdf,png})
from results/*.csv.

    python make_graphical_abstract.py
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from heuristics import ffd  # noqa: E402
from instances import catalog  # noqa: E402

INK, MUTED, SURF = "#1f1f1f", "#6b6b6b", "#f4f4f4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "mathtext.fontset": "dejavuserif"})

df = pd.read_csv("results/main.csv")
abl = pd.read_csv("results/ablation.csv")
sa = pd.read_csv("results/sa.csv")
df = df.merge(sa[sa.run == 0], on=["class", "n", "seed"], validate="1:1")
reach = {m: 100 * (df[m] == df["LB"]).mean() for m in ["FF", "FFD", "BFD", "ILP", "SA"]}
t_full = abl[(abl.variant == "full") & (abl["class"] == "anticorr")]["time"].median()
t_nocard = abl[(abl.variant == "no-card") & (abl["class"] == "anticorr")]["time"].median()

fig = plt.figure(figsize=(10, 3.6))
fig.patch.set_facecolor("white")
fig.text(0.5, 0.95, "Energy-aware VM placement as 2-D vector bin packing",
         ha="center", fontsize=13, weight="bold", color=INK)

# Panel 1: the problem, a real FFD packing of a small catalogue instance.
ax = fig.add_axes([0.03, 0.10, 0.27, 0.72])
ax.set_title("1. Problem: pack VMs (CPU, RAM)\ninto as few servers as possible",
             fontsize=9.5, color=INK)
cpu = catalog(18, 3).cpu * 1.6
mem = catalog(18, 3).mem * 1.6
assign = ffd(cpu, mem)
palette = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", "#008a17"]
for j in range(assign.max() + 1):
    x0 = j * 1.3
    for d, (dem, lab) in enumerate([(cpu, "CPU"), (mem, "RAM")]):
        ax.add_patch(Rectangle((x0 + d * 0.5, 0), 0.45, 1, fill=False,
                               ec=MUTED, lw=1))
        h = 0
        for k, i in enumerate(np.where(assign == j)[0]):
            ax.add_patch(Rectangle((x0 + d * 0.5, h), 0.45, dem[i] - 0.01,
                                   color=palette[k % len(palette)], lw=0))
            h += dem[i]
        ax.text(x0 + d * 0.5 + 0.225, -0.08, lab, ha="center", va="top",
                fontsize=7, color=MUTED)
    ax.text(x0 + 0.475, 1.05, f"PM {j + 1}", ha="center", fontsize=8, color=INK)
ax.set_xlim(-0.1, (assign.max() + 1) * 1.3)
ax.set_ylim(-0.25, 1.2)
ax.axis("off")
ax.text(0.5, -0.02, "energy = $P_{idle}\\cdot$#active PMs + const.",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
        color=INK)

# Panel 2: the model.
ax = fig.add_axes([0.35, 0.10, 0.28, 0.72])
ax.set_title("2. Model: 0-1 ILP, solved by branch and cut\nand by simulated annealing (SA)", fontsize=9.5, color=INK)
ax.add_patch(Rectangle((0, 0), 1, 1, color=SURF, transform=ax.transAxes))
lines = [
    r"$\min \sum_j y_j$",
    r"$\sum_j x_{ij}=1$   (place every VM)",
    r"$\sum_i c_i x_{ij}\leq y_j,\ \ \sum_i r_i x_{ij}\leq y_j$",
    r"$x_{ij}\leq y_j$,  symmetry breaking",
    r"$\sum_i x_{ij}\leq k_{\max}\,y_j$   (cardinality cut)",
    r"SA: fix #PMs, minimize overload",
]
for k, s in enumerate(lines):
    ax.text(0.06, 0.86 - k * 0.15, s, fontsize=9.5 if k else 11,
            color=ORANGE if "cardinality" in s else INK, transform=ax.transAxes)
ax.axis("off")

# Panel 3: the result.
ax = fig.add_axes([0.71, 0.26, 0.26, 0.50])
ax.set_title(f"3. Result: % of {len(df)} instances solved\nwith the proven-minimum #PMs",
             fontsize=9.5, color=INK, pad=10)
names = list(reach)
vals = [reach[m] for m in names]
cols = [MUTED, MUTED, MUTED, BLUE, AQUA]
ax.barh(names, vals, color=cols, height=0.6)
for k, v in enumerate(vals):
    ax.text(v + 1.5, k, f"{v:.0f}%", va="center", fontsize=9, color=INK)
ax.set_xlim(0, 115)
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=8.5)
fig.text(0.84, 0.05,
         f"cardinality cut: anti-correlated ILP solve time\n"
         f"{t_nocard:.1f} s $\\rightarrow$ {t_full:.2f} s (median)",
         ha="center", fontsize=8.5, color=ORANGE)

for x in (0.315, 0.64):
    fig.patches.append(FancyArrowPatch((x - 0.012, 0.46), (x + 0.018, 0.46),
                       transform=fig.transFigure, arrowstyle="-|>",
                       mutation_scale=16, color=MUTED))

os.makedirs("figures", exist_ok=True)
fig.savefig("figures/graphical_abstract.pdf")
fig.savefig("figures/graphical_abstract.png", dpi=300)
print("saved figures/graphical_abstract.{pdf,png}")
