"""Builds every figure and table in the paper from results/*.csv.

    python make_figures.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

COL_W = 3.5  # IEEE single-column width (inches)
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "lines.linewidth": 1.4, "lines.markersize": 4,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e0e0e0", "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
})
# Categorical order is fixed: a method keeps its colour and marker in every plot.
STYLE = {
    "FF":  dict(color="#257de0", marker="o", ls="-"),
    "FFD": dict(color="#f47230", marker="s", ls="--"),
    "BFD": dict(color="#00b894", marker="^", ls="-."),
    "SA":  dict(color="#f2a600", marker="v", ls="--"),
    "ILP": dict(color="#2b2b2b", marker="D", ls="-"),
}
CLASSES = {"uniform": "Uniform", "anticorr": "Anti-correlated",
           "catalog": "Cloud catalogue"}
METHODS = ["FF", "FFD", "BFD", "SA", "ILP"]

df = pd.read_csv("results/main.csv")
abl = pd.read_csv("results/ablation.csv")
sa = pd.read_csv("results/sa.csv")
rep = pd.read_csv("results/repeat.csv")
KEY = ["class", "n", "seed"]
# Run 0 is the SA result reported next to the other methods; runs 1-2 are only
# used to measure the spread between random seeds.
df = df.merge(sa[sa.run == 0].drop(columns="run"), on=KEY, validate="1:1")
assert (df["SA"] >= df["LB"]).all() and (df["ILP"] >= df["LB"]).all()
for m in METHODS:
    df[f"{m}_ex"] = 100 * (df[m] - df["LB"]) / df["LB"]
df["proven"] = df["ILP"] == df["LB"]

# Fig. 1: excess over the best lower bound (mean +- 1 std), one panel per class.
# BFD is left out because it equals FFD on every instance (checked here).
assert (df["FFD"] == df["BFD"]).all()
SHOWN = ["FF", "FFD", "SA", "ILP"]
fig, axes = plt.subplots(1, 3, figsize=(2 * COL_W, 2.1), sharey=True)
for ax, (cls, title) in zip(axes, CLASSES.items()):
    g = df[df["class"] == cls].groupby("n")
    for k, m in enumerate(SHOWN):
        mean, std = g[f"{m}_ex"].mean(), g[f"{m}_ex"].std()
        low = np.minimum(std, mean)  # the excess cannot be negative
        ax.errorbar(mean.index + (k - 1.5) * 2.2, mean.values,
                    yerr=[low.values, std.values], elinewidth=0.7, capsize=1.5,
                    label="FFD = BFD" if m == "FFD" else m, **STYLE[m])
    ax.set_title(title)
    ax.set_xlabel("Number of VMs $n$")
axes[0].set_ylabel("PMs above lower bound (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=4, loc="upper center",
           bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
fig.savefig("figures/fig_quality.pdf", bbox_inches="tight")
fig.savefig("figures/fig_quality.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# Fig. 2: run time of the two expensive methods (log scale).
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.1), sharey=True)
cls_style = {"uniform": STYLE["FF"], "anticorr": STYLE["FFD"],
             "catalog": STYLE["BFD"]}
for ax, m in zip(axes, ["ILP", "SA"]):
    for cls, title in CLASSES.items():
        g = df[df["class"] == cls].groupby("n")[f"{m}_time"]
        med = g.median()
        ax.plot(med.index, med.values, label=title, **cls_style[cls])
        ax.fill_between(med.index, g.min().values, g.max().values,
                        color=cls_style[cls]["color"], alpha=0.12, lw=0)
    ax.axhline(60, color="#7a7a7a", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_title(m)
    ax.set_xlabel("Number of VMs $n$")
axes[0].set_ylabel("Run time (s)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center", columnspacing=1,
           bbox_to_anchor=(0.53, 1.07))
fig.tight_layout()
fig.savefig("figures/fig_time.pdf", bbox_inches="tight")
fig.savefig("figures/fig_time.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# Fig. 3: ablation of the model components (median time, log scale).
variants = ["full", "no-card", "no-sym", "no-link"]
labels = ["Full", "No card.", "No sym.", "No link."]
fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9), sharey=True)
for ax, cls in zip(axes, ["uniform", "anticorr"]):
    sub = abl[abl["class"] == cls]
    sizes = sorted(sub["n"].unique())
    w = 0.8 / len(sizes)
    for k, n in enumerate(sizes):
        med = [sub[(sub.variant == v) & (sub.n == n)]["time"].median()
               for v in variants]
        ax.bar(np.arange(4) + (k - (len(sizes) - 1) / 2) * w, med, w * 0.9,
               color=["#9dc8f7", "#519ced", "#1757ac"][k % 3], label=f"$n$={n}")
    ax.set_xticks(range(4), labels, rotation=30)
    ax.set_title(CLASSES[cls])
    ax.set_yscale("log")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Median solve time (s)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center",
           bbox_to_anchor=(0.55, 1.08))
fig.tight_layout()
fig.savefig("figures/fig_ablation.pdf", bbox_inches="tight")
fig.savefig("figures/fig_ablation.png", bbox_inches="tight", dpi=200)
plt.close(fig)

# Table I: summary per class and size.
def fmt_time(t):
    return "$<$0.01" if t < 0.01 else f"{t:.2f}" if t < 10 else f"{t:.1f}"


rows = []
for (cls, n), g in df.groupby(["class", "n"]):
    rows.append({
        "Class": CLASSES[cls], "$n$": n,
        "$L_1$": g["L1"].mean(), "$L_{card}$": g["Lcard"].mean(),
        "LP": g["LP"].mean(), "LB": g["LB"].mean(),
        "FF": g["FF"].mean(), "FFD": g["FFD"].mean(), "BFD": g["BFD"].mean(),
        "SA": g["SA"].mean(), "ILP": g["ILP"].mean(),
        "SA=LB": f"{int((g['SA'] == g['LB']).sum())}/{len(g)}",
        "ILP=LB": f"{int(g['proven'].sum())}/{len(g)}",
        "$t_{SA}$ (s)": fmt_time(g["SA_time"].median()),
        "$t_{ILP}$ (s)": fmt_time(g["ILP_time"].median()),
    })
tab = pd.DataFrame(rows)
order = {c: k for k, c in enumerate(CLASSES.values())}
tab = tab.sort_values(["Class", "$n$"], key=lambda s: s.map(order)
                      if s.name == "Class" else s)
with open("tables/summary.tex", "w") as f:
    f.write(tab.to_latex(index=False, float_format="%.1f", escape=False))
tab.to_csv("tables/summary.csv", index=False)

# Table II: excess over LB, mean +- std per class.
with open("tables/excess.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\toprule\nMethod & "
            + " & ".join(CLASSES.values()) + " & All \\\\\n\\midrule\n")
    for m in METHODS:
        cells = [df[df["class"] == c][f"{m}_ex"] for c in CLASSES]
        cells.append(df[f"{m}_ex"])
        f.write(m + " & " + " & ".join(
            f"${c.mean():.1f}\\pm{c.std():.1f}$" for c in cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# Headline numbers quoted in the text.
with open("tables/headline.txt", "w") as f:
    for m in METHODS:
        f.write(f"{m}: mean excess {df[f'{m}_ex'].mean():.2f}%  "
                f"matches LB in {(df[m] == df['LB']).mean() * 100:.0f}% of runs\n")
    f.write(f"ILP proven optimal: {df['proven'].sum()}/{len(df)}\n")
    f.write(f"ILP better than FFD: {(df['ILP'] < df['FFD']).sum()}/{len(df)}\n")
    for v in variants:
        s = abl[abl.variant == v]
        f.write(f"ablation {v}: optimal {(s.status == 'Optimal').sum()}/{len(s)}, "
                f"median time {s.time.median():.2f}s\n")
    f.write(f"SA vs ILP: better {(df.SA < df.ILP).sum()}, equal "
            f"{(df.SA == df.ILP).sum()}, worse {(df.SA > df.ILP).sum()}\n")
    f.write("SA spread over 3 runs: instances with different PM counts: "
            f"{(sa.groupby(KEY)['SA'].nunique() > 1).sum()}\n")
    for c in CLASSES:
        d = df[df["class"] == c]
        f.write(f"{c}: LB reached by ILP {(d.ILP == d.LB).sum()}, SA "
                f"{(d.SA == d.LB).sum()}; total PMs FFD {d.FFD.sum()}, "
                f"ILP {d.ILP.sum()}, SA {d.SA.sum()}, LB {d.LB.sum()}\n")
print(open("tables/headline.txt").read())
