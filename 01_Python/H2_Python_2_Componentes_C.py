"""H2 | Computational Fig. 2 | Functional fingerprint of c1..c5 and C.

Uses the ACTUAL 20-seed confirmatory experiment_results.csv. Does not
recalculate measures, does not add inferential tests, and does not reuse the R
seed-reduction matrix. The lower panel is an EXACT ARITHMETIC ACCOUNTING of
Delta C = sum(Delta c_i)/5, not an independent causal attribution.
Place beside cmodel.py in Proyecto_IEEE/01_Python/ and execute normally.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Patch
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "02_Data" / "H2" / "experiment_results.csv"
OUT = ROOT / "02_Data" / "H2" / "Resultados_Python"
OUT.mkdir(parents=True, exist_ok=True)
TARGET = OUT / "H2_Python_Figura_2_Componentes_C.svg"

CONDITIONS = ["baseline", "split_A", "split_B"]
CONDITION_NAMES = ["Intact", "Split A", "Split B"]
METRICS = ["c1", "c2", "c3", "c4", "c5", "C"]
METRIC_LABELS = [r"$c_1$", r"$c_2$", r"$c_3$", r"$c_4$", r"$c_5$", r"$C$"]
COMPONENT_COLORS = ["#00CBF3", "#FF008E", "#8AF51A", "#7846FF", "#FFC500"]
INK, MUTED = "#14213A", "#607187"
font_names = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Arial" if "Arial" in font_names else "Liberation Sans" if "Liberation Sans" in font_names else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 8.5,
                     "axes.edgecolor": INK, "svg.fonttype": "none", "savefig.facecolor": "white"})

# Read only the confirmed observations of interest.
by_condition = {name: {} for name in CONDITIONS}
with SRC.open(newline="", encoding="utf-8-sig") as handle:
    for row in csv.DictReader(handle):
        cond = row["condition"]
        if cond not in by_condition:
            continue
        seed = int(row["seed"])
        if seed in by_condition[cond]:
            raise ValueError(f"Repeated seed/condition: {seed}, {cond}")
        by_condition[cond][seed] = np.array([float(row[m]) for m in METRICS], dtype=float)
seed_sets = [set(by_condition[cond]) for cond in CONDITIONS]
assert seed_sets[0] == seed_sets[1] == seed_sets[2], "Unmatched seeds"
seeds = sorted(seed_sets[0])
assert len(seeds) == 20, "This H2 confirmatory protocol uses 20 seeds"
values = np.array([[by_condition[cond][seed] for seed in seeds] for cond in CONDITIONS])
assert values.shape == (3, 20, 6)
assert np.isfinite(values).all()
np.testing.assert_allclose(values[:, :, :5].mean(axis=2), values[:, :, 5], atol=1e-10)
means = values.mean(axis=1)   # [condition=3, metrics=6]
reductions = means[0][None, :] - means[1:, :]   # [partition=2, metrics=6]
contributions = reductions[:, :5] / 5.0
np.testing.assert_allclose(contributions.sum(axis=1), reductions[:, 5], atol=1e-10)

# Neon sequential scale for absolute values; diverging for signed deltas.
absolute_cmap = LinearSegmentedColormap.from_list("neon_absolute",
    ["#220445", "#6637C8", "#00BDEB", "#92F81B"], N=512)
delta_cmap = LinearSegmentedColormap.from_list("neon_changes",
    ["#00C8E8", "#FFFFFF", "#FF70BD", "#E00082"], N=512)

def draw_numeric_heatmap(ax, data, cmap, norm, xlabels, ylabels,
                         number_fmt="{:.3f}", separator_at_C=True):
    img = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9)
    ax.set_xticks(np.arange(-.5, data.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, data.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.9)
    ax.tick_params(which="minor", length=0)
    if separator_at_C:
        ax.axvline(4.5, color=INK, lw=1.8)
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            rgba = cmap(norm(data[r, c]))
            # Calculate luminance for accessible text contrast.
            luminance = 0.2126*rgba[0] + 0.7152*rgba[1] + 0.0722*rgba[2]
            color = "white" if luminance < .53 else INK
            ax.text(c, r, number_fmt.format(data[r, c]), ha="center", va="center",
                    color=color, fontsize=8.6, weight="bold")
    for s in ax.spines.values(): s.set_visible(False)
    return img

fig = plt.figure(figsize=(181/25.4, 155/25.4), facecolor="white")
# Three different results in one figure: observed levels / changes / exact C accounting.
gs = fig.add_gridspec(3, 1, height_ratios=[1.10, .80, 1.18],
                      left=.18, right=.87, top=.93, bottom=.175, hspace=.57)

ax1 = fig.add_subplot(gs[0])
i1 = draw_numeric_heatmap(ax1, means, absolute_cmap, Normalize(vmin=0, vmax=1),
                          METRIC_LABELS, CONDITION_NAMES)
ax1.set_title("(a) Mean component and aggregate values (20 seeds)",
              loc="left", color=INK, weight="bold", fontsize=9.7, pad=9)
cax1 = fig.add_axes([.89, .685, .014, .185])
cb1 = fig.colorbar(i1, cax=cax1)
cb1.ax.tick_params(labelsize=8, length=2)
cb1.set_label("Absolute value", fontsize=8)

ax2 = fig.add_subplot(gs[1])
scale = max(.55, float(np.max(np.abs(reductions))))
i2 = draw_numeric_heatmap(ax2, reductions, delta_cmap,
                          TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale),
                          METRIC_LABELS, ["Split A", "Split B"])
ax2.set_title("(b) Changes relative to intact network (positive = reduction)",
              loc="left", color=INK, weight="bold", fontsize=9.5, pad=9)
cax2 = fig.add_axes([.89, .418, .014, .139])
cb2 = fig.colorbar(i2, cax=cax2)
cb2.ax.tick_params(labelsize=8, length=2)
cb2.set_label("Baseline − split", fontsize=8)

ax3 = fig.add_subplot(gs[2])
ax3.set_title("(c) Exact arithmetic accounting of the change in C",
              loc="left", color=INK, weight="bold", fontsize=9.7, pad=11)
for r in range(2):
    start = 0.
    for j, color in enumerate(COMPONENT_COLORS):
        contribution = float(contributions[r, j])
        ax3.barh(r, contribution, left=start, height=.55, color=color,
                 edgecolor="white", linewidth=.7)
        if contribution > .027:
            ax3.text(start+contribution/2, r, f"{contribution:.3f}",
                     fontsize=8.4, color=INK if j in (0,2,4) else "white",
                     ha="center", va="center", weight="bold")
        start += contribution
    ax3.text(start + .005, r, f"ΔC = {reductions[r,5]:.3f}",
             ha="left", va="center", color=INK, fontsize=8.6, weight="bold")
ax3.invert_yaxis()
ax3.set_yticks([0,1], ["Split A", "Split B"])
ax3.set_xlim(0, max(.29, float(np.max(reductions[:,5])) + .05))
ax3.set_xlabel("Contribution to ΔC", fontsize=8.5, color=INK)
ax3.grid(axis="x", color="#DDE6EE", linewidth=.6)
ax3.set_axisbelow(True)
for key in ["top", "right", "left"]: ax3.spines[key].set_visible(False)
ax3.tick_params(axis="y", length=0, labelsize=9)
ax3.tick_params(axis="x", labelsize=8)
fig.legend([Patch(facecolor=color) for color in COMPONENT_COLORS],
           METRIC_LABELS[:5], loc="lower center", bbox_to_anchor=(.52, .064),
           ncol=5, fontsize=8.8, frameon=False, handlelength=1.6, columnspacing=2.4)
fig.text(.52, .022, "Bar segment = [cᵢ(intact) − cᵢ(split)] / 5; an algebraic, not causal, contribution.",
         ha="center", va="center", fontsize=8.3, color=MUTED)
fig.savefig(TARGET, format="svg", facecolor="white")
print("FIGURE 2 SVG:", TARGET)
print("Means (rows: intact / A / B; columns: c1-c5, C):\n", np.round(means, 6))
print("Change in C from component accounting:", reductions[:, 5].round(6))
plt.show()
