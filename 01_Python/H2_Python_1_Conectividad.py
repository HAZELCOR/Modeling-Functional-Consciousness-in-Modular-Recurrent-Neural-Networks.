"""H2 | Computational Fig. 1 | Actual 48x48 weights + 6x6 connectivity status.

Place beside cmodel.py in Proyecto_IEEE/01_Python/ and execute from project root.
Exports SVG (overwrites prior SVG of same name); no changes to original data.
This weight visualization uses seed=100 ONLY; block-connection statuses follow
exactly the partitioning rule in the original simulation implementation.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap, SymLogNorm
from matplotlib.patches import Patch
from matplotlib import font_manager
from cmodel import ModelConfig, initialize_weights, partition_weights, connectivity_mask

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "02_Data" / "H2" / "Resultados_Python"
OUT.mkdir(parents=True, exist_ok=True)
TARGET = OUT / "H2_Python_Figura_1_Conectividad.svg"

CYAN, PINK, LIME, PURPLE = "#00CEF1", "#FF008E", "#89EE15", "#7034D8"
INK, MUTED, NONE = "#16223B", "#627187", "#EDF1F6"
font_names = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Arial" if "Arial" in font_names else "Liberation Sans" if "Liberation Sans" in font_names else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 8.4,
                     "axes.edgecolor": INK, "axes.linewidth": 0.55,
                     "svg.fonttype": "none", "savefig.facecolor": "white"})

cfg = ModelConfig(d=8)
W0 = initialize_weights(cfg, seed=100)
weight_matrices = [W0,
                   partition_weights(W0, cfg.d, (0, 1, 2)),
                   partition_weights(W0, cfg.d, (0, 3, 5))]
names = ["Intact network", "Split A: M1–M3 | M4–M6", "Split B: M1,M4,M6 | M2,M3,M5"]
module_names = [f"M{i}" for i in range(1, 7)]

# Explicit directed module mask: ROW = receiver; COLUMN = sender.
original_mask = connectivity_mask(cfg.d).reshape(6, cfg.d, 6, cfg.d).any(axis=(1, 3))
assert original_mask.sum() == 21
assert np.array_equal(original_mask, (W0 != 0).reshape(6, cfg.d, 6, cfg.d).any(axis=(1, 3)))
statuses = []
for weights in weight_matrices:
    mask = (weights != 0).reshape(6, cfg.d, 6, cfg.d).any(axis=(1, 3))
    # 0 = absent from baseline; 1 = retained; 2 = removed by partition
    status = np.where(~original_mask, 0, np.where(mask, 1, 2))
    statuses.append(status)
    assert np.all(np.diag(status) == 1)  # Within-module recurrence stays intact.
assert not np.any(statuses[0] == 2)
assert np.any(statuses[1] == 2) and np.any(statuses[2] == 2)

# Same global signed scale for every condition; white indicates weight=0.
limit = float(np.max(np.abs(W0)))
signed_colors = LinearSegmentedColormap.from_list(
    "neon_signed_weights",
    [(0.00, "#0C4598"), (0.19, CYAN), (0.50, "#FFFFFF"),
     (0.78, "#F75BBC"), (1.00, "#AE007E")], N=512)
state_colors = ListedColormap([NONE, CYAN, PINK])
state_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)

fig = plt.figure(figsize=(181 / 25.4, 132 / 25.4), facecolor="white")
gs = fig.add_gridspec(2, 3, height_ratios=[1.18, 0.84],
                      left=0.080, right=0.888, top=0.90, bottom=0.145,
                      wspace=0.32, hspace=0.48)
for j, (W, name, state) in enumerate(zip(weight_matrices, names, statuses)):
    ax = fig.add_subplot(gs[0, j])
    image = ax.imshow(W, cmap=signed_colors,
                      norm=SymLogNorm(linthresh=0.035, linscale=0.85,
                                      vmin=-limit, vmax=limit, base=10),
                      interpolation="nearest", aspect="equal", rasterized=False)
    for boundary in (np.arange(1, 6) * cfg.d - 0.5):
        ax.axhline(boundary, color=INK, alpha=0.60, lw=0.75)
        ax.axvline(boundary, color=INK, alpha=0.60, lw=0.75)
    ticks = np.arange(6) * cfg.d + (cfg.d-1)/2
    ax.set_xticks(ticks, module_names, fontsize=8.0)
    ax.set_yticks(ticks, module_names, fontsize=8.0)
    ax.tick_params(axis="both", length=0, pad=3)
    ax.set_title(f"({chr(97+j)}) {name}", size=8.6, weight="bold", color=INK, pad=8)
    if j == 0:
        ax.set_ylabel("Receiving state (module)", fontsize=8)
    ax.set_xlabel("Sending state (module)", fontsize=8)

    ax2 = fig.add_subplot(gs[1, j])
    ax2.imshow(state, cmap=state_colors, norm=state_norm, interpolation="nearest", aspect="equal")
    ax2.set_xticks(range(6), module_names, fontsize=8)
    ax2.set_yticks(range(6), module_names, fontsize=8)
    ax2.tick_params(length=0, pad=3)
    ax2.set_xticks(np.arange(-.5, 6, 1), minor=True)
    ax2.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=0.95)
    ax2.tick_params(which="minor", bottom=False, left=False)
    retained = int(np.sum(state == 1))
    removed = int(np.sum(state == 2))
    ax2.set_title(f"{retained} kept  |  {removed} removed",
                  fontsize=8.05, color=INK, pad=5)

# Distinct legend: negative/positive weight vs. structural presence.
cax = fig.add_axes([0.914, 0.49, 0.014, 0.32])
cbar = fig.colorbar(image, cax=cax)
cbar.ax.tick_params(labelsize=7.5, length=2)
cbar.set_label("Signed weight (symlog)", fontsize=8, color=INK)
fig.legend(handles=[Patch(facecolor=NONE, edgecolor="#BFC8D3", label="Absent in intact network"),
                    Patch(facecolor=CYAN, edgecolor="none", label="Retained block"),
                    Patch(facecolor=PINK, edgecolor="none", label="Removed block")],
           loc="lower center", bbox_to_anchor=(0.48, 0.069), ncol=3,
           frameon=False, fontsize=8, handlelength=1.5, columnspacing=1.5)
fig.text(0.49, 0.035, "Weights: seed 100, shared symlog scale; block masks follow implemented partitions.",
         ha="center", va="bottom", fontsize=8, color=MUTED)
fig.savefig(TARGET, format="svg", facecolor="white")
print("FIGURE 1 SVG:", TARGET)
print("Active directed blocks:", [int((m == 1).sum()) for m in statuses])
print("Blocks removed:", [int((m == 2).sum()) for m in statuses])
plt.show()
