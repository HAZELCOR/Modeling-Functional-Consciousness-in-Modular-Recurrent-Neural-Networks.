"""H2 | Computational Fig. 3 | NEW diagnostic temporal replay (not original CSV).

Uses exactly the original model, seed range 100..119 and original partitions;
controlled diagnostic: 4 predefined stimulus classes, amplitude=1, 70 steps,
identical trial-noise RNG seeds across conditions. Heatmaps show mean ABSOLUTE
unit state across 20 seeds x 4 stimulus classes; right panels show mean module
RMS with IQR across 20 seed-level means. These are states, NOT biological
firing rates. There is no training or statistical inference in this graphic.
Place in Proyecto_IEEE/01_Python/ beside cmodel.py.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from cmodel import (ModelConfig, initialize_weights, partition_weights,
                    make_patterns, run_trials)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "02_Data" / "H2" / "Resultados_Python"
OUT.mkdir(parents=True, exist_ok=True)
TARGET = OUT / "H2_Python_Figura_3_Dinamica.svg"

CYAN, PINK, LIME = "#00C8EB", "#FF008E", "#8AF322"
INK, MUTED = "#14213A", "#607187"
MODULES = [f"M{i}" for i in range(1,7)]
font_names = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Arial" if "Arial" in font_names else "Liberation Sans" if "Liberation Sans" in font_names else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 8.3,
                     "axes.edgecolor": INK, "axes.linewidth": .6,
                     "svg.fonttype": "none", "savefig.facecolor": "white"})

cfg = ModelConfig(d=8)
seeds = list(range(100, 120))
conditions = ["Intact network", "Split A", "Split B"]
# Replicate-level data: first axis condition, second axis seed.
abs_states = np.zeros((3, 20, 6*cfg.d, cfg.n_steps), dtype=float)
module_rms = np.zeros((3, 20, 6, cfg.n_steps), dtype=float)

for seed_index, seed in enumerate(seeds):
    W0 = initialize_weights(cfg, seed)
    patterns = make_patterns(cfg.d, seed+500)
    matrices = [W0, partition_weights(W0, cfg.d, (0,1,2)),
                partition_weights(W0, cfg.d, (0,3,5))]
    labels = np.arange(4, dtype=int)   # Same four class patterns in all conditions
    amplitudes = np.ones(4, dtype=float)  # Fixed amplitude=1, existing confirmatory grid value
    for k, W in enumerate(matrices):
        # Same noise stream for matched conditions; no ablation, only partitioned W.
        states = run_trials(cfg, W, labels, amplitudes, patterns,
                            seed=seed+400000).astype(float)  # (4,70,6,8)
        abs_states[k, seed_index] = np.mean(np.abs(states), axis=0).reshape(cfg.n_steps,6*cfg.d).T
        rms_per_trial = np.sqrt(np.mean(states**2, axis=3))  # (4,70,6)
        module_rms[k, seed_index] = rms_per_trial.mean(axis=0).T

# 20 seeds remain the independent computational replicates for IQR.
mean_abs_states = abs_states.mean(axis=1)
mean_rms = module_rms.mean(axis=1)
q25 = np.quantile(module_rms, .25, axis=1)
q75 = np.quantile(module_rms, .75, axis=1)
assert mean_abs_states.shape == (3, 48, 70)
assert mean_rms.shape == (3, 6, 70)
assert np.isfinite(mean_abs_states).all()

cmap = LinearSegmentedColormap.from_list("neon_activity",
    ["#110925", "#5F27BB", "#00B8E4", "#64F8CB", "#B7FF25"], N=512)
scale = float(mean_abs_states.max())
scale_rms = float(q75.max()) * 1.11
fig, axes = plt.subplots(3, 2, figsize=(181/25.4, 149/25.4),
                         gridspec_kw={"width_ratios":[1.18, 1.00]})
fig.subplots_adjust(left=.086, right=.891, top=.927, bottom=.175,
                    hspace=.47, wspace=.27)
times = np.arange(cfg.n_steps)
selected = [(0, "M1: input", CYAN, "-"),
            (2, "M3: workspace", PINK, "--"),
            (5, "M6: action", LIME, ":")]
for row, name in enumerate(conditions):
    ax = axes[row,0]
    im = ax.imshow(mean_abs_states[row], cmap=cmap, vmin=0, vmax=scale,
                   origin="upper", aspect="auto", interpolation="nearest",
                   extent=[-.5, cfg.n_steps-.5, 47.5, -.5], rasterized=False)
    # Blocks of 8 variables, with clear module separators.
    for j in range(1,6): ax.axhline(j*cfg.d-.5, color="white", lw=.6, alpha=.85)
    ax.axvspan(cfg.stimulus_start-.5, cfg.stimulus_end-.5,
               fc="none", ec="#FFFFFF", lw=1.1, linestyle="--")
    ax.set_yticks(np.arange(6)*cfg.d + 3.5, MODULES)
    ax.tick_params(axis="both", labelsize=8, length=2)
    ax.set_title(f"({chr(97+row)}) {name} · 48 state variables", loc="left",
                 weight="bold", color=INK, fontsize=9.3, pad=5)
    if row == 2: ax.set_xlabel("Simulation step", fontsize=8.8, color=INK)
    if row == 1: ax.set_ylabel("State block (8 variables per module)", fontsize=8.5, color=INK)
    ax.set_xlim(-.5, 69.5)
    ax.set_xticks([0,10,20,30,40,50,60,69])

    ax2 = axes[row,1]
    ax2.axvspan(cfg.stimulus_start-.5, cfg.stimulus_end-.5,
                facecolor="#FCA2D9", alpha=.23, zorder=0)
    for j, label, color, ls in selected:
        ax2.fill_between(times, q25[row,j], q75[row,j],
                         color=color, alpha=.10, linewidth=0)
        ax2.plot(times, mean_rms[row,j], color=color, linewidth=1.45,
                 linestyle=ls, label=label)
    ax2.set_xlim(0,69)
    ax2.set_ylim(0, scale_rms)
    ax2.set_xticks([0,10,20,30,40,50,60,69])
    ax2.grid(axis="y", color="#DFE8F0", lw=.55)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title(f"({chr(100+row)}) Module activation profiles", loc="left",
                  weight="bold", color=INK, fontsize=9.3, pad=5)
    ax2.tick_params(axis="both", labelsize=8, length=2)
    if row == 1: ax2.set_ylabel("Module-state RMS", fontsize=8.5, color=INK)
    if row == 2: ax2.set_xlabel("Simulation step", fontsize=8.8, color=INK)

cax=fig.add_axes([.913,.28,.013,.51])
cb=fig.colorbar(im,cax=cax)
cb.ax.tick_params(labelsize=7.7,length=2)
cb.set_label("Mean absolute state",fontsize=8)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([0],[0],color=color,linewidth=2,linestyle=ls,label=label)
                    for _,label,color,ls in selected],
           loc="lower center", bbox_to_anchor=(.52,.071),
           ncol=3, fontsize=8.2, frameon=False, columnspacing=1.4)
fig.text(.5,.020,
         "Diagnostic replay: 20 seeds × 4 stimulus classes; amplitude 1.0; stimulus steps 10–14. IQR across seeds.",
         ha="center", va="center", fontsize=8.0, color=MUTED)
fig.savefig(TARGET, format="svg", facecolor="white")
print("FIGURE 3 SVG:", TARGET)
print("Input classes: 4; seeds: 20; stimulus steps: 10–14; samples per condition:",len(seeds)*4)
print("RMS module means averaged across time:",np.round(module_rms.mean(axis=(1,3)),4))
plt.show()
