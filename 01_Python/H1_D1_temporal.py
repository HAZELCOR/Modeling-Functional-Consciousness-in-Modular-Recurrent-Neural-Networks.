from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from cmodel import ModelConfig, MODULES, initialize_weights, make_patterns, run_trials

cfg = ModelConfig(d=8)
seed = 100
n_ensayos = 64
amplitud = 0.8

assert tuple(MODULES) == (
	"perception", "memory", "global_workspace",
	"self_model", "evaluation", "action"
)
assert n_ensayos % 4 == 0

font_manager.fontManager = font_manager._load_fontmanager(try_read_cache=False)

fuentes = [
	f for f in font_manager.fontManager.ttflist
	if f.name.lower() == "times new roman" and f.style == "normal"
]
if not fuentes:
	raise RuntimeError("Times New Roman no está disponible en el Mac.")

plt.rcParams.update({
	"font.family": "Times New Roman",
	"mathtext.fontset": "stix",
	"font.size": 9,
	"axes.labelsize": 9,
	"xtick.labelsize": 8,
	"ytick.labelsize": 8,
	"svg.fonttype": "none",
	"axes.unicode_minus": False
})

W = initialize_weights(cfg, seed)
patrones = make_patterns(cfg.d, seed + 500)
etiquetas = np.tile(np.arange(4), n_ensayos // 4)
amplitudes = np.full(n_ensayos, amplitud)
semilla_ruido = seed + 400000

completo = run_trials(
	cfg, W, etiquetas, amplitudes, patrones, semilla_ruido
)

ablacion = run_trials(
	cfg, W, etiquetas, amplitudes, patrones,
	semilla_ruido, ablate=2
)

assert completo.shape == (64, 70, 6, 8)
assert ablacion.shape == completo.shape
assert np.all(ablacion[:, :, 2, :] == 0)
assert np.isfinite(completo).all()
assert np.isfinite(ablacion).all()

actividad_completo = np.linalg.norm(completo, axis=-1) / np.sqrt(cfg.d)
actividad_ablacion = np.linalg.norm(ablacion, axis=-1) / np.sqrt(cfg.d)

seleccion = [
	(0, "M1 · Perception", "(a)"),
	(2, "M3 · Global workspace", "(b)"),
	(5, "M6 · Action", "(c)")
]

AZUL = "#087DFF"
FUCSIA = "#F00075"
VIOLETA_CLARO = "#E9DCFF"
GRIS = "#738297"
TINTA = "#17263C"

fig, ejes = plt.subplots(
	1, 3,
	figsize=(181 / 25.4, 83 / 25.4),
	facecolor="white"
)

fig.subplots_adjust(
	left=0.095,
	right=0.985,
	top=0.76,
	bottom=0.30,
	wspace=0.34
)

tiempo = np.arange(cfg.n_steps)

for ax, (indice, nombre, letra) in zip(ejes, seleccion):
	ax.axvspan(
		cfg.stimulus_start - 0.5,
		cfg.stimulus_end - 0.5,
		facecolor=VIOLETA_CLARO,
		alpha=0.74,
		linewidth=0,
		zorder=0
	)

	for valores, color, estilo in [
		(actividad_completo, AZUL, "-"),
		(actividad_ablacion, FUCSIA, "--")
	]:
		serie = valores[:, :, indice]
		media = np.mean(serie, axis=0)
		q25, q75 = np.quantile(serie, [0.25, 0.75], axis=0)

		ax.fill_between(
			tiempo,
			q25,
			q75,
			facecolor=color,
			alpha=0.15,
			linewidth=0,
			zorder=1
		)

		ax.plot(
			tiempo,
			media,
			color=color,
			linestyle=estilo,
			linewidth=1.65,
			zorder=3
		)

	ymax = max(
		np.max(actividad_completo[:, :, indice]),
		np.max(actividad_ablacion[:, :, indice]),
		0.05
	) * 1.08

	ax.set_xlim(0, 69)
	ax.set_ylim(0, ymax)
	ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
	ax.set_title(nombre, fontsize=9, fontweight="bold", pad=8)
	ax.set_xlabel("Simulation step", fontsize=8.5, labelpad=5)

	ax.grid(
		axis="y",
		color="#E3E9F0",
		linewidth=0.48
	)

	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)
	ax.spines["left"].set_color(GRIS)
	ax.spines["bottom"].set_color(GRIS)

	ax.tick_params(
		axis="both",
		colors=TINTA,
		length=2.5,
		width=0.65,
		pad=3
	)

	ax.text(
		0.5,
		-0.34,
		letra,
		transform=ax.transAxes,
		ha="center",
		va="top",
		fontsize=8,
		fontweight="normal",
		color=TINTA,
		clip_on=False
	)

ejes[0].set_ylabel(
	"Normalized module activity",
	fontsize=8.5,
	labelpad=5
)

leyenda = [
	Line2D(
		[0], [0],
		color=AZUL,
		linewidth=1.8,
		label="Complete model"
	),
	Line2D(
		[0], [0],
		color=FUCSIA,
		linewidth=1.8,
		linestyle="--",
		label="M3 ablation"
	),
	Patch(
		facecolor=VIOLETA_CLARO,
		edgecolor="none",
		label="Stimulus window"
	)
]

fig.legend(
	handles=leyenda,
	loc="upper center",
	bbox_to_anchor=(0.5, 0.97),
	ncol=3,
	frameon=False,
	fontsize=8.5,
	columnspacing=1.8,
	handlelength=2.2
)

print("\nD1 — VERIFICACION")
print("Semilla:", seed)
print("Ensayos por condicion:", n_ensayos)
print("Amplitud:", amplitud)
print("Dimensiones:", completo.shape)
print("M3 ablacionado:", np.abs(ablacion[:, :, 2, :]).max())
print("Paneles: (a) M1, (b) M3, (c) M6")
print("Lineas: medias de 64 ensayos")
print("Bandas: percentiles 25 y 75, no intervalos de confianza")
print("Ejemplo mecanistico de una sola semilla")

salida = Path(__file__).resolve().parent.parent / "03_Figuras" / "H1"
salida.mkdir(parents=True, exist_ok=True)

archivo = salida / "H1_D1_temporal.svg"
fig.savefig(
	archivo,
	format="svg",
	facecolor="white",
	bbox_inches="tight"
)

print("SVG GUARDADO:", archivo.resolve())

plt.show()
