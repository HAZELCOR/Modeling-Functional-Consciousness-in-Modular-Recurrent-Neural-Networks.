from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

proyecto = Path(__file__).resolve().parent.parent
archivo_csv = proyecto / "02_Data" / "H1" / "H1_curvas_amplitud.csv"
salida = proyecto / "03_Figuras" / "H1"
archivo_svg = salida / "H1_E2_amplitud.svg"

if not archivo_csv.is_file():
	raise FileNotFoundError(
		f"No se encontro el archivo de datos:\n{archivo_csv}"
	)

datos = pd.read_csv(archivo_csv)

columnas = [
	"seed",
	"condition",
	"amplitude",
	"accuracy",
	"ignition"
]

assert all(columna in datos.columns for columna in columnas)
assert len(datos) == 400
assert datos["seed"].nunique() == 20
assert datos["amplitude"].nunique() == 10
assert set(datos["condition"]) == {"baseline", "ablate_3"}
assert not datos[columnas].isna().any().any()
assert not datos.duplicated(
	["seed", "condition", "amplitude"]
).any()
assert datos["accuracy"].between(0, 1).all()
assert datos["ignition"].between(0, 1).all()

semillas = sorted(datos["seed"].unique())
amplitudes = np.sort(datos["amplitude"].unique())

for condicion in ("baseline", "ablate_3"):
	subconjunto = datos[datos["condition"] == condicion]

	assert len(subconjunto) == 200

	for semilla in semillas:
		parte = subconjunto[subconjunto["seed"] == semilla]

		assert len(parte) == 10
		assert np.allclose(
			np.sort(parte["amplitude"].to_numpy()),
			amplitudes
		)

font_manager.fontManager = font_manager._load_fontmanager(
	try_read_cache=False
)

fuentes = [
	f for f in font_manager.fontManager.ttflist
	if f.name.lower() == "times new roman"
	and f.style == "normal"
]

if not fuentes:
	raise RuntimeError(
		"Times New Roman no esta disponible en el Mac."
	)

plt.rcParams.update({
	"font.family": "Times New Roman",
	"mathtext.fontset": "stix",
	"font.size": 10,
	"axes.labelsize": 10,
	"axes.titlesize": 10.5,
	"xtick.labelsize": 9,
	"ytick.labelsize": 9,
	"svg.fonttype": "none",
	"axes.unicode_minus": False
})

AZUL = "#087DFF"
FUCSIA = "#F00075"
GRIS = "#64758A"
TINTA = "#17263C"
REJILLA = "#E3E9F0"


def resumir(variable, condicion):
	parte = datos[datos["condition"] == condicion]

	tabla = parte.pivot(
		index="seed",
		columns="amplitude",
		values=variable
	)

	tabla = tabla.reindex(
		index=semillas,
		columns=amplitudes
	)

	valores = tabla.to_numpy(dtype=float)

	assert valores.shape == (20, 10)
	assert np.isfinite(valores).all()

	media = np.mean(valores, axis=0)
	q25 = np.quantile(valores, 0.25, axis=0)
	q75 = np.quantile(valores, 0.75, axis=0)

	return media, q25, q75


fig, ejes = plt.subplots(
	1,
	2,
	figsize=(181 / 25.4, 92 / 25.4),
	facecolor="white"
)

fig.subplots_adjust(
	left=0.095,
	right=0.985,
	top=0.76,
	bottom=0.29,
	wspace=0.34
)

configuracion = [
	("accuracy", "Task accuracy", "(a)"),
	("ignition", "Global ignition probability", "(b)")
]

for ax, (variable, titulo, panel) in zip(
	ejes,
	configuracion
):
	for condicion, color, estilo, marcador in [
		("baseline", AZUL, "-", "o"),
		("ablate_3", FUCSIA, "--", "s")
	]:
		media, q25, q75 = resumir(variable, condicion)

		ax.fill_between(
			amplitudes,
			q25,
			q75,
			facecolor=color,
			alpha=0.16,
			linewidth=0,
			zorder=1
		)

		ax.plot(
			amplitudes,
			media,
			color=color,
			linewidth=1.7,
			linestyle=estilo,
			marker=marcador,
			markersize=3.7,
			markerfacecolor="white",
			markeredgewidth=1.1,
			zorder=3
		)

	if variable == "accuracy":
		ax.axhline(
			0.25,
			color="#586575",
			linewidth=1.15,
			linestyle=(0, (1.2, 2.6)),
			zorder=2
		)

	ax.set_xlim(-0.025, 1.025)
	ax.set_ylim(-0.025, 1.025)
	ax.set_xticks(np.linspace(0, 1, 6))
	ax.set_yticks(np.linspace(0, 1, 5))

	ax.set_title(
		titulo,
		fontsize=10.5,
		fontweight="bold",
		pad=10
	)

	ax.set_xlabel(
		"Stimulus amplitude",
		fontsize=10,
		labelpad=6
	)

	ax.set_ylabel(
		"Proportion",
		fontsize=10,
		labelpad=6
	)

	ax.grid(
		axis="y",
		color=REJILLA,
		linewidth=0.48
	)

	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)
	ax.spines["left"].set_color(GRIS)
	ax.spines["bottom"].set_color(GRIS)

	ax.tick_params(
		axis="both",
		colors=TINTA,
		labelsize=9,
		width=0.65,
		length=2.5,
		pad=4
	)

	ax.text(
		0.5,
		-0.39,
		panel,
		transform=ax.transAxes,
		ha="center",
		va="top",
		fontsize=9,
		color=TINTA,
		clip_on=False
	)

leyenda = [
	Line2D(
		[0], [0],
		color=AZUL,
		linewidth=1.8,
		marker="o",
		markerfacecolor="white",
		markersize=4,
		label="Complete model"
	),
	Line2D(
		[0], [0],
		color=FUCSIA,
		linewidth=1.8,
		linestyle="--",
		marker="s",
		markerfacecolor="white",
		markersize=4,
		label="M3 ablation"
	),
	Line2D(
		[0], [0],
		color="#586575",
		linewidth=1.15,
		linestyle=(0, (1.2, 2.6)),
		label="Chance (25%, a)"
	)
]

fig.legend(
	handles=leyenda,
	loc="upper center",
	bbox_to_anchor=(0.5, 0.96),
	ncol=3,
	frameon=False,
	fontsize=9,
	columnspacing=1.15,
	handlelength=2.0
)

salida.mkdir(parents=True, exist_ok=True)

fig.savefig(
	archivo_svg,
	format="svg",
	facecolor="white",
	bbox_inches="tight",
	pad_inches=0.04
)

ET.parse(archivo_svg)

print("\nE2 - VERIFICACION")
print("Archivo de datos:", archivo_csv.resolve())
print("Registros:", len(datos))
print("Semillas:", len(semillas))
print("Amplitudes:", len(amplitudes))
print("Condiciones:", sorted(datos["condition"].unique()))
print("Panel (a): exactitud por amplitud")
print("Panel (b): probabilidad de ignicion por amplitud")
print("Curvas: medias entre 20 semillas")
print("Bandas: percentiles 25 y 75 entre semillas")
print("Referencia de azar: 25 % para cuatro clases")
print("Archivo SVG valido: SI")
print("SVG GUARDADO EN:")
print(archivo_svg.resolve())

plt.show()
