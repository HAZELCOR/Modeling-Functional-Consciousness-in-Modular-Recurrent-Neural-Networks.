#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H3 | Opción C, perfiles cognitivos por condición, exportación SVG IEEE Access.

Guardar este script en:
    Proyecto_IEEE/01_Python/H3_4_figura_computacional_IEEE_SVG.py

Ejecutar desde la carpeta raíz Proyecto_IEEE (macOS / Visual Studio Code):
    ./.venv311/bin/python 01_Python/H3_4_figura_computacional_IEEE_SVG.py

Datos originales (solo lectura): 02_Data/H3/levels_results.csv
Salida: 02_Data/H3/Resultados_Python/
        H3_Figura_Computacional_Perfiles_IEEE_181mm.svg

El script comprueba que la seleccion de condiciones no incluya ge_1.0, y no ejecuta un experimento nuevo ni modifica los índices, las ecuaciones,
los CSV ni los resultados estadísticos. Los marcadores muestran medias de 20
semillas; las barras de error corresponden a ±1 desviación estándar muestral,
limitadas al rango válido [0,1]. El umbral de referencia es tau=0.25.

SVG es un archivo de trabajo vectorial. Según la plantilla IEEE Access de abril
2024, para entrega editorial individual se especifican EPS, PDF, PS, TIFF o PNG;
convertir SVG a PDF/EPS si corresponde antes del envío.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from datetime import datetime
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

WIDTH_MM = 181
HEIGHT_MM = 112
TAU = 0.25  # Valor original: no modificar
SEEDS = set(range(100, 120))
INDICATORS = [f'k{i}' for i in range(1, 8)]
FILENAME = 'H3_Figura_Computacional_Perfiles_IEEE_181mm.svg'
CONDITIONS = [
    ('baseline', 'Intact model', '#00A9CE'),
    ('ablate_3', 'M3 ablation', '#E80083'),
    ('split_B', 'Partition B', '#72AB00'),
    ('ge_2.0', 'Excitatory gain 2.0', '#8349EA'),
    ('prune_0.9', '90% pruning', '#EB7500'),
]


def select_font() -> str:
    # Preferencia por una fuente que recomienda IEEE. Contornos SVG independizan
    # la entrega de que el revisor tenga la misma fuente instalada.
    available = {f.name for f in font_manager.fontManager.ttflist}
    for family in ('Arial', 'Helvetica', 'Times New Roman', 'Liberation Sans'):
        if family in available:
            return family
    return 'DejaVu Sans'


def read_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(f'No se encontró el archivo de datos: {csv_path}')
    df = pd.read_csv(csv_path)
    needed = {'seed', 'condition', *INDICATORS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f'Faltan columnas requeridas: {sorted(missing)}')
    df['seed'] = pd.to_numeric(df['seed'], errors='raise').astype(int)
    for col in INDICATORS:
        df[col] = pd.to_numeric(df[col], errors='raise')
    for key, _, _ in CONDITIONS:
        group = df.loc[df.condition == key]
        if len(group) != 20 or set(group.seed) != SEEDS or group.seed.duplicated().any():
            raise ValueError(f'{key}: se requieren exactamente 20 semillas únicas (100–119)')
        vals = group[INDICATORS].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals < 0).any() or (vals > 1).any():
            raise ValueError(f'{key}: k1–k7 deben tener valores finitos en [0,1]')
    # Las condiciones graficadas son cinco configuraciones distintas.
    if any(k=='ge_1.0' for k,_,_ in CONDITIONS):
        raise ValueError('No se debe duplicar baseline con ge_1.0')
    if 'tau' in df.columns:
        tau_values = pd.to_numeric(df['tau'], errors='coerce').dropna().to_numpy()
        if len(tau_values) and not np.allclose(tau_values, TAU, rtol=0, atol=1e-12):
            raise ValueError('El archivo contiene un umbral diferente de tau=0.25')
    return df


def draw(df: pd.DataFrame, output: Path, overwrite: bool = False) -> None:
    if output.exists() and not overwrite:
        raise FileExistsError(f'Archivo existente (no se sobrescribe): {output}\n'
                              'Usa --overwrite solo si deseas reemplazarlo.')
    plt.rcParams.update({
        'font.family': select_font(),
        'svg.fonttype': 'path',
        'font.size': 8,
        'axes.labelsize': 8.5,
        'axes.titlesize': 8.2,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'axes.linewidth': 0.55,
        'savefig.facecolor': 'white',
    })
    ink, muted, grid = '#17233C', '#526075', '#E0E5EC'
    x = np.arange(1, 8)
    fig, axs = plt.subplots(1, 5, figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4),
                            sharey=True, facecolor='white', gridspec_kw={'wspace': 0.20})
    # Adecuación a página completa: tipografía ~8 pt y 181 mm de ancho.
    fig.subplots_adjust(left=0.078, right=0.994, bottom=0.238, top=0.835)
    for i, (ax, (name, label, color)) in enumerate(zip(axs, CONDITIONS)):
        block = df.loc[df['condition'] == name, INDICATORS]
        mean = block.mean(axis=0).to_numpy()
        sd = block.std(axis=0, ddof=1).to_numpy()
        lower = np.minimum(sd, mean)
        upper = np.minimum(sd, 1 - mean)
        ax.axhline(TAU, color=muted, linestyle=(0, (4, 2.7)), linewidth=1.05, zorder=2)
        # Tallo desde cero, punto de media y barra de dispersión con topes.
        ax.vlines(x, 0, mean, lw=2.9, color=color, alpha=0.95, zorder=3)
        ax.errorbar(x, mean, yerr=np.vstack([lower, upper]), fmt='none',
                    ecolor=ink, elinewidth=0.85, capsize=2.0, capthick=0.8, zorder=4)
        ax.scatter(x, mean, s=29, c=color, edgecolors='white', linewidths=.62, zorder=5)
        ax.set_title(label, color=ink, fontweight='bold', pad=9)
        ax.set_xlim(.35, 7.65)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(x)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.tick_params(axis='both', length=0, pad=3.5, colors=ink)
        ax.grid(axis='y', color=grid, lw=.55, zorder=1)
        ax.set_axisbelow(True)
        for side in ('top', 'left', 'right'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(grid)
        if i == 0:
            ax.set_ylabel('Cognitive indicator score', color=ink, labelpad=7)
    fig.text(0.53, 0.145, r'Cognitive indicator ($\kappa_1$–$\kappa_7$)', ha='center',
             color=ink, fontsize=8.5)
    fig.text(0.53, 0.083, 'Mean ± 1 SD (20 matched seeds)     ·     Dashed line: τ = 0.25',
             ha='center', color=muted, fontsize=8)
    # Sin bbox_inches='tight': la medida vectorial se mantiene exactamente.
    fig.savefig(output, format='svg', facecolor='white', transparent=False)
    plt.close(fig)


def verify_svg(path: Path) -> None:
    root = ET.parse(path).getroot()
    width, height = root.attrib.get('width', ''), root.attrib.get('height', '')
    a, b = float(width.removesuffix('pt')), float(height.removesuffix('pt'))
    if abs(a * 25.4 / 72 - WIDTH_MM) > .02 or abs(b * 25.4 / 72 - HEIGHT_MM) > .02:
        raise RuntimeError(f'Dimensiones incorrectas de SVG: {width} x {height}')
    if path.stat().st_size < 4000:
        raise RuntimeError('El SVG parece incompleto')


def main() -> None:
    parser = argparse.ArgumentParser(description='Exportar figura H3 opción C (SVG IEEE Access)')
    # El usuario autorizo la sustitucion; se respalda el SVG previo en la misma carpeta.
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    csv = project / '02_Data' / 'H3' / 'levels_results.csv'
    dst = project / '02_Data' / 'H3' / 'Resultados_Python'
    df = read_data(csv)
    dst.mkdir(parents=True, exist_ok=True)
    output = dst / FILENAME
    if output.exists():
        backup = output.with_name(output.name + ".bak_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.copy2(output, backup)
        print(f"Respaldo: {backup}")
    draw(df, output, overwrite=True)
    verify_svg(output)
    print('CORRECTO — H3 opción C, figura vectorial SVG validada')
    print(f'Fuente: {csv}')
    print('Semillas: 100–119 (n=20) por condición; 5 condiciones')
    print('Indicadores: κ1–κ7 | umbral original τ=0.25')
    print(f'Dimensiones físicas: {WIDTH_MM} × {HEIGHT_MM} mm (dos columnas IEEE Access)')
    print(f'Figura guardada en: {output}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
