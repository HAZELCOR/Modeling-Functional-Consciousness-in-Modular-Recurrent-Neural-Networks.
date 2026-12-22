#!/usr/bin/env python3
"""H9: figures from verified seed-level results; no synthetic data or inference.

Input CSV required columns:
  seed, intervention, level, C, pci
intervention values: inhibition, disconnection
level: numerical intervention intensity, 0 = control, >0 = intervention
Each intervention must contain exactly one control row (level=0) per seed.
An intervention level must contain exactly one row for every control seed.

Run:
  python3 H9_figuras_validacion.py --input H9_seed_results.csv --outdir H9_Figuras
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REQUIRED = ('seed', 'intervention', 'level', 'C', 'pci')
INTERVENTIONS = {'inhibition': 'Inhibitory potentiation',
                 'disconnection': 'Intermodular disconnection'}
COLORS = {'C': '#00B9D5', 'pci': '#E000A7'}

def read_and_validate(path):
    df = pd.read_csv(path)
    missing = set(REQUIRED).difference(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if df.empty:
        raise ValueError('Input has no rows.')
    df = df.loc[:, REQUIRED].copy()
    if df.isna().any().any():
        raise ValueError('Missing values in required fields.')
    df['intervention'] = df['intervention'].astype(str).str.strip()
    unknown = set(df['intervention']) - set(INTERVENTIONS)
    if unknown:
        raise ValueError(f'Unknown interventions: {sorted(unknown)}')
    for col in ('level', 'C', 'pci'):
        df[col] = pd.to_numeric(df[col], errors='raise')
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f'Nonfinite values in {col}.')
    if (df['level'] < 0).any():
        raise ValueError('Intervention levels cannot be negative.')
    if (df[['C', 'pci']] < 0).any().any():
        raise ValueError('C and pci must be nonnegative; inspect definitions.')
    if df.duplicated(['seed', 'intervention', 'level']).any():
        raise ValueError('Duplicate seed × intervention × level rows.')
    for intervention, group in df.groupby('intervention'):
        baseline = group.loc[group.level == 0]
        if baseline.empty:
            raise ValueError(f'{intervention}: missing level=0 controls.')
        control_seeds = set(baseline.seed)
        if len(control_seeds) < 2:
            raise ValueError(f'{intervention}: at least two paired seeds required.')
        for level, part in group.groupby('level'):
            if set(part.seed) != control_seeds:
                raise ValueError(f'{intervention}, level={level}: unpaired seeds.')
        if not (group.level > 0).any():
            raise ValueError(f'{intervention}: no intervention levels.')
    return df

def paired_changes(group, metric):
    base = group.loc[group.level == 0, ['seed', metric]].rename(
        columns={metric: 'baseline'})
    treated = group.loc[group.level > 0, ['seed', 'level', metric]]
    paired = treated.merge(base, on='seed', how='left', validate='many_to_one')
    paired['difference'] = paired[metric] - paired['baseline']
    return paired

def plot_intervention(group, intervention, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)
    fig.suptitle(INTERVENTIONS[intervention], fontsize=12)
    for i, metric in enumerate(('C', 'pci')):
        ax = axes[i]
        changes = paired_changes(group, metric)
        summary = changes.groupby('level', sort=True)['difference'].agg(['mean', 'std', 'count'])
        levels = summary.index.to_numpy(dtype=float)
        means = summary['mean'].to_numpy(dtype=float)
        for _, seed_data in changes.groupby('seed'):
            seed_data = seed_data.sort_values('level')
            ax.plot(seed_data.level, seed_data.difference, color=COLORS[metric],
                    alpha=0.13, linewidth=0.8)
        ax.plot(levels, means, '-o', color=COLORS[metric], linewidth=2,
                markersize=4, label='Mean paired change')
        ax.axhline(0, color='#555555', linewidth=0.9, linestyle='--')
        ax.set_xlabel('Intervention level (protocol units)')
        ax.set_ylabel(f'{metric.upper() if metric == "pci" else metric} − paired control')
        ax.set_title(f'({chr(97+i)}) {"Complexity index C" if metric == "C" else "Perturbational complexity"}',
                     fontsize=10)
        ax.grid(axis='y', alpha=0.2)
        ax.legend(loc='best', fontsize=7, frameon=False)
    out = outdir / f'H9_{intervention}_paired_changes.svg'
    fig.savefig(out, format='svg', bbox_inches='tight', metadata={'Creator': 'H9 verified-data plotter'})
    plt.close(fig)
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--outdir', default=Path('H9_Figuras'), type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f'Input file not found: {args.input}')
    df = read_and_validate(args.input)
    args.outdir.mkdir(parents=True, exist_ok=True)
    generated = []
    for intervention, group in df.groupby('intervention', sort=True):
        generated.append(plot_intervention(group, intervention, args.outdir))
    print('Validation passed: paired data, finite values, unique keys.')
    print(f'Input observations: {len(df)}')
    for out in generated:
        print(f'Saved: {out}')
    print('No p-values or hypothesis-confirmation claims were computed.')

if __name__ == '__main__':
    main()
