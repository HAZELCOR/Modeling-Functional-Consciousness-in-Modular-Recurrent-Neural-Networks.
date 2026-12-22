#!/usr/bin/env python3
"""Adapt experiment_results.csv to H9_figuras_validacion.py schema.

Only real rows are copied. Baseline is duplicated by reference for each
intervention, because both intervention series use the same baseline condition.
No simulation, imputation, aggregation or p-value calculation is performed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = {'seed', 'condition', 'C', 'pci'}

def prepare(source):
    data = pd.read_csv(source)
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if data.duplicated(['seed', 'condition']).any():
        raise ValueError('Duplicated seed/condition pairs; specify a unique dimension/run first')
    baseline = data.loc[data.condition == 'baseline'].copy()
    if baseline.empty:
        raise ValueError('No baseline observations')
    results = []
    for intervention, prefix in [('inhibition', 'gi_'), ('disconnection', 'coupling_')]:
        subset = data.loc[data.condition.astype(str).str.startswith(prefix)].copy()
        if subset.empty:
            raise ValueError(f'No intervention observations: {prefix}')
        control = baseline[['seed', 'C', 'pci']].copy()
        control['intervention'] = intervention
        control['level'] = 0.0
        results.append(control)
        try:
            raw = subset.condition.astype(str).str[len(prefix):].astype(float)
        except ValueError as exc:
            raise ValueError(f'Invalid intervention condition: {prefix}') from exc
        # Inhibition uses g_i; disconnection uses fraction of lost coupling.
        level = raw if intervention == 'inhibition' else 1.0 - raw
        if (level <= 0).any():
            raise ValueError(f'Invalid nonintervention condition in {prefix}')
        part = subset[['seed', 'C', 'pci']].copy()
        part['intervention'] = intervention
        part['level'] = level.to_numpy()
        results.append(part)
    out = pd.concat(results, ignore_index=True)[['seed', 'intervention', 'level', 'C', 'pci']]
    if out[['seed', 'intervention', 'level', 'C', 'pci']].isna().any().any():
        raise ValueError('Missing C or PCI: run with --with-pci, do not impute')
    if not np.isfinite(out[['level', 'C', 'pci']].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite metrics')
    for name, group in out.groupby('intervention'):
        seeds = set(group.loc[group.level == 0, 'seed'])
        for level, subset in group.groupby('level'):
            if set(subset.seed) != seeds:
                raise ValueError(f'{name}, level={level}: incomplete paired seeds')
    if out.duplicated(['seed', 'intervention', 'level']).any():
        raise ValueError('Duplicate intervention/level/seed')
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('H9_seed_results.csv'))
    args = parser.parse_args()
    out = prepare(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f'Validated {len(out)} real observations. Saved {args.output}')

if __name__ == '__main__':
    main()
