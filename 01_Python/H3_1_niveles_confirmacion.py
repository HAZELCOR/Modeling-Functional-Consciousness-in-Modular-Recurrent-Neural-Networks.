"""H3 confirmatory candidate: operational k1..k7, k_mean and hierarchical L.

Requires the unmodified project files cmodel.py, levels.py and experiments.py.
Works from the root Proyecto_IEEE and uses the 27 conditions implemented by
experiments.conditions_for('confirm'); DOES NOT claim to reproduce the 31
conditions reported by a previous manuscript.

The existing levels.py contains choices of reward mapping and decoding that
should be reviewed against Section III-H before a publication claim.
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone

from cmodel import ModelConfig, initialize_weights
from experiments import with_condition, conditions_for
from levels import cognitive_indicators


def main():
    p = argparse.ArgumentParser(description='H3 operational-level confirmatory runner')
    p.add_argument('--out', default='02_Data/H3')
    p.add_argument('--profile', choices=['smoke', 'confirm'], default='smoke')
    p.add_argument('--seeds', nargs='*', type=int)
    p.add_argument('--conditions', nargs='*')
    p.add_argument('--ntrain', type=int)
    p.add_argument('--ntest', type=int)
    p.add_argument('--tau', type=float, default=0.25)
    a = p.parse_args()
    cfg=ModelConfig(d=8)
    default_seeds=[100,101] if a.profile=='smoke' else list(range(100,120))
    seeds=default_seeds if a.seeds is None else a.seeds
    conds=(['baseline','split_A'] if a.profile=='smoke' else conditions_for('confirm')) if a.conditions is None else a.conditions
    ntrain=a.ntrain if a.ntrain is not None else (20 if a.profile=='smoke' else 200)
    ntest=a.ntest if a.ntest is not None else (20 if a.profile=='smoke' else 200)
    if ntrain<=0 or ntest<=0 or ntrain%2 or ntest%2:
        p.error('ntrain and ntest must be positive and even (balanced relation trials)')
    if not 0<a.tau<1: p.error('tau must lie between 0 and 1')
    if len(seeds)<1 or not conds or len(set(seeds))!=len(seeds) or len(set(conds))!=len(conds):
        p.error('Seeds and conditions must be nonempty and unique')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    csvpath=out/'levels_results.csv'
    meta=out/'h3_levels_metadata.json'
    rows=[]
    fields=['seed','condition',*[f'k{i}' for i in range(1,8)],'k_mean','k_mean_without_3_7','L','tau']
    for seed in seeds:
        W=initialize_weights(cfg,seed)
        for condition in conds:
            c,w,ablate,coupling=with_condition(cfg,W,condition)
            # IMPORTANT: same intervention as experiments.run_suite: do not
            # additionally zero ablated rows/columns of w (double intervention).
            measurements=cognitive_indicators(c,w,seed=seed,ntrain=ntrain,ntest=ntest,
                                               tau=a.tau,ablate=ablate,coupling=coupling)
            row={'seed':seed,'condition':condition,**measurements}
            rows.append(row)
            print(f'seed={seed} condition={condition} k_mean={measurements["k_mean"]:.5f} L={measurements["L"]}',flush=True)
    with csvpath.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    meta.write_text(json.dumps(dict(profile=a.profile,conditions=conds,seeds=seeds,d=8,
        ntrain=ntrain,ntest=ntest,tau=a.tau,python=platform.python_version(),
        generated_at=datetime.now(timezone.utc).isoformat(),
        level_protocol='levels.py operational candidate; verify against Section III-H',
        modifications='No extra zeroing of W on ablated modules; same with_condition as experiments.py'),indent=2),encoding='utf-8')
    print('WROTE',csvpath,'rows=',len(rows))
    print('WROTE',meta)

if __name__=='__main__':main()
