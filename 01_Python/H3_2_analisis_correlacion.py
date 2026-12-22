"""H3: condition-level Spearman correlations (no seed pseudoreplication).

Reads experiment_results.csv and levels_results.csv from the same H3 folder.
Outputs editable CSV tables + report. Does NOT infer replication from pooled
seed-condition observations, nor treat correlations as causal evidence.
"""
from __future__ import annotations
import argparse,csv,json,warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr, rankdata

METRICS=['k_mean','L','k_mean_without_3_7']
MEASURES=['C','Cg']

def read_data(path, fields):
    with path.open(newline='',encoding='utf-8-sig') as h:
        rows=list(csv.DictReader(h))
    if not rows or any(not all(field in r for field in fields) for r in rows):
        raise ValueError(f'Missing columns/rows in {path}. Expected: {fields}')
    index={}
    for r in rows:
        k=(int(r['seed']),r['condition'])
        if k in index:raise ValueError(f'Duplicate seed and condition in {path}: {k}')
        index[k]=r
    return index

def correlation(x,y):
    if len(set(x))<2 or len(set(y))<2:return float('nan')
    return float(spearmanr(x,y).statistic)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',default='02_Data/H3')
    ap.add_argument('--iterations',type=int,default=10000)
    ap.add_argument('--rng-seed',type=int,default=20261117)
    ap.add_argument('--min-conditions',type=int,default=6)
    a=ap.parse_args()
    if a.iterations<1000:ap.error('at least 1000 resamples/permutations')
    folder=Path(a.folder)
    x=read_data(folder/'experiment_results.csv',['seed','condition','C','Cg'])
    y=read_data(folder/'levels_results.csv',['seed','condition',*METRICS,*[f'k{i}' for i in range(1,8)]])
    if set(x)!=set(y):
        missing_levels=sorted(set(x)-set(y));missing_C=sorted(set(y)-set(x))
        raise ValueError(f'FILES DO NOT MATCH. Missing level rows: {missing_levels[:8]}; missing C rows: {missing_C[:8]}')
    conds=sorted({condition for seed,condition in x})
    seeds=sorted({seed for seed,condition in x})
    for cond in conds:
        actual={seed for seed,condition in x if condition==cond}
        if actual!=set(seeds):raise ValueError(f'Incomplete matched seed group {cond}; missing={set(seeds)-actual}')
    if len(conds)<a.min_conditions:
        raise ValueError(f'Too few conditions ({len(conds)}). This is a smoke test, not an inferential H3 dataset.')
    for values in list(x.values()):
        for v in MEASURES:
            if not np.isfinite(float(values[v])):raise ValueError('Missing C/Cg numeric values')
    for values in list(y.values()):
        for v in METRICS:
            if not np.isfinite(float(values[v])):raise ValueError('Missing k/L numeric values')
    # An observation is one condition mean; seeds are repeated within conditions.
    condition_rows=[]
    for condition in conds:
        r={'condition':condition,'n_seeds':len(seeds)}
        for m in MEASURES:r[m]=float(np.mean([float(x[(seed,condition)][m]) for seed in seeds]))
        for m in METRICS:r[m]=float(np.mean([float(y[(seed,condition)][m]) for seed in seeds]))
        for j in range(1,8):r[f'k{j}']=float(np.mean([float(y[(seed,condition)][f"k{j}"]) for seed in seeds]))
        condition_rows.append(r)
    output=folder/'H3_medias_por_condicion.csv'
    with output.open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=condition_rows[0]);w.writeheader();w.writerows(condition_rows)
    R=np.random.default_rng(a.rng_seed)
    n=len(conds)
    result=[]
    for measure in MEASURES:
        for metric in METRICS:
            xx=np.array([r[measure] for r in condition_rows])
            yy=np.array([r[metric] for r in condition_rows])
            rho=correlation(xx,yy)
            if not np.isfinite(rho):
                result.append(dict(index=measure,level=metric,n_conditions=n,rho='NA',p_permutation='NA',ci95_lo='NA',ci95_hi='NA',note='constant outcome'));continue
            # Two-sided permutation across the independent CONDITION means.
            exceed=0
            for _ in range(a.iterations):
                if abs(correlation(xx,R.permutation(yy)))>=abs(rho)-1e-14:exceed+=1
            p=(exceed+1)/(a.iterations+1)
            bs=[]
            for _ in range(a.iterations):
                ix=R.integers(0,n,size=n)
                v=correlation(xx[ix],yy[ix])
                if np.isfinite(v):bs.append(v)
            lo,hi=np.quantile(bs,[.025,.975]) if bs else (float('nan'),float('nan'))
            result.append(dict(index=measure,level=metric,n_conditions=n,
                               rho=round(rho,6),p_permutation=round(p,7),
                               ci95_lo=round(float(lo),6),ci95_hi=round(float(hi),6),
                               note='Spearman across condition means; 95% condition-resampling percentile CI'))
    # H3's TWO original endpoints are C vs k_mean and C vs L.
    # Holm correction applies to the two prespecified permutation p-values.
    # Other metrics (Cg, omission of k3/k7) remain descriptive sensitivity analyses.
    primary=[r for r in result if r['index']=='C' and r['level'] in ('k_mean','L')]
    if len(primary)!=2:raise RuntimeError('H3 primary family must contain exactly two endpoints')
    primary_order=sorted(primary,key=lambda r:float(r['p_permutation']) if r['p_permutation']!='NA' else 1)
    prev=0.0
    for i,r in enumerate(primary_order):
        if r['p_permutation']=='NA':r['p_holm_H3']='NA';continue
        pvalue=float(r['p_permutation'])
        adjusted=max(prev,min(1.0,(2-i)*pvalue))
        r['p_holm_H3']=round(adjusted,7);prev=adjusted
    for r in result:
        if 'p_holm_H3' not in r:r['p_holm_H3']='not primary'
    outf=folder/'H3_correlaciones_inferencia_por_condicion.csv'
    with outf.open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=result[0]);w.writeheader();w.writerows(result)
    # Threshold sensitivity is descriptive; no multicomparison tests are invented.
    thresholds=[.10,.15,.20,.25,.30,.35,.40,.45,.50]
    sens=[]
    for tau in thresholds:
        meanL=[];meanC=[]
        for condition in conds:
            ll=[]
            for seed in seeds:
                vals=np.array([float(y[(seed,condition)][f'k{i}']) for i in range(1,8)])
                passed=np.cumprod(vals>=tau)
                ll.append(int(np.sum(passed)))
            meanL.append(float(np.mean(ll)))
            meanC.append(float(np.mean([float(x[(seed,condition)]['C']) for seed in seeds])))
        sens.append({'tau':tau,'n_conditions':n,'rho_C_L':correlation(meanC,meanL)})
    with (folder/'H3_sensibilidad_umbral.csv').open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=sens[0]);w.writeheader();w.writerows(sens)
    print('Condition-level results:')
    for r in result:print(r)
    print('Threshold sensitivity:',sens)
    print('Saved:',output,outf,folder/'H3_sensibilidad_umbral.csv')
    print('STATUS: These correlations describe the present',n,'conditions; inference is condition-level with two H3 primary Holm-adjusted tests.')
    if n!=31: print('CAUTION: This condition set does not reproduce the 31-condition design described in the earlier article.')
if __name__=='__main__':main()
