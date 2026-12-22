#!/usr/bin/env python3
"""H7 — análisis preliminar, reproducible y NO confirmatorio (H1 y H5).
Lee CSV existentes; no altera, entrena ni simula modelos. Utiliza semillas como unidad.
Las variantes causales de integración NO se reconstruyen desde estos CSV.
Ejemplo:
python H7_01_sensibilidad_preliminar.py \
 --h1 H1_resultados.csv --h5 H5_resultados.csv \
 --out H7_preliminar --n-weights 500
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PHI_GRID=(0.1,0.2,0.35,0.5,0.75,1.0)
LEVELS=(0.3,0.5,0.7,0.8,0.9,0.95)
REQUIRED={'seed','condition','phi','c1','c1_ratio','c2','c3','c4','c5','accuracy'}
BASE_PHI=0.35

def read_file(path, family):
    df=pd.read_csv(path)
    absent=REQUIRED-set(df.columns)
    if absent: raise ValueError(f'{family}: faltan columnas {sorted(absent)}')
    if df[list(REQUIRED)].isna().any().any(): raise ValueError(f'{family}: hay datos faltantes')
    if df.duplicated(['seed','condition']).any(): raise ValueError(f'{family}: filas duplicadas')
    seeds=sorted(df.seed.unique())
    expected=['baseline','ablate_3'] if family=='H1' else ['baseline']+[f'prune_{v}' for v in LEVELS]
    if len(seeds)!=20:raise ValueError(f'{family}: se esperaban 20 semillas; hay {len(seeds)}')
    for seed in seeds:
        if set(df[df.seed==seed].condition)!=set(expected):
            raise ValueError(f'{family}: condiciones incompletas en semilla {seed}')
    return df.sort_values(['seed','condition']).reset_index(drop=True)

def recompute(df, phi0, integration, weights):
    if integration=='normalized':
        c1=-np.expm1(-df.phi.to_numpy(dtype=float)/phi0)
        c1=np.clip(c1,0,1)
    elif integration=='ratio':
        c1=df.c1_ratio.to_numpy(dtype=float)
    else:raise ValueError(integration)
    ck=np.column_stack([c1]+[df[c].to_numpy(dtype=float) for c in ['c2','c3','c4','c5']])
    return np.clip(ck,0,1) @ weights

def paired_test(difference, alternative):
    if np.max(np.abs(difference))<=1e-14: return 1.0
    return float(wilcoxon(difference, alternative=alternative, zero_method='wilcox',
                          correction=True, method='approx').pvalue)

def holm(p):
    p=np.array(p,float); order=np.argsort(p); out=np.empty(len(p))
    vals=np.maximum.accumulate(np.minimum(1,p[order]*(len(p)-np.arange(len(p)))))
    out[order]=vals
    return out

def analyze_h1(df,c):
    tmp=df.assign(C_variant=c)
    p=tmp.pivot(index='seed',columns='condition',values=['c2','C_variant','accuracy'])
    outcomes=['c2','C_variant','accuracy']; ds=[]
    for m in outcomes:
        d=(p[m]['baseline']-p[m]['ablate_3']).to_numpy(float)
        ds.append((m, float(np.mean(d)), paired_test(d,'two-sided')))
    padj=holm([v[2] for v in ds])
    positive=[(v[1]>0 and padj[i]<0.05) for i,v in enumerate(ds)]
    return {'h1_supported':bool(all(positive)), 'h1_C_mean_loss':ds[1][1],
            'h1_C_holm':float(padj[1]),'h1_c2_holm':float(padj[0]),
            'h1_accuracy_holm':float(padj[2])}

def analyze_h5(df,c):
    tmp=df.assign(C_variant=c)
    p=tmp.pivot(index='seed',columns='condition',values=['C_variant','accuracy'])
    tests=[]
    for m in ['C_variant','accuracy']:
        for lev in LEVELS:
            d=(p[m]['baseline']-p[m][f'prune_{lev}']).to_numpy(float)
            tests.append((m,lev,float(np.mean(d)),paired_test(d,'greater')))
    padj=holm([v[3] for v in tests])
    first={}
    for m in ['C_variant','accuracy']:
        valid=[t[1] for i,t in enumerate(tests) if t[0]==m and t[2]>0 and padj[i]<0.05]
        first[m]=min(valid) if valid else None
    supported=first['C_variant'] is not None and first['accuracy'] is not None and first['C_variant']<first['accuracy']
    return {'h5_supported':bool(supported),'h5_first_C':first['C_variant'],
            'h5_first_accuracy':first['accuracy']}

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--h1',type=Path,required=True)
    a.add_argument('--h5',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--n-weights',type=int,default=500)
    a.add_argument('--weight-seed',type=int,default=20261208)
    args=a.parse_args()
    if args.n_weights<1:raise ValueError('n-weights >= 1')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('La carpeta de salida no debe contener archivos: '+str(args.out))
    h1=read_file(args.h1,'H1')
    h5=read_file(args.h5,'H5')
    # Verificación matemática de c1 y C basales, sin modificar datos.
    for name,df in [('H1',h1),('H5',h5)]:
        x=np.clip(-np.expm1(-df.phi.to_numpy(float)/BASE_PHI),0,1)
        if not np.allclose(x,df.c1.to_numpy(float),atol=5e-10):
            raise ValueError(f'{name}: c1 no coincide con phi0=0.35')
        cc=(df[['c1','c2','c3','c4','c5']].to_numpy(float)).mean(axis=1)
        if not np.allclose(cc,df.C.to_numpy(float),atol=5e-10):
            raise ValueError(f'{name}: C no coincide con media aritmética')
    rng=np.random.default_rng(args.weight_seed)
    draws=[('equal',np.full(5,.2))]
    draws +=[(f'dirichlet_{i+1:03d}',w) for i,w in enumerate(rng.dirichlet(np.ones(5),size=args.n_weights))]
    variations=[('normalized',v) for v in PHI_GRID]+[('ratio',None)]
    records=[]
    for integration,phi0 in variations:
        for draw_id,w in draws:
            c1=recompute(h1,phi0,integration,w);c5=recompute(h5,phi0,integration,w)
            v1=analyze_h1(h1,c1);v5=analyze_h5(h5,c5)
            records.append({'integration':integration,'phi0':phi0,'weight_id':draw_id,
                            **{f'lambda{i+1}':float(x) for i,x in enumerate(w)},**v1,**v5})
    args.out.mkdir(parents=True,exist_ok=False)
    detail=pd.DataFrame(records)
    detail.to_csv(args.out/'H7_preliminar_H1_H5_detalle.csv',index=False)
    group=(detail.groupby(['integration','phi0'],dropna=False)
                 .agg(configuraciones=('weight_id','size'),
                      proporcion_H1=('h1_supported','mean'),
                      proporcion_H5=('h5_supported','mean')).reset_index())
    group.to_csv(args.out/'H7_preliminar_H1_H5_resumen.csv',index=False)
    baseline=detail[(detail.integration=='normalized') & (detail.phi0==BASE_PHI)&(detail.weight_id=='equal')]
    metadata={'stage':'preliminary_nonconfirmatory','hypothesis':'H7',
              'coverage':['H1','H5'],'not_evaluated':['H2','H3','H4','causal integration'],
              'n_weights_random':args.n_weights,'additional_equal_weights':1,
              'phi_grid':PHI_GRID,'integration_variants':['normalized','ratio'],
              'aggregation':'weighted arithmetic ONLY','weight_distribution':'Dirichlet(1,1,1,1,1)',
              'weight_seed':args.weight_seed,'source_sha256':{'H1':sha256(args.h1),'H5':sha256(args.h5)},
              'baseline_equal':baseline.to_dict('records'),
              'warning':'No usar estos resultados para confirmar o refutar H7: análisis parcial de sensibilidad, sin H2-H4 ni variante causal, y sin ajuste global de multiplicidad sobre toda la malla.'}
    (args.out/'H7_preliminar_protocolo_y_limites.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    print('Archivos generados:',args.out)
    print('Configuraciones:',len(detail))
    print('BASE:',baseline[['h1_supported','h5_supported','h5_first_C','h5_first_accuracy']].to_dict('records'))
    print(group.to_string(index=False))

if __name__=='__main__':
    main()
