#!/usr/bin/env python3
"""Conciliacion independiente de H8 con los procedimientos historicos.
No crea imagenes, no altera archivos de entrada, y mantiene separados
los criterios originales, el protocolo congelado y la sensibilidad global.
Requiere numpy, pandas, scipy y statsmodels.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
from statsmodels.stats.multitest import multipletests
DIMS=(8,12,16)
SEEDS={'H1':range(100,120),'H4':range(200,220),'H5':range(320,340)}
GAINS={'low':(.5,.75),'center':(1.,1.25,1.5),'high':(3.,3.5,4.)}
PRUNES=(.3,.5,.7,.8,.9,.95)
def holm(v):return multipletests(np.asarray(v,float),method='holm')[1]
def w(v,alt,method,continuity):
    v=np.asarray(v,float)
    if len(v)!=20 or not np.isfinite(v).all():raise ValueError('Pares invalidos')
    if np.all(v==0):return 1.
    return float(wilcoxon(v,alternative=alt,method=method,correction=continuity,zero_method='wilcox').pvalue)
def main(a):
    x=pd.read_csv(a.results); amps=pd.read_csv(a.amplitudes)
    protocol=json.loads(Path(a.protocol).read_text(encoding='utf-8'))
    meta=json.loads(Path(a.metadata).read_text(encoding='utf-8'))
    key=['hypothesis','d','seed','condition']
    if x.duplicated(key).any() or amps.duplicated(key+['amplitude']).any():raise ValueError('Claves duplicadas')
    if len(x)!=1020 or len(amps)!=10200:raise ValueError('Conteo inesperado')
    if set(x.d)!=set(DIMS):raise ValueError('Dimensiones inesperadas')
    if not np.allclose(x.C,x[['c1','c2','c3','c4','c5']].mean(axis=1),rtol=0,atol=1e-12):raise ValueError('C no coincide')
    if not (x.ntrain.eq(300)&x.n_per_amplitude.eq(60)).all():raise ValueError('Tamanos inesperados')
    if meta.get('stage')!='confirm':raise ValueError('Etapa inesperada')
    for hyp in SEEDS:
        if list(protocol['seeds'][hyp])!=list(SEEDS[hyp]):raise ValueError('Semillas fuera del protocolo')
        for d in DIMS:
            z=x[(x.hypothesis==hyp)&(x.d==d)]
            for seed in SEEDS[hyp]:
                if set(z[z.seed==seed].condition)!=set(protocol['conditions'][hyp]):raise ValueError(f'Condiciones: {hyp} {d} {seed}')
    if not amps.groupby(key).size().eq(10).all():raise ValueError('Amplitudes incompletas')
    acc=amps.sort_values('amplitude').groupby(key).tail(3).groupby(key).accuracy.mean().rename('acc_recalc').reset_index()
    ign=amps.groupby(key).ignition.mean().rename('ign_recalc').reset_index()
    q=x.merge(acc,on=key,validate='one_to_one').merge(ign,on=key,validate='one_to_one')
    erracc=float(np.max(np.abs(q.accuracy-q.acc_recalc)))
    errign=float(np.max(np.abs(q.ignition-q.ign_recalc)))
    if erracc>1e-12 or errign>1e-12:raise ValueError('Discrepancia amplitudes')
    contrasts=[]; h5=[]; thresholds=[]
    for d in DIMS:
        h1=x[(x.hypothesis=='H1')&(x.d==d)]
        for metric in ('c2','C','accuracy'):
            z=h1.pivot(index='seed',columns='condition',values=metric)
            v=z.baseline-z.ablate_3
            contrasts.append(dict(hypothesis='H1',d=d,metric=metric,contrast='baseline-ablate_3',n=len(v),n_positive=int((v>0).sum()),mean_difference=v.mean(),p_historical_style=w(v,'greater','approx',True),p_previous_script=w(v,'two-sided','approx',True),p_exact_one_sided=w(v,'greater','exact',False)))
        h4=x[(x.hypothesis=='H4')&(x.d==d)].copy()
        h4['gain']=h4.condition.str.replace('ge_','',regex=False).astype(float)
        for metric in ('C','accuracy'):
            z=h4.pivot(index='seed',columns='gain',values=metric)
            central=z[list(GAINS['center'])].mean(axis=1)
            for region in ('low','high'):
                v=central-z[list(GAINS[region])].mean(axis=1)
                contrasts.append(dict(hypothesis='H4',d=d,metric=metric,contrast='center-'+region,n=len(v),n_positive=int((v>0).sum()),mean_difference=v.mean(),p_historical_style=w(v,'greater','exact',False),p_previous_script=w(v,'two-sided','approx',True),p_exact_one_sided=w(v,'greater','exact',False)))
        z=x[(x.hypothesis=='H5')&(x.d==d)]
        zc=z.pivot(index='seed',columns='condition',values='C')
        za=z.pivot(index='seed',columns='condition',values='accuracy')
        for metric,pivot in (('C',zc),('accuracy',za)):
            for prune in PRUNES:
                v=pivot.baseline-pivot[f'prune_{prune}']
                h5.append(dict(d=d,metric=metric,prune=prune,n=len(v),mean_loss=v.mean(),p_historical_style=w(v,'greater','approx',False),p_previous_script=w(v,'greater','approx',True)))
        for seed in SEEDS['H5']:
            for threshold in (.05,.10):
                def first(pivot):
                    baseline=float(pivot.loc[seed,'baseline'])
                    if baseline<=0:raise ValueError('Baseline no positivo')
                    crossed=[p for p in PRUNES if 1-float(pivot.loc[seed,f'prune_{p}'])/baseline>=threshold-1e-12]
                    return crossed[0] if crossed else np.nan
                c,acc_=first(zc),first(za)
                outcome=('none' if np.isnan(c) and np.isnan(acc_) else 'C_first' if np.isfinite(c) and (np.isnan(acc_) or c<acc_) else 'accuracy_first' if np.isfinite(acc_) and (np.isnan(c) or acc_<c) else 'tie')
                thresholds.append(dict(d=d,seed=seed,relative_loss=threshold,C_cross=c,accuracy_cross=acc_,outcome=outcome))
    c=pd.DataFrame(contrasts)
    for col in ('p_historical_style','p_previous_script'):
        c[col+'_holm_within_d']=np.nan
        c[col+'_holm_global_hypothesis']=np.nan
        for (_,d),ix in c.groupby(['hypothesis','d']).groups.items():c.loc[ix,col+'_holm_within_d']=holm(c.loc[ix,col])
        for hyp,ix in c.groupby('hypothesis').groups.items():c.loc[ix,col+'_holm_global_hypothesis']=holm(c.loc[ix,col])
    h=pd.DataFrame(h5)
    for col in ('p_historical_style','p_previous_script'):
        h[col+'_holm_12']=np.nan
        for d,ix in h.groupby('d').groups.items():h.loc[ix,col+'_holm_12']=holm(h.loc[ix,col])
        h[col+'_holm_36']=holm(h[col])
    t=pd.DataFrame(thresholds)
    b=[]
    for (d,threshold),group in t.groupby(['d','relative_loss']):
        cfirst=int((group.outcome=='C_first').sum()); afirst=int((group.outcome=='accuracy_first').sum());ties=int((group.outcome=='tie').sum());none=int((group.outcome=='none').sum())
        b.append(dict(d=d,relative_loss=threshold,C_first=cfirst,accuracy_first=afirst,ties=ties,no_cross=none,p_non_tied=binomtest(cfirst,cfirst+afirst,alternative='greater').pvalue if cfirst+afirst else np.nan,p_ties_as_fail=binomtest(cfirst,len(group),alternative='greater').pvalue))
    b=pd.DataFrame(b)
    for col in ('p_non_tied','p_ties_as_fail'):
        b[col+'_holm_3']=np.nan
        for _,ix in b.groupby('relative_loss').groups.items():b.loc[ix,col+'_holm_3']=holm(b.loc[ix,col])
    s=[]
    for col in ('p_historical_style_holm_12','p_historical_style_holm_36','p_previous_script_holm_12','p_previous_script_holm_36'):
        for (d,metric),g in h.groupby(['d','metric']):
            valid=g[g[col]<.05]
            s.append(dict(method=col,d=d,metric=metric,first_significant_prune=valid.prune.min() if len(valid) else np.nan))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    c.to_csv(out/'H8_conciliacion_H1_H4.csv',index=False,float_format='%.15g')
    h.to_csv(out/'H8_conciliacion_H5_36.csv',index=False,float_format='%.15g')
    t.to_csv(out/'H8_conciliacion_umbrales.csv',index=False,float_format='%.15g')
    b.to_csv(out/'H8_conciliacion_binomial.csv',index=False,float_format='%.15g')
    pd.DataFrame(s).to_csv(out/'H8_conciliacion_primeras_detecciones.csv',index=False,float_format='%.15g')
    (out/'H8_conciliacion_integridad.json').write_text(json.dumps(dict(main_rows=len(x),amplitude_rows=len(amps),accuracy_top3_max_error=erracc,ignition_mean_max_error=errign,scope='Sensitivity and historical-style reconciliation, not post-hoc replacement of frozen H8 criteria'),indent=2),encoding='utf-8')
    print('Conciliacion terminada. Solo CSV y JSON:',out)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('results','amplitudes','metadata','protocol','output'):parser.add_argument('--'+arg,required=True)
    main(parser.parse_args())
