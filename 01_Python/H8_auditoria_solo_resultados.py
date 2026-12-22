#!/usr/bin/env python3
"""Auditoria estadistica H8 exclusivamente tabular: NO genera imagenes ni figuras.
No modifica los datos de entrada. Requiere numpy, pandas, scipy y statsmodels.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
from statsmodels.stats.multitest import multipletests

DIMS=[8,12,16]
LEVELS=[.3,.5,.7,.8,.9,.95]
GAINS=[.5,.75,1,1.25,1.5,3,3.5,4]
REGIONS={'low':[.5,.75],'center':[1,1.25,1.5],'high':[3,3.5,4]}

def check_data(x,a,meta,protocol):
    req=['hypothesis','d','seed','condition','C','c2','accuracy','c1','c3','c4','c5','ntrain','n_per_amplitude']
    assert set(req).issubset(x.columns),f'Missing columns: {set(req)-set(x.columns)}'
    key=['hypothesis','d','seed','condition']
    assert not x.duplicated(key).any(), 'Duplicated primary keys'
    assert len(x)==1020 and len(a)==10200, 'Unexpected record count'
    assert not x[req].isna().any().any(), 'Null required values'
    assert set(x.d)==set(DIMS)
    assert np.allclose(x.C,x[['c1','c2','c3','c4','c5']].mean(axis=1),atol=1e-12)
    assert (x.ntrain==300).all() and (x.n_per_amplitude==60).all()
    expected=protocol['conditions']
    # Compare numeric levels instead of formatting (0.5 vs 0.50).
    for h in expected:
        z=x[x.hypothesis==h]
        assert len(z)==20*len(expected[h])*3
        assert set(z.seed)==set(protocol['seeds'][h])
        for d in DIMS:
            q=z[z.d==d]
            assert len(q)==20*len(expected[h])
            for seed in protocol['seeds'][h]:
                assert set(q[q.seed==seed].condition)==set(expected[h]),(h,d,seed)
    akey=key+['amplitude']
    assert set(akey).issubset(a.columns),f'Amplitude columns: {a.columns.tolist()}'
    assert not a.duplicated(akey).any()
    counts=a.groupby(key).size()
    assert len(counts)==len(x) and (counts==10).all()
    assert len(x.merge(a[key].drop_duplicates(),on=key,how='inner'))==len(x)
    # Verify supraliminal accuracy using top three amplitudes, not all ten.
    aa=a.sort_values('amplitude').groupby(key).tail(3).groupby(key).accuracy.mean().reset_index(name='acc_top3')
    z=x.merge(aa,on=key,validate='one_to_one')
    assert np.allclose(z.accuracy,z.acc_top3,atol=1e-12), 'Primary accuracy mismatch'
    assert meta.get('stage')=='confirm'
    return {'n_main':len(x),'n_amplitudes':len(a),'max_primary_accuracy_error':float(abs(z.accuracy-z.acc_top3).max())}

def wtest(v,alternative='two-sided'):
    v=np.asarray(v,float)
    assert len(v)==20 and np.isfinite(v).all()
    if np.allclose(v,0):return 1.
    return float(wilcoxon(v,alternative=alternative,zero_method='wilcox',method='approx',correction=True).pvalue)

def main(args):
    x=pd.read_csv(args.results);a=pd.read_csv(args.amplitudes)
    meta=json.loads(Path(args.metadata).read_text());protocol=json.loads(Path(args.protocol).read_text())
    report=check_data(x,a,meta,protocol)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    results=[];h5rows=[];thresholds=[]
    for d in DIMS:
        h1=x[(x.hypothesis=='H1')&(x.d==d)]
        for m in ['c2','C','accuracy']:
            z=h1.pivot(index='seed',columns='condition',values=m)
            v=z.baseline-z.ablate_3
            results.append(dict(hypothesis='H1',d=d,metric=m,contrast='baseline - ablate_3',n=len(v),mean_difference=v.mean(),n_positive=int((v>0).sum()),p_raw=wtest(v)))
        h4=x[(x.hypothesis=='H4')&(x.d==d)].copy()
        h4['gain']=h4.condition.str.replace('ge_','',regex=False).astype(float)
        for m in ['C','accuracy']:
            z=h4.pivot(index='seed',columns='gain',values=m)
            center=z[REGIONS['center']].mean(axis=1)
            for side in ['low','high']:
                v=center-z[REGIONS[side]].mean(axis=1)
                results.append(dict(hypothesis='H4',d=d,metric=m,contrast='center - '+side,n=len(v),mean_difference=v.mean(),n_positive=int((v>0).sum()),p_raw=wtest(v)))
        h5=x[(x.hypothesis=='H5')&(x.d==d)].copy()
        for m in ['C','accuracy']:
            z=h5.pivot(index='seed',columns='condition',values=m)
            for p in LEVELS:
                v=z.baseline-z[f'prune_{p}']
                h5rows.append(dict(d=d,metric=m,prune=p,n=len(v),mean_loss=v.mean(),p_raw=wtest(v,'greater')))
        zc=h5.pivot(index='seed',columns='condition',values='C')
        za=h5.pivot(index='seed',columns='condition',values='accuracy')
        for seed in zc.index:
            def crossing(z,threshold):
                b=z.loc[seed,'baseline']
                if not np.isfinite(b) or b<=0:return np.nan
                vals=[p for p in LEVELS if 1-z.loc[seed,f'prune_{p}']/b>=threshold-1e-12]
                return min(vals) if vals else np.nan
            for threshold in [.05,.10]:
                c=crossing(zc,threshold);ac=crossing(za,threshold)
                outcome=('none' if np.isnan(c) and np.isnan(ac) else
                         'C_first' if np.isfinite(c) and (np.isnan(ac) or c<ac) else
                         'accuracy_first' if np.isfinite(ac) and (np.isnan(c) or ac<c) else 'tie')
                thresholds.append(dict(d=d,seed=seed,relative_loss=threshold,C_cross=c,accuracy_cross=ac,outcome=outcome))
    contrast=pd.DataFrame(results)
    contrast['p_holm_within_d']=np.nan
    for (h,d),idx in contrast.groupby(['hypothesis','d']).groups.items():
        contrast.loc[idx,'p_holm_within_d']=multipletests(contrast.loc[idx,'p_raw'],method='holm')[1]
    # Secondary dimension-wise multiplicity correction, retaining contrast identity.
    contrast['p_holm_dims_after_within_d']=np.nan
    for (h,m,c),idx in contrast.groupby(['hypothesis','metric','contrast']).groups.items():
        contrast.loc[idx,'p_holm_dims_after_within_d']=multipletests(contrast.loc[idx,'p_holm_within_d'],method='holm')[1]
    h5=pd.DataFrame(h5rows)
    # The historical H5 test uses one family of twelve tests PER DIMENSION.
    h5['p_holm_12_within_d']=np.nan
    for d,idx in h5.groupby('d').groups.items():
        h5.loc[idx,'p_holm_12_within_d']=multipletests(h5.loc[idx,'p_raw'],method='holm')[1]
    h5['significant_05']=h5.p_holm_12_within_d<.05
    summary=[]
    for d in DIMS:
        z=h5[h5.d==d]
        for m in ['C','accuracy']:
            q=z[(z.metric==m)&z.significant_05].sort_values('prune')
            summary.append(dict(d=d,metric=m,first_significant_prune=(float(q.prune.iloc[0]) if len(q) else np.nan)))
    summary=pd.DataFrame(summary)
    t=pd.DataFrame(thresholds)
    b=[]
    for (d,threshold),z in t.groupby(['d','relative_loss']):
        c=int((z.outcome=='C_first').sum());ac=int((z.outcome=='accuracy_first').sum());tie=int((z.outcome=='tie').sum());none=int((z.outcome=='none').sum())
        b.append(dict(d=d,relative_loss=threshold,C_first=c,accuracy_first=ac,ties=tie,no_cross=none,
                      p_binomial_non_tied=(binomtest(c,c+ac,p=.5,alternative='greater').pvalue if c+ac else np.nan),
                      p_binomial_ties_fail=binomtest(c,len(z),p=.5,alternative='greater').pvalue))
    b=pd.DataFrame(b)
    for filename,df in [('H8_H1_H4_contrastes_auditados.csv',contrast),('H8_H5_Wilcoxon_Holm_12.csv',h5),('H8_H5_primera_deteccion_grupal.csv',summary),('H8_H5_umbrales_por_semilla.csv',t),('H8_H5_binomial_sensibilidad.csv',b)]:
        df.to_csv(out/filename,index=False,float_format='%.12g')
    report['historical_H5_group_test']='secondary alignment analysis; not frozen primary H8 criterion'
    report['H5_10pct_binomial']='frozen H8 primary; do not replace post hoc'
    (out/'H8_reporte.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('AUDITORIA ESTADISTICA COMPLETADA; archivos CSV y JSON en:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',required=True);p.add_argument('--amplitudes',required=True)
    p.add_argument('--metadata',required=True);p.add_argument('--protocol',required=True)
    p.add_argument('--output',required=True)
    main(p.parse_args())
