"""Análisis prospectivo H4 de las 20 semillas, únicamente para un lote confirmatorio completo."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

GRID=(.50,.75,1.,1.25,1.5,1.75,2.)
LOW=(.50,.75)
CENTER=(1.,1.25,1.5)
HIGH=(1.75,2.)

def holm(pvals):
    order=np.argsort(pvals);out=np.empty(len(pvals),float);prev=0.
    for i,j in enumerate(order):
        prev=max(prev,(len(pvals)-i)*pvals[j]);out[j]=min(1.,prev)
    return out

def main():
    pa=argparse.ArgumentParser();pa.add_argument('folder');args=pa.parse_args()
    root=Path(args.folder)
    meta=json.loads((root/'H4_metadata.json').read_text(encoding='utf8'))
    if meta.get('stage')!='confirm' or meta['ntrain']!=300 or meta['n_per_amplitude']!=60:
        raise ValueError('No se admite inferencia sobre un piloto ni sobre un protocolo de prueba reducido.')
    data=list(csv.DictReader((root/'H4_experiment_results.csv').open(encoding='utf-8')))
    seeds=tuple(range(100,120))
    keyed={(int(r['seed']),round(float(r['g_e']),6)):r for r in data}
    if len(keyed)!=140 or len(data)!=140 or set(keyed)!={(s,g) for s in seeds for g in GRID}:
        raise ValueError('El lote confirmatorio debe contener exactamente 20 semillas x 7 ganancias únicas.')
    comparisons=[];pvals=[]
    curves=[]
    for metric in ('C','accuracy'):
        m=np.array([[float(keyed[(s,g)][metric]) for g in GRID] for s in seeds])
        means=m.mean(axis=0)
        for g,mean in zip(GRID,means):curves.append({'outcome':metric,'g_e':g,'n':len(seeds),'mean':float(mean),'sd':float(m[:,GRID.index(g)].std(ddof=1))})
        center=m[:,[GRID.index(x) for x in CENTER]].mean(axis=1)
        for tail, values in [('lower',LOW),('upper',HIGH)]:
            flank=m[:,[GRID.index(x) for x in values]].mean(axis=1)
            delta=center-flank
            p=float(wilcoxon(delta,alternative='greater',zero_method='wilcox').pvalue)
            comparisons.append({'outcome':metric,'comparison':f'center > {tail}',
                                'mean_paired_difference':float(delta.mean()),
                                'positive_seed_differences':int((delta>0).sum()),
                                'n':len(delta),'p_one_sided':p})
            pvals.append(p)
    adjusted=holm(pvals)
    for row,p in zip(comparisons,adjusted):row['p_holm']=float(p)
    confirmed=all(row['mean_paired_difference']>0 and row['p_holm']<.05 for row in comparisons)
    report={'H4_supported_by_prespecified_confirmatory_rule':bool(confirmed),
            'qualification':'Se requieren ambos resultados C y accuracy, y ambos flancos inferiores al intervalo central. No demuestra concavidad matemática en todos los valores ni conciencia fenoménica.',
            'comparisons':comparisons,'mean_curves':curves}
    (root/'H4_analisis.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
