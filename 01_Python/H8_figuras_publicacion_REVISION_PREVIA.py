#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H8: valida entradas; NO crea imágenes salvo --render --approved.

Requisitos: python -m pip install numpy pandas matplotlib
Comprobación sin figuras:
 python H8_figuras_publicacion_REVISION_PREVIA.py --results H8_resultados.csv --h1h4 H8_conciliacion_H1_H4.csv --binomial H8_conciliacion_binomial.csv
Después de la aprobación expresa:
 python H8_figuras_publicacion_REVISION_PREVIA.py --results ... --h1h4 ... --binomial ... --render --approved --out figuras_h8 --format pdf

Genera solo descriptivos: esquema de protocolo y figura de resultados H1/H4/H5.
No usa p históricos ni anotaciones de significación; no reemplaza RStudio.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

DIMS=(8,12,16)
GAINS=(.5,.75,1.,1.25,1.5,3.,3.5,4.)
PRUNES=(.3,.5,.7,.8,.9,.95)
SEEDS={'H1':set(range(100,120)),'H4':set(range(200,220)),'H5':set(range(320,340))}
CONDITIONS={'H1':{'baseline','ablate_3'},'H4':{f'ge_{g}' for g in GAINS},'H5':{'baseline'}|{f'prune_{p}' for p in PRUNES}}

def require(df, columns, name):
    missing=set(columns)-set(df.columns)
    if missing: raise ValueError(f'{name}: faltan columnas {sorted(missing)}')

def audit(x,a,b):
    require(x,('hypothesis','d','seed','condition','C','c1','c2','c3','c4','c5','accuracy','stage'),'resultados')
    require(a,('hypothesis','d','metric','contrast','mean_difference','n'),'H1H4')
    require(b,('d','relative_loss','C_first','accuracy_first','ties','no_cross'),'binomial')
    if len(x)!=1020 or len(a)!=21 or len(b)!=6: raise ValueError('Recuento de filas incorrecto')
    if x.duplicated(['hypothesis','d','seed','condition']).any(): raise ValueError('Claves principales duplicadas')
    if a.duplicated(['hypothesis','d','metric','contrast']).any(): raise ValueError('Contrastes duplicados')
    if b.duplicated(['d','relative_loss']).any(): raise ValueError('Binomiales duplicados')
    if set(x.d)!=set(DIMS) or set(a.d)!=set(DIMS) or set(b.d)!=set(DIMS): raise ValueError('Dimensiones incorrectas')
    if set(x.hypothesis)!=set(SEEDS) or set(x.stage)!={'confirm'}: raise ValueError('Hipótesis o etapa inesperada')
    for hyp in SEEDS:
        for d in DIMS:
            z=x[(x.hypothesis==hyp)&(x.d==d)]
            if set(z.seed)!=SEEDS[hyp] or len(z)!=20*len(CONDITIONS[hyp]): raise ValueError(f'Semillas/filas: {hyp} d={d}')
            if not all(set(g.condition)==CONDITIONS[hyp] for _,g in z.groupby('seed')): raise ValueError(f'Condiciones incompletas: {hyp} d={d}')
    if not np.isfinite(x[['C','c1','c2','c3','c4','c5','accuracy']].to_numpy(dtype=float)).all(): raise ValueError('Valores no finitos')
    if not np.allclose(x.C, x[['c1','c2','c3','c4','c5']].mean(axis=1),atol=1e-12): raise ValueError('C no coincide con sus cinco componentes')
    if not a.n.eq(20).all() or not np.isfinite(a.mean_difference).all(): raise ValueError('Contrastes inválidos')
    expected_h1={('c2','baseline-ablate_3'),('C','baseline-ablate_3'),('accuracy','baseline-ablate_3')}
    expected_h4={(m,c) for m in ('C','accuracy') for c in ('center-low','center-high')}
    for d in DIMS:
        h1=a[(a.hypothesis=='H1')&(a.d==d)]
        h4=a[(a.hypothesis=='H4')&(a.d==d)]
        if set(zip(h1.metric,h1.contrast))!=expected_h1 or set(zip(h4.metric,h4.contrast))!=expected_h4: raise ValueError(f'Contrastes ausentes d={d}')
        original=x[(x.hypothesis=='H1')&(x.d==d)]
        for m in ('c2','C','accuracy'):
            p=original.pivot(index='seed',columns='condition',values=m)
            calc=(p['baseline']-p['ablate_3']).mean()
            given=h1[h1.metric==m].mean_difference.iloc[0]
            if not np.isclose(calc,given,atol=1e-12): raise ValueError(f'H1 diferencia inconsistente d={d} {m}')
        original=x[(x.hypothesis=='H4')&(x.d==d)].copy()
        original['gain']=original.condition.str.replace('ge_','',regex=False).astype(float)
        for m in ('C','accuracy'):
            p=original.pivot(index='seed',columns='gain',values=m)
            center=p[[1.,1.25,1.5]].mean(axis=1)
            for label,values in [('center-low',p[[.5,.75]].mean(axis=1)),('center-high',p[[3.,3.5,4.]].mean(axis=1))]:
                calc=(center-values).mean()
                given=h4[(h4.metric==m)&(h4.contrast==label)].mean_difference.iloc[0]
                if not np.isclose(calc,given,atol=1e-12): raise ValueError(f'H4 diferencia inconsistente d={d} {m} {label}')
    if not set(np.round(b.relative_loss,6))=={.05,.10}: raise ValueError('Umbrales incorrectos')
    counts=b[['C_first','accuracy_first','ties','no_cross']]
    if not (counts.map(lambda z: float(z).is_integer() and z>=0).all().all() and counts.sum(axis=1).eq(20).all()): raise ValueError('Conteos incorrectos')
    # Recalcular precedencia individual para evitar graficar una tabla incongruente.
    for d in DIMS:
        z=x[(x.hypothesis=='H5')&(x.d==d)]
        pC=z.pivot(index='seed',columns='condition',values='C')
        pA=z.pivot(index='seed',columns='condition',values='accuracy')
        for delta in (.05,.10):
            cnt=dict.fromkeys(('C_first','accuracy_first','ties','no_cross'),0)
            for seed in sorted(SEEDS['H5']):
                def first(p):
                    base=p.loc[seed,'baseline']
                    if base<=0: raise ValueError('Control H5 no positivo')
                    for pruning in PRUNES:
                        if 1-p.loc[seed,f'prune_{pruning}']/base >= delta-1e-12: return pruning
                    return None
                c,acc=first(pC),first(pA)
                k=('no_cross' if c is None and acc is None else 'accuracy_first' if c is None else 'C_first' if acc is None else 'ties' if c==acc else 'C_first' if c<acc else 'accuracy_first')
                cnt[k]+=1
            row=b[(b.d==d)&np.isclose(b.relative_loss,delta)].iloc[0]
            if any(int(row[k])!=v for k,v in cnt.items()): raise ValueError(f'Binomial inconsistente d={d} umbral={delta}')
    print('VALIDACIÓN SUPERADA: 1020 resultados, 21 contrastes H1/H4 y 6 recuentos H5.')
    print('NO se han generado figuras. Inferencia Wilcoxon/Holm pendiente de cierre documental.')

def render_architecture(plt,out,ext):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig,ax=plt.subplots(figsize=(7.16,3.6)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
    for i,d in enumerate(DIMS):
        x0=.45+i*3.35
        ax.text(x0+1.35,5.65,f'd = {d}  |  D = {6*d}',ha='center',fontsize=10,weight='bold')
        for j in range(6):
            xx=x0+.1+(j%3)*.9; yy=3.75-(j//3)*1.05
            rect=FancyBboxPatch((xx,yy),.77,.64,boxstyle='round,pad=0.04',facecolor='#e8edf4',edgecolor='#3b556c',linewidth=1)
            ax.add_patch(rect); ax.text(xx+.385,yy+.32,f'M{j+1}',ha='center',va='center',fontsize=9)
        ax.text(x0+1.32,2.72,'Seis módulos recurrentes',ha='center',fontsize=8)
        ax.text(x0+1.32,2.30,'Misma familia de intervenciones',ha='center',fontsize=7.6)
    for i,(name,label) in enumerate([('H1','Ablación M3'),('H4','Ganancia excitatoria'),('H5','Poda recurrente')]):
        xx=.45+i*3.35
        ax.text(xx+1.33,1.35,f'{name}: {label}',ha='center',fontsize=9,weight='bold')
    ax.text(5,.55,'Esquema del protocolo dimensional; NO representa conectividad ni pesos estimados.',ha='center',fontsize=8)
    fig.tight_layout(); fig.savefig(out/f'H8_FigA_protocolo.{ext}',dpi=600,bbox_inches='tight'); plt.close(fig)

def render_results(plt,a,b,out,ext):
    fig,axs=plt.subplots(1,3,figsize=(7.16,3.65),gridspec_kw={'width_ratios':[1,1.1,1]})
    xx=np.arange(3)
    for m,lab,marker in [('c2',r'$c_2$','o'),('C',r'$C$','s'),('accuracy','Acc.','^')]:
        z=a[(a.hypothesis=='H1')&(a.metric==m)].set_index('d').reindex(DIMS)
        axs[0].plot(xx,z.mean_difference,marker=marker,markersize=4,linewidth=1.3,label=lab)
    axs[0].set_title('A  Ablación M3',fontsize=9)
    axs[0].set_ylabel('Diferencia media',fontsize=8)
    for m,contrast,lab,marker in [('C','center-low','C: cen−baj','o'),('C','center-high','C: cen−alt','s'),('accuracy','center-low','Acc.: cen−baj','^'),('accuracy','center-high','Acc.: cen−alt','D')]:
        z=a[(a.hypothesis=='H4')&(a.metric==m)&(a.contrast==contrast)].set_index('d').reindex(DIMS)
        axs[1].plot(xx,z.mean_difference,marker=marker,markersize=3.6,linewidth=1.1,label=lab)
    axs[1].set_title('B  Ganancia central',fontsize=9)
    z=b[np.isclose(b.relative_loss,.10)].set_index('d').reindex(DIMS)
    base=np.zeros(3)
    for col,lab,color,hatch in [('C_first','C primero','#39688b',''),('accuracy_first','Acc. primero','#b47b4c','//'),('ties','Empate','#a4a4a4','xx'),('no_cross','Sin cruce','#eee','')]:
        vals=z[col].to_numpy(dtype=float)
        bars=axs[2].bar(xx,vals,bottom=base,color=color,edgecolor='white',linewidth=.4,hatch=hatch,label=lab)
        for bar,v,low in zip(bars,vals,base):
            if v>0: axs[2].text(bar.get_x()+bar.get_width()/2,low+v/2,f'{int(v)}',ha='center',va='center',fontsize=7,color='black')
        base+=vals
    axs[2].set_title('C  Pérdida relativa 10 %',fontsize=9)
    axs[2].set_ylabel('Semillas (n=20)',fontsize=8)
    axs[2].set_ylim(0,21)
    for ax in axs[:2]:
        ax.axhline(0,color='#666',linestyle='--',linewidth=.7)
        ax.legend(fontsize=6,frameon=False,loc='upper left')
    axs[2].legend(fontsize=6,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.26),ncol=2)
    for ax in axs:
        ax.set_xticks(xx,[str(d) for d in DIMS]); ax.set_xlabel('Dimensión d',fontsize=8); ax.tick_params(labelsize=7)
        ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.075,right=.99,bottom=.28,top=.88,wspace=.43)
    fig.text(.5,.06,'H5: precedencia individual NO significativa; no se representan valores p.',ha='center',fontsize=7)
    fig.savefig(out/f'H8_FigB_resultados_descriptivos.{ext}',dpi=600,bbox_inches='tight'); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',required=True); p.add_argument('--h1h4',required=True); p.add_argument('--binomial',required=True)
    p.add_argument('--render',action='store_true',help='Habilita generación SOLO tras aprobación')
    p.add_argument('--approved',action='store_true',help='Confirmación de revisión y aprobación del diseño')
    p.add_argument('--out',default='H8_figuras_revisadas'); p.add_argument('--format',choices=('pdf','svg','png'),default='pdf')
    args=p.parse_args()
    x=pd.read_csv(args.results); a=pd.read_csv(args.h1h4); b=pd.read_csv(args.binomial)
    audit(x,a,b)
    if not args.render:
        print('MODO AUDITORÍA: ninguna imagen creada.'); return
    if not args.approved: p.error('Para generar figuras, se requieren --render y --approved, tras revisión del usuario')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    render_architecture(plt,out,args.format); render_results(plt,a,b,out,args.format)
    print('Figuras creadas tras aprobación en:',out)

if __name__=='__main__': main()
