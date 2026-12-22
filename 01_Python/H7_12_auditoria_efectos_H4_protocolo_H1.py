#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_12: auditoría independiente de H4 y protocolo histórico H1.
No sobrescribe archivos existentes. Ejecutar en Proyecto_IEEE/01_Python.
Requiere numpy, pandas, scipy.
"""
from __future__ import annotations
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon, binomtest

ALPHA=.05
SEED=20261208
B=10000
EXPECTED={
"H1_resultados(1).csv":"ff4f0227006f6929d7270ccc0d4f94e7e6848cad31dcb442d7b2fc86625d5bf5",
"H4_original.csv":"3c3e1ca18561687937e3245d83d093717655a0b8065008c9f4f6f82a3e84c502",
"H7_C14_agregaciones_matematicas_48020.csv":"c7f7b37edcc8689bd015d203c158f89c8c9f84a2b289f8f13610cf4476293283",
"H7_C20_H1_H5_pruebas_agregaciones.csv":"a3196c2af45ceb7fa3449df57ad09a88b0b961be52670f04dfccd946f0d3d672",
"H7_C21_H1_H5_decisiones_49.csv":"ec6793197e29089c77511e29e04e82fae0fa452b66462874e16430d30387f88f",
}
LEVELS={"low":["ge_0.5","ge_0.75"],
        "central":["ge_1.0","ge_1.25","ge_1.5"],
        "high":["ge_3.0","ge_3.5","ge_4.0"]}
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def require(test,msg):
    if not test:raise RuntimeError("H7_12: "+msg)
def holm(ps):
    p=np.asarray(ps,float)
    ix=np.argsort(p,kind="stable")
    a=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    result=np.empty_like(a);result[ix]=a
    return result
def wil(d,alternative="two-sided",method="exact",correction=False):
    return float(wilcoxon(np.asarray(d,float),alternative=alternative,
        zero_method="wilcox",method=method,correction=correction).pvalue)
def paired_h4(df,measure):
    p=df.pivot(index="seed",columns="condition",values=measure).sort_index()
    require(p.shape==(20,8) and not p.isna().any().any(),"H4 incompleto")
    means={k:p[v].mean(axis=1).to_numpy(float) for k,v in LEVELS.items()}
    return {flank:means["central"]-means[flank] for flank in ("low","high")},means
def effect(d,boot_idx):
    d=np.asarray(d,float)
    n=len(d)
    mean=float(d.mean());sd=float(d.std(ddof=1))
    med=float(np.median(d))
    npos=int(np.count_nonzero(d>0));nneg=int(np.count_nonzero(d<0))
    nzero=int(np.count_nonzero(d==0))
    bmeans=d[boot_idx].mean(axis=1)
    lo,hi=np.quantile(bmeans,[.025,.975])
    # r_rb emparejado, definido sobre rangos de diferencias absolutas no nulas
    nz=d[d!=0]
    from scipy.stats import rankdata
    ranks=rankdata(abs(nz),method="average")
    wp=float(ranks[nz>0].sum());wm=float(ranks[nz<0].sum())
    rb=(wp-wm)/(wp+wm) if wp+wm else np.nan
    return dict(n=n,mean=mean,median=med,sd=sd,
      dz=(mean/sd if sd else np.nan),
      rank_biserial=float(rb),n_positive=npos,n_negative=nneg,n_zero=nzero,
      sign_p_two_sided=float(binomtest(npos,npos+nneg,.5).pvalue) if npos+nneg else 1.,
      bootstrap_mean_ci_low=float(lo),bootstrap_mean_ci_high=float(hi),
      bootstrap_ci_excludes_zero=bool(lo>0 or hi<0),
      all_positive=bool(npos==n),all_negative=bool(nneg==n))
def main():
    here=Path(__file__).resolve().parent
    require(here.name=="01_Python" and (here.parent/"02_Data").is_dir(),
            "colocar script en Proyecto_IEEE/01_Python")
    root=here.parent/"02_Data"/"H7"
    src=root/"datos_originales";out=root/"Resultados_Python"
    paths={n:(src/n if n in ("H1_resultados(1).csv","H4_original.csv") else out/n)
           for n in EXPECTED}
    for n,p in paths.items():
        require(p.exists(),f"falta {p}")
        require(sha(p)==EXPECTED[n],f"SHA incompatible: {n}")
    names=["H7_C24_H4_efectos_pareados_49.csv",
           "H7_C25_H4_detalle_20_semillas_49.csv",
           "H7_C26_H4_clasificacion_49.csv",
           "H7_C27_H1_protocolo_historico.csv",
           "H7_12_auditoria_H4_H1.json"]
    require(not any((out/n).exists() for n in names),
            "salidas existentes; no sobrescribir")
    h1=pd.read_csv(paths["H1_resultados(1).csv"])
    h4=pd.read_csv(paths["H4_original.csv"])
    c14=pd.read_csv(paths["H7_C14_agregaciones_matematicas_48020.csv"])
    tests=pd.read_csv(paths["H7_C20_H1_H5_pruebas_agregaciones.csv"])
    decisions=pd.read_csv(paths["H7_C21_H1_H5_decisiones_49.csv"])
    require(len(h1)==40 and len(h4)==160 and len(c14)==48020
            and len(tests)==1225 and len(decisions)==49,"dimensiones")
    require(not h4.duplicated(["seed","condition"]).any(),"H4 claves duplicadas")
    require(set(h4.condition)==set(sum(LEVELS.values(),[])),"condiciones H4")
    require(h4.seed.nunique()==20,"H4 debe contener 20 semillas")
    rng=np.random.default_rng(SEED)
    boot_idx=rng.integers(0,20,size=(B,20))
    rows=[];individual=[];classifications=[]
    for _,conf in decisions.iterrows():
        mode=str(conf.integration);scale=conf.phi0;agg=str(conf.aggregation)
        mask=(c14.experimento=="H4")&(c14.integration==mode)&(c14.aggregation==agg)
        mask &= (c14.phi0.isna() if pd.isna(scale) else
                 np.isclose(c14.phi0,float(scale),atol=1e-12,rtol=0))
        alt=c14.loc[mask,["seed","condition","C_alternativo"]]
        require(len(alt)==160,"H4 faltan filas en C14")
        df=h4.merge(alt,on=["seed","condition"],validate="one_to_one")
        require(len(df)==160 and not df.C_alternativo.isna().any(),"union H4")
        df=df.rename(columns={"C_alternativo":"C_alt"})
        # 4 pruebas originales en orden H7_11
        pairs={}
        for metric in ("C_alt","accuracy"):
            diffs,means=paired_h4(df,metric)
            for flank,d in diffs.items():pairs[(metric,flank)]=(d,means)
        order=[("C_alt","low"),("C_alt","high"),
               ("accuracy","low"),("accuracy","high")]
        pvals=[wil(pairs[k][0]) for k in order]
        adj=holm(pvals)
        statuses={}
        for j,(metric,flank) in enumerate(order):
            d,means=pairs[(metric,flank)]
            stats=effect(d,boot_idx)
            expected=tests.loc[
                (tests.hipotesis=="H4")&(tests.integration==mode)&
                (tests.aggregation==agg)&
                (tests.phi0.isna() if pd.isna(scale) else
                 np.isclose(tests.phi0,float(scale),atol=1e-12,rtol=0))&
                (tests.medida==metric)&(tests.contraste=="central_minus_"+flank)]
            require(len(expected)==1,"contraste H4 ausente en C20")
            exp=expected.iloc[0]
            require(abs(float(exp.p_Holm)-adj[j])<1e-11 and
                    abs(float(exp.diferencia_media)-stats["mean"])<1e-11,
                    "H4 no reproduce C20")
            status=("inversion_significativa" if adj[j]<ALPHA and stats["mean"]<0 else
                    "direccion_esperada_significativa" if adj[j]<ALPHA and stats["mean"]>0 else
                    "no_significativa")
            statuses[f"{metric}_{flank}"]=status
            rows.append(dict(integration=mode,phi0=scale,aggregation=agg,
                measure=metric,flank=flank,
                region_central_mean=float(np.mean(means["central"])),
                region_flank_mean=float(np.mean(means[flank])),
                p_two_sided_exact_convention=pvals[j],p_Holm_H4=adj[j],
                status=status,**stats))
            for seed,delta,center,other in zip(sorted(df.seed.unique()),d,
                                              means["central"],means[flank]):
                individual.append(dict(integration=mode,phi0=scale,
                   aggregation=agg,measure=metric,flank=flank,seed=int(seed),
                   central=float(center),flank_mean=float(other),
                   central_minus_flank=float(delta)))
        h4ok=all(x=="direccion_esperada_significativa" for x in statuses.values())
        require(h4ok==bool(conf.H4),"H4 no coincide con C21")
        classifications.append(dict(integration=mode,phi0=scale,aggregation=agg,
             H4_reproduced=h4ok,
             **statuses))
    # H1: reconstrucción de 20 diferencias y familias Holm
    hist_rows=[]
    for metric in ("c2","C","accuracy"):
        piv=h1.pivot(index="seed",columns="condition",values=metric).sort_index()
        require(piv.shape==(20,2),"H1 emparejamiento")
        d=(piv["baseline"]-piv["ablate_3"]).to_numpy(float)
        for alternative,method,correction in [
            ("two-sided","exact",False),
            ("greater","exact",False),
            ("two-sided","approx",True),
            ("greater","approx",True),
            ("two-sided","approx",False),
            ("greater","approx",False)]:
            hist_rows.append(dict(variable=metric,alternative=alternative,
                method=method,continuity_correction=correction,
                n=20,n_positive=int((d>0).sum()),
                n_negative=int((d<0).sum()),n_zero=int((d==0).sum()),
                mean_difference=float(d.mean()),
                W_positive=float(210 if np.all(d>0) else np.nan),
                p_unadjusted=wil(d,alternative,method,correction)))
    hist=pd.DataFrame(hist_rows)
    for k,grp in hist.groupby(["alternative","method","continuity_correction"]):
        hist.loc[grp.index,"p_Holm_three"]=holm(grp.p_unadjusted.to_numpy(float))
    historical_p=0.0001435375973558
    hist["absolute_difference_from_historical_p_Holm"]=abs(
        hist.p_Holm_three-historical_p)
    effects=pd.DataFrame(rows);detail=pd.DataFrame(individual)
    classified=pd.DataFrame(classifications)
    require(len(effects)==196 and len(detail)==3920 and len(classified)==49,
            "conteos de salida")
    inv=effects.loc[(effects.measure=="C_alt")&(effects.flank=="high")&
                     (effects.status=="inversion_significativa")]
    require(len(inv)==7,"inversiones H4 distintas de las 7 documentadas")
    require(int(classified.H4_reproduced.sum())==32,"H4 32/49")
    for name,df in zip(names[:4],[effects,detail,classified,hist]):
        df.to_csv(out/name,index=False,float_format="%.17g")
    audit=dict(estado="H7_12_EXPLORATORIO_AUDITORIA_NO_CONFIRMATORIA",
        seed=SEED,bootstrap_resamples=B,
        bootstrap_method="percentil pares semilla, 95%, sin correccion BCa",
        alpha=ALPHA,n_configuraciones=49,n_contrastes_H4=196,
        n_filas_semilla=3920,n_inversiones_C_central_vs_high=7,
        n_H4_mantenidas=32,
        historico_H1_p_Holm=historical_p,
        advertencias=[
            "Bootstrap percentil descriptivo; no sustituye Holm ni ajusta simultaneidad entre 49 configuraciones.",
            "Cohen dz y rank-biserial son descriptores; no se usa su signo para sustituir el contraste.",
            "Wilcoxon SciPy exact con empates o ceros puede no ser una prueba exacta condicional.",
            "La tabla historica de H1 debe inspeccionarse por separado; el valor historico es una referencia, no fuente modificada.",
            "No se alteran H1-H6, H7_10, H7_10B ni H7_11; no se generan figuras."],
        fuentes_sha256={n:sha(p) for n,p in paths.items()},
        codigo_sha256=sha(Path(__file__)),
        entorno={"python":sys.version,"numpy":np.__version__,
            "pandas":pd.__version__,"scipy":scipy.__version__,
            "platform":platform.platform()},
        salidas_sha256={n:sha(out/n) for n in names[:4]})
    (out/names[4]).write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n",
                             encoding="utf-8")
    print("H7_12 COMPLETADO",len(effects),"contrastes H4;",
          len(inv),"inversiones; H4",classified.H4_reproduced.sum(),"/49")
    print("H1 protocolo historico: comparar H7_C27 con p_Holm=0.0001435375973558")
    print("No se modificaron archivos previos ni se generaron figuras.")
if __name__=="__main__":main()
