#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_14: auditoria inferencial exacta global de H4, 49 configuraciones, 196 contrastes.
No modifica H1-H6 ni H7_10-H7_13. Sin figuras. Python >=3.10; numpy,pandas,scipy.
Uso: python3 H7_14_auditoria_inferencial_global_H4.py
     python3 H7_14_auditoria_inferencial_global_H4.py --data-root /ruta/02_Data/H7
     python3 H7_14_auditoria_inferencial_global_H4.py --output-dir /ruta/salida
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

EXPECTED = {
    "H7_C24_H4_efectos_pareados_49.csv":
        "ad93b3e6b1cc7c68ba750f5341a2f965046684ca61d536b6480e4b3b0ee93bf8",
    "H7_C25_H4_detalle_20_semillas_49.csv":
        "1d117cf7ec8a8cbead7db58a702b96383e74bbf8f797c871276d50bd3d733e04",
    "H7_C26_H4_clasificacion_49.csv":
        "42cd472d5d495a6c827efdfa662c8f5f3505834197793ad813a533d64a545056",
}
H713 = "H7_C31_H4_signflip_sensibilidad.csv"
H713_SHA = "8b7854e797e724aa93141c7ee4c3cf5f9001b0a68e2e3ae1fd40046b696d5d46"
ALPHA = .05
N = 20
TOTAL = 1 << N
CHUNK = 4096
TOL = 1e-12

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def check(cond,msg):
    if not cond: raise AssertionError(msg)

def holm(p):
    p=np.asarray(p,dtype=float)
    check(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"p invalidos")
    ix=np.argsort(p,kind="stable")
    v=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[ix])
    out=np.empty(len(p));out[ix]=np.minimum(v,1)
    return out

def locate():
    here=Path(__file__).resolve().parent
    candidates=[
        here.parent/"02_Data"/"H7",
        here/"02_Data"/"H7",
        Path.cwd().parent/"02_Data"/"H7",
        Path.cwd()/"02_Data"/"H7",
        Path("/mnt/data"),
    ]
    for candidate in candidates:
        if (candidate/"H7_C25_H4_detalle_20_semillas_49.csv").exists():return candidate
        if (candidate/"Resultados_Python"/"H7_C25_H4_detalle_20_semillas_49.csv").exists():return candidate/"Resultados_Python"
    raise FileNotFoundError("No se encontro H7_C25. Use --data-root")

def read_source(root,name,expected):
    options=[root/name,root/"Resultados_Python"/name]
    hits=[p for p in options if p.is_file()]
    check(bool(hits),f"Falta {name} en {root}")
    path=hits[0]
    check(sha(path)==expected,f"SHA-256 distinto en {path}: {sha(path)}")
    return pd.read_csv(path),path

def key_frame(df):
    z=df.copy()
    z["phi_key"]=z["phi0"].fillna(-1.0).astype(float)
    return z

def enumerate_signs(D,chunk=CHUNK):
    """Exacta, 2^20 asignaciones compartidas, sin almacenar matriz de 2^20 x 196.
    Estadistico |sum d|; maxT estandarizado |sum d| / sqrt(sum d^2).
    La tolerancia TOL coincide con H7_13 para el estadistico no estandarizado.
    """
    D=np.asarray(D,dtype=np.float64)
    check(D.shape[0]==20 and D.ndim==2,"matriz incorrecta")
    m=D.shape[1]
    obs=np.abs(D.sum(axis=0))
    norm=np.sqrt(np.square(D).sum(axis=0))
    check((norm>0).all(),"contraste todo cero: requiere tratamiento explicito")
    obs_z=obs/norm
    counts=np.zeros(m,dtype=np.int64)
    counts_pos=np.zeros(m,dtype=np.int64)
    counts_neg=np.zeros(m,dtype=np.int64)
    counts_max=np.zeros(m,dtype=np.int64)
    bit=np.arange(20,dtype=np.uint32)
    for start in range(0,TOTAL,chunk):
        stop=min(start+chunk,TOTAL)
        idx=np.arange(start,stop,dtype=np.uint32)
        signs=(1-2*((idx[:,None]>>bit[None,:])&1).astype(np.int8)).astype(np.float64)
        sums=signs@D
        abs_sums=np.abs(sums)
        counts += np.count_nonzero(abs_sums>=obs[None,:]-TOL,axis=0)
        counts_pos += np.count_nonzero(sums>=D.sum(axis=0)[None,:]-TOL,axis=0)
        counts_neg += np.count_nonzero(sums<=D.sum(axis=0)[None,:]+TOL,axis=0)
        max_null=np.max(abs_sums/norm[None,:],axis=1)
        counts_max += np.count_nonzero(max_null[:,None]>=obs_z[None,:]-1e-12,axis=0)
    return counts/TOTAL,counts_pos/TOTAL,counts_neg/TOTAL,counts_max/TOTAL,counts,counts_max

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root",type=Path)
    ap.add_argument("--output-dir",type=Path)
    ap.add_argument("--chunk",type=int,default=CHUNK)
    args=ap.parse_args()
    CHUNK_LOCAL=args.chunk
    check(CHUNK_LOCAL>0 and CHUNK_LOCAL<=65536,"chunk fuera de rango")
    root=args.data_root or locate()
    sources={}
    frames={}
    for name,digest in EXPECTED.items():
        frames[name],p=read_source(root,name,digest)
        sources[name]={"ruta":str(p),"sha256":sha(p)}
    detail=key_frame(frames["H7_C25_H4_detalle_20_semillas_49.csv"])
    effects=key_frame(frames["H7_C24_H4_efectos_pareados_49.csv"])
    decisions=key_frame(frames["H7_C26_H4_clasificacion_49.csv"])
    K=["integration","phi_key","aggregation","measure","flank"]
    Kconfig=K[:3]
    check(len(detail)==3920 and len(effects)==196 and len(decisions)==49,"dimensiones incorrectas")
    check(not detail.duplicated(K+["seed"]).any(),"pares duplicados")
    check(not effects.duplicated(K).any(),"contrastes duplicados")
    check(not decisions.duplicated(Kconfig).any(),"configuraciones duplicadas")
    check(detail.groupby(K,dropna=False).size().eq(20).all(),"no hay 20 semillas por contraste")
    check(len(detail.groupby(K))==196 and len(detail.groupby(Kconfig))==49,"malla no es 49x4")
    check(set(detail.measure)=={"C_alt","accuracy"} and set(detail.flank)=={"low","high"},"medidas inesperadas")
    check(np.isfinite(detail[["central","flank_mean","central_minus_flank"]].to_numpy()).all(),"valores no finitos")
    check(np.allclose(detail.central-detail.flank_mean,detail.central_minus_flank,rtol=0,atol=1e-12),"diferencias incorrectas")
    groups=list(detail.groupby(K,sort=True))
    seeds=sorted(detail.seed.unique().tolist())
    check(len(seeds)==20,"20 semillas unicas requeridas")
    cols=[]
    for key,g in groups:
        g=g.sort_values("seed")
        check(g.seed.tolist()==seeds,f"semillas diferentes en {key}")
        cols.append(g.central_minus_flank.to_numpy(float))
    D=np.column_stack(cols)
    # Verificacion independiente de medias, desviaciones y Wilcoxon de referencia.
    old=effects.set_index(K)
    for j,(key,g) in enumerate(groups):
        oldrow=old.loc[key]
        check(abs(D[:,j].mean()-float(oldrow["mean"]))<1e-12,f"media no coincide {key}")
        check(abs(np.std(D[:,j],ddof=1)-float(oldrow["sd"]))<1e-12,f"sd no coincide {key}")
        p=float(wilcoxon(D[:,j],alternative="two-sided",method="exact").pvalue)
        check(abs(p-float(oldrow["p_two_sided_exact_convention"]))<1e-11,f"Wilcoxon no coincide {key}")
    records=[]
    for j,(key,g) in enumerate(groups):
        oldrow=old.loc[key]
        records.append(dict(zip(K,key))|{
            "phi0":None if key[1]==-1 else key[1],
            "n":20,"mean":float(D[:,j].mean()),
            "median":float(np.median(D[:,j])),
            "sd":float(np.std(D[:,j],ddof=1)),
            "n_positive":int((D[:,j]>0).sum()),
            "n_negative":int((D[:,j]<0).sum()),
            "n_zero":int((D[:,j]==0).sum()),
            "p_wilcoxon":float(oldrow["p_two_sided_exact_convention"]),
            "p_wilcoxon_Holm4":float(oldrow["p_Holm_H4"]),
            "status_wilcoxon_H7_12":str(oldrow["status"]),
        })
    results=pd.DataFrame(records)
    p2,pplus,pminus,pmax,counts,countsmax=enumerate_signs(D,CHUNK_LOCAL)
    results["p_signflip_exact_two_sided"]=p2
    results["p_signflip_exact_greater"]=pplus
    results["p_signflip_exact_less"]=pminus
    results["n_sign_patterns_two_sided"]=counts
    results["p_signflip_maxT_global_exploratory"]=pmax
    results["n_sign_patterns_maxT"]=countsmax
    results["p_signflip_Holm4"]=np.nan
    for _,ix in results.groupby(Kconfig).groups.items():
        ix=np.asarray(list(ix),dtype=int)
        check(len(ix)==4,"familia Holm no tiene cuatro contrastes")
        results.loc[ix,"p_signflip_Holm4"]=holm(results.loc[ix,"p_signflip_exact_two_sided"])
        check(np.max(np.abs(holm(results.loc[ix,"p_wilcoxon"])-results.loc[ix,"p_wilcoxon_Holm4"]))<1e-11,"Holm historico incoherente")
    results["p_signflip_Holm196"]=holm(results["p_signflip_exact_two_sided"])
    results["p_wilcoxon_Holm196_diagnostic"]=holm(results["p_wilcoxon"])
    def status(mean,p):
        if p>=ALPHA:return "no_significativa"
        return "direccion_esperada_significativa" if mean>0 else "inversion_significativa" if mean<0 else "cero"
    results["status_signflip_Holm4"]=[status(m,p) for m,p in zip(results["mean"],results["p_signflip_Holm4"])]
    results["status_signflip_Holm196"]=[status(m,p) for m,p in zip(results["mean"],results["p_signflip_Holm196"])]
    results["status_signflip_maxT_exploratory"]=[status(m,p) for m,p in zip(results["mean"],results["p_signflip_maxT_global_exploratory"])]
    results["method_change_Holm4"]=np.where(results.status_signflip_Holm4==results.status_wilcoxon_H7_12,"igual","cambio")
    check((results["p_signflip_Holm196"]+1e-12>=results["p_signflip_exact_two_sided"]).all(),"Holm global invalido")
    # Validacion de las siete pruebas H7_13, si la fuente esta disponible.
    h713_options=[root/H713,root/"Resultados_Python"/H713,Path("/mnt/data")/"H7_C31_H4_signflip_sensibilidad(1).csv"]
    h713_found=[p for p in h713_options if p.exists() and sha(p)==H713_SHA]
    check(bool(h713_found),"Falta fuente H7_13 de siete inversiones con SHA esperado")
    prior=key_frame(pd.read_csv(h713_found[0]))
    check(len(prior)==7,"H7_13 no tiene siete inversiones")
    merged=prior.merge(results[(results.measure=="C_alt")&(results.flank=="high")],on=Kconfig,validate="one_to_one")
    check(len(merged)==7,"No coinciden las siete configuraciones")
    check(np.max(np.abs(merged.p_signflip_exact_two_sided_mean-merged.p_signflip_exact_two_sided))<1e-12,
          "Signflip no reproduce H7_13")
    check((merged["mean_y"]<0).all(),"signos de siete inversiones cambiados")
    # Diagnostico de dependencia y datos duplicados: correlaciones y pares exactamente identicos.
    corr=np.corrcoef(D.T)
    off=np.triu_indices(len(groups),1)
    n_identical=int(sum(np.array_equal(D[:,i],D[:,j]) for i,j in zip(*off)))
    unique_vectors=len({D[:,i].tobytes() for i in range(D.shape[1])})
    # decisiones 49
    summary=[]
    for key,g in results.groupby(Kconfig,sort=True):
        check(len(g)==4,"4 contrastes por configuracion")
        expected=bool((g.status_wilcoxon_H7_12=="direccion_esperada_significativa").all())
        original=decisions.set_index(Kconfig).loc[key]
        check(expected==bool(original.H4_reproduced),"H4 no coincide con C26")
        summary.append(dict(zip(Kconfig,key))|{
            "phi0":None if key[1]==-1 else key[1],
            "H4_wilcoxon_H7_12":expected,
            "H4_signflip_Holm4":bool((g.status_signflip_Holm4=="direccion_esperada_significativa").all()),
            "H4_signflip_Holm196":bool((g.status_signflip_Holm196=="direccion_esperada_significativa").all()),
            "H4_signflip_maxT_exploratory":bool((g.status_signflip_maxT_exploratory=="direccion_esperada_significativa").all()),
            "n_inversiones_wilcoxon":int((g.status_wilcoxon_H7_12=="inversion_significativa").sum()),
            "n_inversiones_signflip_Holm4":int((g.status_signflip_Holm4=="inversion_significativa").sum()),
            "n_inversiones_signflip_Holm196":int((g.status_signflip_Holm196=="inversion_significativa").sum()),
            "n_cambios_inferencia":int((g.method_change_Holm4=="cambio").sum()),
        })
    cfg=pd.DataFrame(summary)
    check(len(cfg)==49 and int(cfg.H4_wilcoxon_H7_12.sum())==32,"H4 H7_12 32/49 no reproducida")
    # detallado individual, sin redondear ni alterar
    pairs=detail.copy()
    pairs=pairs.merge(results[K+["p_signflip_exact_two_sided","p_signflip_Holm4","p_signflip_Holm196",
                                    "status_signflip_Holm4","status_wilcoxon_H7_12"]],
                      on=K,validate="many_to_one")
    # Tabla siete inversiones con todos los p, no seleccionados para calculo
    seven=merged[["integration","phi0_x","aggregation","mean_y","p_signflip_exact_two_sided",
                  "p_signflip_Holm4","p_signflip_Holm196","p_signflip_maxT_global_exploratory",
                  "status_signflip_Holm4","status_signflip_Holm196","p_wilcoxon_Holm4"]].copy()
    seven=seven.rename(columns={"phi0_x":"phi0","mean_y":"mean"})
    out=args.output_dir or (root if root.name=="Resultados_Python" or root==Path("/mnt/data") else root/"Resultados_Python")
    out.mkdir(parents=True,exist_ok=True)
    files={
      "H7_C32_H4_196_contrastes_signflip.csv":results.drop(columns=["phi_key"]),
      "H7_C33_H4_49_decisiones_metodos.csv":cfg.drop(columns=["phi_key"]),
      "H7_C34_H4_3920_pares_auditoria.csv":pairs.drop(columns=["phi_key"]),
      "H7_C35_H4_7_inversiones_validacion.csv":seven,
    }
    manifest=out/"H7_14_auditoria_inferencial_global_H4.json"
    for name in list(files)+[manifest.name]:
        check(not (out/name).exists(),f"NO SE SOBRESCRIBE: {out/name}")
    for name,frame in files.items():
        frame.to_csv(out/name,index=False,float_format="%.17g")
    script_sha=sha(Path(__file__).resolve())
    report={
      "estado":"H7_14_EXPLORATORIO_NO_REEMPLAZA_H1_H6",
      "n_configuraciones":49,"n_contrastes":196,"n_pares":3920,
      "n_semillas":20,"enumeracion_signos_por_contraste":TOTAL,
      "tolerancia_signflip_abs_sum":TOL,
      "metodo":"exact signflip 2^20, bilateral media, signos compartidos en los 196 contrastes",
      "multiplicidad":["Holm por 4","Holm global 196","maxT single-step exploratorio"],
      "n_H4_wilcoxon":int(cfg.H4_wilcoxon_H7_12.sum()),
      "n_H4_signflip_Holm4":int(cfg.H4_signflip_Holm4.sum()),
      "n_H4_signflip_Holm196":int(cfg.H4_signflip_Holm196.sum()),
      "n_H4_signflip_maxT_exploratory":int(cfg.H4_signflip_maxT_exploratory.sum()),
      "n_cambios_contrastes":int((results.method_change_Holm4=="cambio").sum()),
      "n_vectores_unicos":unique_vectors,"n_pares_vectores_identicos":n_identical,
      "correlacion_abs_max_fuera_diagonal":float(np.max(np.abs(corr[off]))),
      "fuentes_sha256":{**{k:v["sha256"] for k,v in sources.items()},H713:sha(h713_found[0])},
      "codigo_sha256":script_sha,
      "entorno":{"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,
                 "scipy":scipy.__version__,"plataforma":platform.platform()},
      "salidas_sha256":{name:sha(out/name) for name in files},
      "advertencias":[
        "Signflip requiere simetria/intercambiabilidad conjunta de signos bajo H0.",
        "MaxT single-step requiere supuestos adicionales para control fuerte FWER; diagnostico exploratorio.",
        "Holm 196 controla FWER si los valores p individuales son validos, incluso con dependencia.",
        "Signflip de media y Wilcoxon de rangos contrastan propiedades diferentes.",
        "Los 196 contrastes comparten datos, especialmente accuracy; no son 196 experimentos independientes.",
        "H7_13 siete inversiones seleccionadas post hoc; H7_14 aplica mismo metodo a todas.",
        "No se cambian H1-H6 ni los archivos H7 anteriores; no se generan figuras.",
      ],
    }
    with open(manifest,"x",encoding="utf-8") as f:json.dump(report,f,indent=2,ensure_ascii=False)
    print("H7_14 COMPLETADO",json.dumps({
        k:report[k] for k in ("n_configuraciones","n_contrastes","n_H4_wilcoxon",
        "n_H4_signflip_Holm4","n_H4_signflip_Holm196","n_H4_signflip_maxT_exploratory",
        "n_cambios_contrastes","n_vectores_unicos")},ensure_ascii=False))
    print("Salidas:",out)
if __name__=="__main__":
    main()
