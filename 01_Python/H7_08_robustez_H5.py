#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_08: auditoría de robustez de H5, sin modificar resultados originales.

Ejecutar desde Proyecto_IEEE/01_Python:
    python3 H7_08_robustez_H5.py
Requiere: numpy, pandas, scipy.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

LEVELS=np.array([.3,.5,.7,.8,.9,.95])
ALPHA=.05
EXPECTED={
    "H5":"f549c7d07eb4eebdae44676e517aff0823212a54a994e8be9a4dbbda9bbba04e",
    "matrix":"d1ab180335a835f4e509323f959a5053ae1eef3640d51284bc0443ecb073ed01",
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def holm(p):
    """Holm ajustado, por configuración, para 12 contrastes."""
    p=np.asarray(p,dtype=float)
    order=np.argsort(p,axis=1,kind="stable")
    sortedp=np.take_along_axis(p,order,axis=1)
    adj=np.minimum(1,np.maximum.accumulate(sortedp*(p.shape[1]-np.arange(p.shape[1])),axis=1))
    result=np.empty_like(adj)
    np.put_along_axis(result,order,adj,axis=1)
    return result

def calc_components(raw,config):
    """Devuelve C con ejes (semilla, nivel, configuración)."""
    seeds=sorted(raw.seed.unique())
    conditions=["baseline"]+[f"prune_{str(v)}" for v in LEVELS]
    # '0.3', '0.5', ..., '0.95' son los identificadores originales.
    if len(seeds)!=20 or len(raw)!=20*len(conditions):
        raise ValueError("H5: diseño no esperado (20 semillas x 7 condiciones).")
    if raw.duplicated(["seed","condition"]).any() or set(raw.condition)!=set(conditions):
        raise ValueError("H5: condiciones o parejas duplicadas.")
    raw=raw.set_index(["seed","condition"]).loc[
        pd.MultiIndex.from_product([seeds,conditions],names=["seed","condition"])
    ].reset_index()
    n=len(config)
    shape=(20,len(conditions))
    phi=raw.phi.to_numpy(float).reshape(shape)
    ratio=raw.c1_ratio.to_numpy(float).reshape(shape)
    comps=np.stack([raw[f"c{k}"].to_numpy(float).reshape(shape) for k in range(2,6)],axis=-1)
    W=config[[f"lambda{k}" for k in range(1,6)]].to_numpy(float)
    C=np.empty((20,len(conditions),n),float)
    for integ,scale in config[["integration","phi0"]].drop_duplicates().itertuples(index=False,name=None):
        mask=(config.integration.to_numpy()==integ)
        mask &= (pd.isna(config.phi0).to_numpy() if pd.isna(scale)
                 else np.isclose(config.phi0.to_numpy(float),scale,atol=1e-12,rtol=0))
        idx=np.flatnonzero(mask)
        if integ=="ratio":
            c1=ratio
        elif integ=="normalized" and np.isfinite(scale) and scale>0:
            c1=np.clip(-np.expm1(-phi/scale),0,1)
        else:
            raise ValueError("Variante desconocida: "+str(integ))
        X=np.concatenate([c1[:,:,None],comps],axis=2)
        C[:,:,idx]=np.einsum("slk,nk->sln",X,W[idx],optimize=True)
    acc=raw.accuracy.to_numpy(float).reshape(shape)
    return seeds,C,acc

def first_level(yes):
    """yes: (n_configuraciones, 6), niveles en orden ascendente."""
    has=yes.any(axis=1)
    first=np.full(len(yes),np.nan)
    first[has]=LEVELS[np.argmax(yes[has],axis=1)]
    return first

def main():
    py=Path(__file__).resolve().parent
    if py.name!="01_Python" or not (py.parent/"02_Data").is_dir():
        raise ValueError("Guarda este código en Proyecto_IEEE/01_Python.")
    h7=py.parent/"02_Data"/"H7"
    original=h7/"datos_originales"/"H5_original.csv"
    matrix=h7/"datos_consolidados"/"H7_H1_H5_matriz_consolidada.csv"
    for key,path in [("H5",original),("matrix",matrix)]:
        if not path.is_file():raise FileNotFoundError(str(path))
        if sha(path)!=EXPECTED[key]:
            raise ValueError("Integridad SHA-256 fallida: "+str(path))
    out=h7/"Resultados_Python"
    names=[
        "H7_C08_H5_robustez_3507.csv",
        "H7_C09_H5_resumen_por_variante.csv",
        "H7_C10_H5_precedencia_individual_por_semilla.csv",
        "H7_C11_H5_pruebas_Holm_3507.csv",
        "H7_08_auditoria_H5.json",
    ]
    paths=[out/n for n in names]
    present=[p.name for p in paths if p.exists()]
    if present:raise FileExistsError("No sobrescribiré salidas existentes: "+", ".join(present))
    raw=pd.read_csv(original)
    config=pd.read_csv(matrix)
    if len(config)!=3507 or config.duplicated(["integration","phi0","weight_id"]).any():
        raise ValueError("Matriz H7 inesperada.")
    weights=config[[f"lambda{k}" for k in range(1,6)]].to_numpy(float)
    if not np.isfinite(weights).all() or (weights<0).any() or not np.allclose(weights.sum(axis=1),1,atol=1e-12):
        raise ValueError("Pesos inválidos.")
    seeds,C,acc=calc_components(raw,config)
    n=len(config)
    # Ejes: 20 semillas x 6 podas x 3507 configuraciones.
    dC=C[:,0:1,:]-C[:,1:,:]
    dA=acc[:,0:1]-acc[:,1:]
    # Conservar exactamente la convención exploratoria de H7_01:
    # Wilcoxon pareado, mayor, wilcox, correction=True, method='approx'.
    # Para diferencias numéricamente nulas se asigna p=1, como en H7_01.
    pC=np.empty((n,6))
    pA=np.empty(6)
    for j in range(6):
        dc=dC[:,j,:]
        p=wilcoxon(dc,axis=0,alternative="greater",zero_method="wilcox",
                   correction=True,method="approx").pvalue
        pC[:,j]=np.where(np.max(np.abs(dc),axis=0)<=1e-14,1.,p)
        da=dA[:,j]
        pA[j]=1. if np.max(np.abs(da))<=1e-14 else float(
            wilcoxon(da,alternative="greater",zero_method="wilcox",
                     correction=True,method="approx").pvalue)
    p_all=np.column_stack([pC,np.broadcast_to(pA,(n,6))])
    padj=holm(p_all)
    meanC=dC.mean(axis=0).T
    meanA=np.broadcast_to(dA.mean(axis=0),(n,6))
    sigC=(meanC>0)&(padj[:,:6]<ALPHA)
    sigA=(meanA>0)&(padj[:,6:]<ALPHA)
    firstC=first_level(sigC)
    firstA=first_level(sigA)
    supported=np.isfinite(firstC)&np.isfinite(firstA)&(firstC<firstA)
    # Comprobación contra H7_C01, que ya fue auditado en el paso anterior.
    expectedC=config.H5_primera_poda_C.to_numpy(float)
    expectedA=config.H5_primera_poda_exactitud.to_numpy(float)
    expectedSupported=config.H5_orden_grupal_Holm_NO_orden_individual.astype(bool).to_numpy()
    sameC=np.all(np.isclose(firstC,expectedC,atol=1e-12,equal_nan=True))
    sameA=np.all(np.isclose(firstA,expectedA,atol=1e-12,equal_nan=True))
    sameS=np.array_equal(supported,expectedSupported)
    if not (sameC and sameA and sameS):
        bad=np.flatnonzero(~(np.isclose(firstC,expectedC,equal_nan=True)&
                             np.isclose(firstA,expectedA,equal_nan=True)&
                             (supported==expectedSupported)))
        raise ValueError("H5 no reproduce la matriz consolidada. Filas: "+str(bad[:10]))
    # Precedencia descriptiva por semilla, no inferencial:
    # primer cambio NEGATIVO de C y exactitud respecto de baseline.
    # No utilizar una tolerancia para definir disminución excepto para
    # neutralizar el ruido de redondeo de C.
    individualC=dC>1e-12
    individualA=np.broadcast_to((dA>1e-12)[:,:,None],individualC.shape)
    idxC=np.argmax(individualC,axis=1)
    idxA=np.argmax(individualA,axis=1)
    anyC=individualC.any(axis=1)
    anyA=individualA.any(axis=1)
    firstIndC=np.where(anyC,LEVELS[idxC],np.nan)
    firstIndA=np.where(anyA,LEVELS[idxA],np.nan)
    earlier=np.isfinite(firstIndC)&np.isfinite(firstIndA)&(firstIndC<firstIndA)
    equal=np.isfinite(firstIndC)&np.isfinite(firstIndA)&(firstIndC==firstIndA)
    later=np.isfinite(firstIndC)&np.isfinite(firstIndA)&(firstIndC>firstIndA)
    unknown=~(np.isfinite(firstIndC)&np.isfinite(firstIndA))
    nEarlier=earlier.sum(axis=0)
    nEqual=equal.sum(axis=0)
    nLater=later.sum(axis=0)
    nUnknown=unknown.sum(axis=0)
    if not np.array_equal(nEarlier+nEqual+nLater+nUnknown,np.full(n,20)):
        raise ValueError("La clasificación individual no suma 20.")
    details=config[["integration","phi0","weight_id"]+
                   [f"lambda{k}" for k in range(1,6)]].copy()
    details["H5_primera_poda_C_Holm"]=firstC
    details["H5_primera_poda_accuracy_Holm"]=firstA
    details["H5_precedencia_grupal_Holm"]=supported
    details["H5_semillas_C_antes_accuracy"]=nEarlier
    details["H5_semillas_C_igual_accuracy"]=nEqual
    details["H5_semillas_C_despues_accuracy"]=nLater
    details["H5_semillas_sin_ambos_descensos"]=nUnknown
    details["H5_fraccion_semillas_C_antes_accuracy"]=nEarlier/20
    details["H5_todas_20_semillas_C_antes_accuracy"]=(nEarlier==20)
    details["H5_mayoria_estricta_11_de_20"]=(nEarlier>=11)
    summary=details.groupby(["integration","phi0"],dropna=False).agg(
        configuraciones=("weight_id","size"),
        precedencia_grupal_Holm=("H5_precedencia_grupal_Holm","sum"),
        mayoria_individual_11_de_20=("H5_mayoria_estricta_11_de_20","sum"),
        unanimidad_individual_20_de_20=("H5_todas_20_semillas_C_antes_accuracy","sum"),
        media_fraccion_individual=("H5_fraccion_semillas_C_antes_accuracy","mean"),
        min_fraccion_individual=("H5_fraccion_semillas_C_antes_accuracy","min"),
        max_fraccion_individual=("H5_fraccion_semillas_C_antes_accuracy","max")
    ).reset_index()
    # Datos longitudinales de 20 semillas por variante, sin suponer independencia
    # entre las 3507 parametrizaciones.
    individual=config[["integration","phi0","weight_id"]].loc[
        config.index.repeat(20)].reset_index(drop=True)
    individual["seed"]=np.tile(seeds,n)
    individual["primera_poda_C_observada"]=firstIndC.T.reshape(-1)
    individual["primera_poda_accuracy_observada"]=firstIndA.T.reshape(-1)
    individual["C_antes_accuracy"]=earlier.T.reshape(-1)
    individual["C_igual_accuracy"]=equal.T.reshape(-1)
    individual["C_despues_accuracy"]=later.T.reshape(-1)
    individual["sin_ambos_descensos"]=unknown.T.reshape(-1)
    tests=config[["integration","phi0","weight_id"]].loc[
        config.index.repeat(12)].reset_index(drop=True)
    tests["medida"]=np.tile(["C"]*6+["accuracy"]*6,n)
    tests["poda"]=np.tile(np.r_[LEVELS,LEVELS],n)
    tests["diferencia_media_baseline_menos_poda"]=np.column_stack([meanC,meanA]).reshape(-1)
    tests["p_wilcoxon_unilateral"]=p_all.reshape(-1)
    tests["p_Holm_12"]=padj.reshape(-1)
    tests["reduccion_positiva_significativa_Holm"]=np.column_stack([sigC,sigA]).reshape(-1)
    ref=details[(details.integration=="normalized")&
        (np.isclose(details.phi0,.35,atol=1e-12))&(details.weight_id=="equal")]
    if len(ref)!=1 or not bool(ref.H5_precedencia_grupal_Holm.iloc[0]):
        raise ValueError("Referencia H5 no reproducida.")
    out.mkdir(parents=True,exist_ok=True)
    for frame,path in zip([details,summary,individual,tests],paths[:4]):
        frame.to_csv(path,index=False)
    audit={
        "estado":"H7_H5_SENSIBILIDAD_EXPLORATORIA_NO_CONFIRMACION",
        "hipotesis":"H7: robustez H1-H5 frente a lambda_k, phi0 y variante de integracion",
        "n_configuraciones":n,"n_semillas":20,"n_niveles_poda":6,
        "n_contrastes_Holm_por_configuracion":12,
        "prueba":"Wilcoxon unilateral greater; zero_method wilcox; correction True; method approx",
        "criterio_grupal":"primera poda significativa C estrictamente menor que primera poda significativa accuracy",
        "criterio_individual":"primera poda con disminucion observada C estrictamente menor que accuracy por semilla; descriptivo",
        "comparacion_matriz_previa":{"primer_C":bool(sameC),"primer_accuracy":bool(sameA),"criterio_grupal":bool(sameS)},
        "totales":{
            "precedencia_grupal_Holm":int(supported.sum()),
            "mayoria_estricta_individual_11_de_20":int((nEarlier>=11).sum()),
            "unanimidad_individual_20_de_20":int((nEarlier==20).sum())
        },
        "referencia_pesos_iguales_phi0_035":ref.to_dict(orient="records")[0],
        "fuentes_sha256":{"H5_original.csv":sha(original),
                         "H7_H1_H5_matriz_consolidada.csv":sha(matrix)},
        "advertencias":[
            "El análisis individual es descriptivo, no prueba inferencial de precedencia.",
            "La primera disminución observada puede ser muy sensible al ruido.",
            "Las 3507 configuraciones comparten los mismos datos y no son independientes.",
            "El procedimiento Wilcoxon approx conserva la convención exploratoria anterior; no sustituye el protocolo confirmatorio original.",
            "No se corrige selección entre las 3507 configuraciones.",
            "No se incluyen integración causal-temporal ni agregaciones alternativas.",
            "No se modifican H1-H6 ni se generan imágenes."
        ],
        "salidas_sha256":{p.name:sha(p) for p in paths[:4]}
    }
    paths[4].write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print("H7_08 completado. Configuraciones:",n)
    print("Precedencia grupal Holm:",int(supported.sum()),"/",n)
    print("Mayoría individual estricta:",int((nEarlier>=11).sum()),"/",n)
    print("Unanimidad individual:",int((nEarlier==20).sum()),"/",n)
    print("Referencia phi0=.35, pesos iguales: primera poda C=",
          float(ref.H5_primera_poda_C_Holm.iloc[0]),
          "accuracy=",float(ref.H5_primera_poda_accuracy_Holm.iloc[0]))
    print("Salidas:",out)
    print("No se han generado imágenes SVG.")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print("ERROR H7_08:",str(exc),file=sys.stderr)
        sys.exit(1)
