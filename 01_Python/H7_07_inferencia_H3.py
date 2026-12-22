#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_07 — Inferencia de H3 para la malla H7 (sin modificar H1-H6).

Uso (desde Proyecto_IEEE/01_Python):
    python3 H7_07_inferencia_H3.py

Salidas exclusivas en 02_Data/H7/Resultados_Python:
  H7_C05_H3_inferencia_3507.csv
  H7_C06_H3_resumen_inferencial.csv
  H7_C07_H3_bootstrap_referencia.csv
  H7_07_auditoria_H3.json

No genera SVG. No presenta los tests exploratorios de H7 como confirmatorios.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

N_PERM = 10_000
N_BOOT_BASELINE = 10_000
SEED = 20261208
ALPHA = .05
EXPECTED = {
    "H3": "f365532b24165e676fa61b21f9faff77d9ddcfa00ededb3fc9428e68bfec2a84",
    "H3_levels": "12f22898eb82ffa133dff67d13923b43f8ae066d0ff180103a69a2b0ed0d023c",
    "matriz": "d1ab180335a835f4e509323f959a5053ae1eef3640d51284bc0443ecb073ed01",
}

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rank_standardize(x: np.ndarray, axis=0) -> np.ndarray:
    r = rankdata(x, axis=axis, method="average")
    r = r - r.mean(axis=axis, keepdims=True)
    norm = np.sqrt(np.sum(r*r, axis=axis, keepdims=True))
    if np.any(norm <= 0):
        raise ValueError("Se detectó una variable de rango constante.")
    return r / norm

def h3_variant_matrix(rec: pd.DataFrame, configs: pd.DataFrame, conditions: list[str]) -> np.ndarray:
    """Construye C para cada configuración y promedia las 20 semillas."""
    g = rec.groupby("condition", sort=True)
    phi = g.phi.apply(lambda s: s.to_numpy(dtype=float))
    components = [g[f"c{k}"].mean().reindex(conditions).to_numpy(float) for k in range(2,6)]
    other = np.column_stack(components)
    ratio = g.c1_ratio.mean().reindex(conditions).to_numpy(float)
    # La no linealidad exige promediar c1(phi_semilla), no transformar phi_media.
    out = np.empty((len(conditions),len(configs)), dtype=float)
    phi_by_cond = [phi.loc[c] for c in conditions]
    W = configs[[f"lambda{k}" for k in range(1,6)]].to_numpy(dtype=float)
    for integ, scale in configs[["integration","phi0"]].drop_duplicates().itertuples(index=False, name=None):
        idx = np.flatnonzero(
            (configs.integration.to_numpy() == integ) &
            ((np.isnan(configs.phi0.to_numpy()) if pd.isna(scale) else
              np.isclose(configs.phi0.to_numpy(),scale,rtol=0,atol=1e-12)))
        )
        if integ == "ratio":
            c1 = ratio
        elif integ == "normalized":
            c1 = np.array([np.clip(-np.expm1(-p / scale),0,1).mean() for p in phi_by_cond])
        else:
            raise ValueError("Integración desconocida: "+str(integ))
        X = np.column_stack([c1,other])
        out[:,idx] = X @ W[idx,:].T
    return out

def main() -> None:
    here = Path(__file__).resolve().parent
    if here.name != "01_Python" or not (here.parent/"02_Data").is_dir():
        raise ValueError("El programa debe estar en Proyecto_IEEE/01_Python.")
    data = here.parent/"02_Data"/"H7"
    orig = data/"datos_originales"
    con = data/"datos_consolidados"
    dest = data/"Resultados_Python"
    files = {
        "H3": orig/"H3_original.csv",
        "H3_levels": orig/"H3_levels_original.csv",
        "matriz": con/"H7_H1_H5_matriz_consolidada.csv",
    }
    for key, f in files.items():
        if not f.is_file():
            raise FileNotFoundError("Falta archivo: "+str(f))
        if sha256(f) != EXPECTED[key]:
            raise ValueError("Huella SHA-256 incompatible: "+str(f))
    outfiles = [
        dest/"H7_C05_H3_inferencia_3507.csv",
        dest/"H7_C06_H3_resumen_inferencial.csv",
        dest/"H7_C07_H3_bootstrap_referencia.csv",
        dest/"H7_07_auditoria_H3.json",
    ]
    existing = [str(f) for f in outfiles if f.exists()]
    if existing:
        raise FileExistsError("No se sobrescribirán archivos previos:\n"+"\n".join(existing))
    rec = pd.read_csv(files["H3"])
    lev = pd.read_csv(files["H3_levels"])
    mat = pd.read_csv(files["matriz"])
    if len(rec)!=580 or len(lev)!=580 or len(mat)!=3507:
        raise ValueError("Tamaños incompatibles con los archivos auditados.")
    if rec.duplicated(["seed","condition"]).any() or lev.duplicated(["seed","condition"]).any():
        raise ValueError("Registros duplicados de semilla y condición.")
    if rec.seed.nunique()!=20 or rec.condition.nunique()!=29:
        raise ValueError("Diseño experimental H3 no coincide.")
    merged = rec.merge(lev[["seed","condition","k_mean","L"]],
                       on=["seed","condition"], validate="one_to_one")
    if len(merged)!=580 or merged[["k_mean","L"]].isna().any().any():
        raise ValueError("Fallo al emparejar indicadores jerárquicos.")
    base = merged[merged.condition=="baseline"].sort_values("seed")
    duplicate = merged[merged.condition=="ge_1.0"].sort_values("seed")
    for field in ["phi","c1","c2","c3","c4","c5","C","k_mean","L"]:
        if not np.allclose(base[field],duplicate[field],atol=1e-12,rtol=0):
            raise ValueError("H3: ge_1.0 no coincide con baseline: "+field)
    unique = merged[merged.condition!="ge_1.0"].copy()
    conditions = sorted(unique.condition.unique())
    if len(conditions)!=28 or len(unique)!=560:
        raise ValueError("H3 debe tener 28 condiciones y 560 registros analíticos.")
    means = unique.groupby("condition")[["k_mean","L"]].mean().reindex(conditions)
    cmat = h3_variant_matrix(unique,mat,conditions)
    rC = rank_standardize(cmat,axis=0)
    rK = rank_standardize(means.k_mean.to_numpy(dtype=float))
    rL = rank_standardize(means.L.to_numpy(dtype=float))
    rhoK = rK @ rC
    rhoL = rL @ rC
    if not np.allclose(rhoK,mat.H3_rho_C_kappa_descriptivo,atol=1e-12):
        raise ValueError("No se reproducen las correlaciones C-kappa de la matriz.")
    if not np.allclose(rhoL,mat.H3_rho_C_L_descriptivo,atol=1e-12):
        raise ValueError("No se reproducen las correlaciones C-L de la matriz.")
    # Las mismas 10000 permutaciones para todas las variantes permiten una
    # comparación pareada; no confieren independencia entre configuraciones.
    rng=np.random.default_rng(SEED)
    permutations=np.array([rng.permutation(28) for _ in range(N_PERM)],dtype=np.int32)
    # Matriz de 10000 x 28, producto por bloques para limitar memoria.
    permK = rK[permutations]
    permL = rL[permutations]
    pK=np.empty(len(mat),dtype=float)
    pL=np.empty(len(mat),dtype=float)
    for start in range(0,len(mat),128):
        end=min(start+128,len(mat))
        nullK=permK @ rC[:,start:end]
        nullL=permL @ rC[:,start:end]
        pK[start:end]=(1+np.count_nonzero(np.abs(nullK)>=np.abs(rhoK[start:end])[None,:]-1e-14,axis=0))/(N_PERM+1)
        pL[start:end]=(1+np.count_nonzero(np.abs(nullL)>=np.abs(rhoL[start:end])[None,:]-1e-14,axis=0))/(N_PERM+1)
    # Holm para dos pruebas bilaterales preespecificadas (H3 original).
    # La fórmula de Holm para dos hipótesis: p_menor*2, p_mayor=max(p_mayor, p_menor*2)
    adjK=np.where(pK<=pL,np.minimum(1,2*pK),np.minimum(1,np.maximum(pK,2*pL)))
    adjL=np.where(pL<=pK,np.minimum(1,2*pL),np.minimum(1,np.maximum(pL,2*pK)))
    result=mat[["integration","phi0","weight_id"]+
               [f"lambda{k}" for k in range(1,6)]].copy()
    result["H3_rho_C_kappa"]=rhoK
    result["H3_p_permutacion_bilateral_kappa"]=pK
    result["H3_p_Holm_kappa"]=adjK
    result["H3_rho_C_L"]=rhoL
    result["H3_p_permutacion_bilateral_L"]=pL
    result["H3_p_Holm_L"]=adjL
    result["H3_kappa_positiva_y_Holm"]=((rhoK>0)&(adjK<ALPHA))
    result["H3_L_positiva_y_Holm"]=((rhoL>0)&(adjL<ALPHA))
    result["H3_dos_asociaciones_positivas_y_Holm"]=(
        result.H3_kappa_positiva_y_Holm & result.H3_L_positiva_y_Holm)
    # Intervalos bootstrap de la configuración de referencia, a título de
    # verificación adicional: no deben sustituir los IC originales del artículo.
    baseline=np.flatnonzero((mat.integration=="normalized")&
        (np.isclose(mat.phi0,.35,atol=1e-12))&(mat.weight_id=="equal"))
    if len(baseline)!=1:
        raise ValueError("No hay una sola configuración basal.")
    j=int(baseline[0])
    rngb=np.random.default_rng(SEED+1)
    bootstrap=[]
    for _ in range(N_BOOT_BASELINE):
        inds=rngb.integers(0,28,28)
        x=cmat[inds,j]
        bootstrap.append((spearmanr(x,means.k_mean.to_numpy()[inds]).statistic,
                          spearmanr(x,means.L.to_numpy()[inds]).statistic))
    boots=np.array(bootstrap,dtype=float)
    if not np.isfinite(boots).all():
        raise ValueError("Bootstrap contiene resultados no finitos.")
    ciK=np.quantile(boots[:,0],[.025,.975])
    ciL=np.quantile(boots[:,1],[.025,.975])
    ci=pd.DataFrame([
        {"asociacion":"C-kappa","rho":rhoK[j],"p_permutacion":pK[j],
         "p_Holm":adjK[j],"IC95_inferior":ciK[0],"IC95_superior":ciK[1]},
        {"asociacion":"C-L","rho":rhoL[j],"p_permutacion":pL[j],
         "p_Holm":adjL[j],"IC95_inferior":ciL[0],"IC95_superior":ciL[1]}
    ])
    summary=result.groupby(["integration","phi0"],dropna=False).agg(
        configuraciones=("weight_id","size"),
        H3_kappa_positiva_Holm=("H3_kappa_positiva_y_Holm","sum"),
        H3_L_positiva_Holm=("H3_L_positiva_y_Holm","sum"),
        H3_ambas_positivas_Holm=("H3_dos_asociaciones_positivas_y_Holm","sum")
    ).reset_index()
    dest.mkdir(parents=True,exist_ok=True)
    result.to_csv(outfiles[0],index=False)
    summary.to_csv(outfiles[1],index=False)
    ci.to_csv(outfiles[2],index=False)
    audit={
        "estado":"INFERENCIA_H3_EXPLORATORIA_H7_NO_DICTAMEN_FINAL",
        "n_configuraciones":3507,"n_condiciones_independientes_analiticas":28,
        "n_registros_originales":580,"n_registros_analiticos":560,
        "n_permutaciones":N_PERM,"n_bootstrap_referencia":N_BOOT_BASELINE,
        "semilla_permutaciones":SEED,"semilla_bootstrap":SEED+1,
        "pruebas":"dos contrastes bilaterales, permutacion compartida, correccion Holm por configuracion",
        "sha256_fuentes":{k:sha256(v) for k,v in files.items()},
        "referencia":ci.to_dict(orient="records"),
        "totales":{"H3_kappa_positiva_Holm":int(result.H3_kappa_positiva_y_Holm.sum()),
                   "H3_L_positiva_Holm":int(result.H3_L_positiva_y_Holm.sum()),
                   "H3_ambas_positivas_Holm":int(result.H3_dos_asociaciones_positivas_y_Holm.sum())},
        "advertencias":[
            "Los p de la referencia pueden diferir de los originales por el generador de permutaciones y semilla.",
            "Los intervalos bootstrap recalculados NO sustituyen los intervalos originales H3.",
            "Las 3507 configuraciones no son experimentos independientes.",
            "La correccion Holm solo cubre los dos contrastes H3 dentro de cada configuracion; no corrige seleccion entre 3507 configuraciones.",
            "La intercambiabilidad de condiciones experimentales no esta demostrada.",
            "H3 original obtuvo apoyo para C-kappa, pero no para C-L: no declarar H3 integralmente confirmada.",
            "Faltan variantes causales y otras agregaciones matematicas de H7.",
            "No se modifica ningun archivo H1-H6 ni se generan SVG."
        ],
        "sha256_salidas":{f.name:sha256(f) for f in outfiles[:3]}
    }
    outfiles[3].write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf-8")
    print("H7_07 COMPLETADO — inferencia H3 sobre 3507 configuraciones")
    print("Configuración basal:\n"+ci.to_string(index=False))
    print("Totales:\n"+json.dumps(audit["totales"],indent=2))
    print("Salidas:",dest)
    print("No se generaron imágenes. H7 sigue pendiente de análisis adicionales.")

if __name__=="__main__":
    try:
        main()
    except Exception as error:
        print("ERROR H7_07:",error,file=sys.stderr)
        sys.exit(1)
