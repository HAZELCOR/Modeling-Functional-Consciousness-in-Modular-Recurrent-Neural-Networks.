#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_09: integración trazable H1-H5. No altera fuentes ni genera SVG."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd

KEY = ["integration","phi0","weight_id"]
W = [f"lambda{k}" for k in range(1,6)]
N = 3507

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def verify_file(path, sha):
    if not path.is_file(): raise FileNotFoundError(f"No existe: {path}")
    if digest(path)!=sha: raise ValueError(f"SHA-256 no coincide: {path}")

def same(a,b):
    if len(a)!=len(b): raise ValueError("Diferente número de configuraciones")
    for col in ["integration","weight_id"]:
        if not (a[col].astype(str).to_numpy()==b[col].astype(str).to_numpy()).all():
            raise ValueError("Desalineación: "+col)
    for col in ["phi0"]+W:
        if not np.allclose(a[col].to_numpy(float),b[col].to_numpy(float),
                           rtol=0,atol=1e-12,equal_nan=True):
            raise ValueError("Desalineación numérica: "+col)

def main():
    py=Path(__file__).resolve().parent
    if py.name!="01_Python" or not (py.parent/"02_Data"/"H7").is_dir():
        raise ValueError("Ubica H7_09 en Proyecto_IEEE/01_Python")
    h7=py.parent/"02_Data"/"H7"
    out=h7/"Resultados_Python"
    inputs={
        "matriz":out/"H7_C01_matriz_3507_configuraciones.csv",
        "h3":out/"H7_C05_H3_inferencia_3507.csv",
        "h5":out/"H7_C08_H5_robustez_3507.csv",
        "m0":out/"H7_manifiesto_integridad.json",
        "m3":out/"H7_07_auditoria_H3.json",
        "m5":out/"H7_08_auditoria_H5.json",
    }
    for name,p in inputs.items():
        if not p.is_file(): raise FileNotFoundError(f"Falta {name}: {p}")
    m0=json.loads(inputs["m0"].read_text(encoding="utf-8"))
    m3=json.loads(inputs["m3"].read_text(encoding="utf-8"))
    m5=json.loads(inputs["m5"].read_text(encoding="utf-8"))
    verify_file(inputs["matriz"],m0["resultados_csv_sha256"][inputs["matriz"].name])
    verify_file(inputs["h3"],m3["sha256_salidas"][inputs["h3"].name])
    verify_file(inputs["h5"],m5["salidas_sha256"][inputs["h5"].name])
    for p in [inputs["matriz"],inputs["h3"],inputs["h5"]]:
        if not (h7/"datos_consolidados"/"H7_H1_H5_matriz_consolidada.csv").is_file():
            raise FileNotFoundError("Falta matriz consolidada original de H7.")
    con=h7/"datos_consolidados"/"H7_H1_H5_matriz_consolidada.csv"
    verify_file(con,m0["matriz_sha256"])
    df=pd.read_csv(inputs["matriz"])
    d3=pd.read_csv(inputs["h3"])
    d5=pd.read_csv(inputs["h5"])
    if any(len(d)!=N for d in [df,d3,d5]): raise ValueError("Se esperan 3507 filas por matriz.")
    for d in [df,d3,d5]:
        if d[KEY].duplicated().any(): raise ValueError("Claves duplicadas.")
        if not np.allclose(d[W].sum(axis=1),1,rtol=0,atol=1e-12): raise ValueError("Pesos inválidos.")
    same(df,d3);same(df,d5)
    if not np.allclose(df.H3_rho_C_kappa_descriptivo,d3.H3_rho_C_kappa,atol=1e-12):
        raise ValueError("Correlación kappa discordante.")
    if not np.allclose(df.H3_rho_C_L_descriptivo,d3.H3_rho_C_L,atol=1e-12):
        raise ValueError("Correlación L discordante.")
    if not (df.H5_orden_grupal_Holm_NO_orden_individual.to_numpy(bool)==
            d5.H5_precedencia_grupal_Holm.to_numpy(bool)).all():
        raise ValueError("H5 no coincide con matriz previa.")
    if not np.allclose(df.H5_primera_poda_C,d5.H5_primera_poda_C_Holm,equal_nan=True):
        raise ValueError("H5: nivel primera poda C discordante.")
    if not np.allclose(df.H5_primera_poda_exactitud,d5.H5_primera_poda_accuracy_Holm,equal_nan=True):
        raise ValueError("H5: nivel primera poda exactitud discordante.")
    r=df[KEY+W].copy()
    r["H1_tres_contrastes_exploratorios"]=df.H1_criterio_tres_contrastes.astype(bool)
    r["H2_cuatro_contrastes_exploratorios"]=df.H2_criterio_cuatro_contrastes.astype(bool)
    r["H3_kappa_rho"]=d3.H3_rho_C_kappa
    r["H3_kappa_p_Holm"]=d3.H3_p_Holm_kappa
    r["H3_kappa_positiva_significativa"]=d3.H3_kappa_positiva_y_Holm.astype(bool)
    r["H3_L_rho"]=d3.H3_rho_C_L
    r["H3_L_p_Holm"]=d3.H3_p_Holm_L
    r["H3_L_positiva_significativa_EXPLORATORIA"]=d3.H3_L_positiva_y_Holm.astype(bool)
    r["H4_cuatro_contrastes_exploratorios"]=df.H4_cuatro_contrastes.astype(bool)
    r["H5_precedencia_grupal_Holm_exploratoria"]=d5.H5_precedencia_grupal_Holm.astype(bool)
    r["H5_primera_poda_C"]=d5.H5_primera_poda_C_Holm
    r["H5_primera_poda_accuracy"]=d5.H5_primera_poda_accuracy_Holm
    r["H5_n_semillas_precedencia_individual"]=d5.H5_semillas_C_antes_accuracy
    cols=["H1_tres_contrastes_exploratorios","H2_cuatro_contrastes_exploratorios",
          "H3_kappa_positiva_significativa","H4_cuatro_contrastes_exploratorios",
          "H5_precedencia_grupal_Holm_exploratoria"]
    r["H7_cinco_criterios_respaldados_originalmente_EXPLORATORIO"]=r[cols].all(axis=1)
    r["H7_n_criterios_mantenidos_0_a_5"]=r[cols].sum(axis=1)
    # El criterio no respaldado originalmente C-L NO entra en la intersección.
    if not (r["H7_cinco_criterios_respaldados_originalmente_EXPLORATORIO"]<=
            df.H1_H2_H4_H5_simultaneos_EXPLORATORIO).all():
        raise ValueError("Inconsistencia entre intersecciones.")
    equal=r[(r.integration=="normalized")&np.isclose(r.phi0,.35)&(r.weight_id=="equal")]
    if len(equal)!=1: raise ValueError("Referencia basal no es única.")
    base=equal.iloc[0]
    if not (base[cols].all() and np.isclose(base.H5_primera_poda_C,.7) and
            np.isclose(base.H5_primera_poda_accuracy,.8)):
        raise ValueError("No se reproduce la configuración basal.")
    summary=r.groupby(["integration","phi0"],dropna=False).agg(
        n=("weight_id","size"),
        H1=(cols[0],"sum"),H2=(cols[1],"sum"),
        H3_kappa=(cols[2],"sum"),H4=(cols[3],"sum"),
        H5=(cols[4],"sum"),
        cinco_criterios=("H7_cinco_criterios_respaldados_originalmente_EXPLORATORIO","sum"),
        H3_L_nuevo_no_confirmatorio=("H3_L_positiva_significativa_EXPLORATORIA","sum")
    ).reset_index()
    for col in ["H1","H2","H3_kappa","H4","H5","cinco_criterios","H3_L_nuevo_no_confirmatorio"]:
        summary[col+"_porcentaje"]=100*summary[col]/summary.n
    overall={"n":N,"H1":int(r[cols[0]].sum()),"H2":int(r[cols[1]].sum()),
        "H3_kappa":int(r[cols[2]].sum()),"H4":int(r[cols[3]].sum()),
        "H5":int(r[cols[4]].sum()),
        "cinco_criterios":int(r["H7_cinco_criterios_respaldados_originalmente_EXPLORATORIO"].sum()),
        "H3_L_no_confirmatorio":int(r["H3_L_positiva_significativa_EXPLORATORIA"].sum())}
    names=[
        "H7_C12_integracion_H1_H5_3507.csv",
        "H7_C13_resumen_integrado_por_variante.csv",
        "H7_09_auditoria_integracion.json"
    ]
    files=[out/x for x in names]
    if any(p.exists() for p in files):
        raise FileExistsError("Se impide sobrescribir: "+", ".join(str(p) for p in files if p.exists()))
    r.to_csv(files[0],index=False)
    summary.to_csv(files[1],index=False)
    audit={
        "estado":"H7_INTERSECCION_EXPLORATORIA_NO_CONFIRMACION",
        "hipotesis":"Robustez H1-H5 ante lambda, phi0 y variante de integracion",
        "n_configuraciones":N,
        "criterios_originalmente_respaldados":cols,
        "exclusion_del_criterio_conjunto":"H3 C-L no fue significativa en el análisis original; no se exige que sea significativa para mantener las conclusiones originales.",
        "resultados":overall,
        "fuentes_sha256":{k:digest(v) for k,v in inputs.items()},
        "matriz_consolidada_sha256":digest(con),
        "salidas_sha256":{files[0].name:digest(files[0]),files[1].name:digest(files[1])},
        "limitaciones":[
            "Intersección descriptiva exploratoria, no prueba confirmatoria global de H7.",
            "H1, H2 y H4 utilizan criterios consolidados previamente; este script no recalcula sus pruebas originales.",
            "H3 usa p por permutación y Holm dentro de configuración; no controla búsqueda en 3507 configuraciones.",
            "H5 usa la convención exploratoria Wilcoxon approx y Holm; no sustituye el protocolo confirmatorio original.",
            "Las 3507 configuraciones comparten datos y no son independientes.",
            "El muestreo Dirichlet no demuestra robustez universal sobre el simplex.",
            "Faltan integración causal temporal y variantes de agregación del capítulo III.",
            "No se alteran fuentes H1-H6; no se generan SVG."
        ]}
    files[2].write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print("H7_09 COMPLETADO; 3507 configuraciones")
    print(json.dumps(overall,ensure_ascii=False,indent=2))
    print("Referencia basal: cinco criterios exploratorios mantenidos")
    print("Salidas:",out)
    print("No se generan SVG. No se declara confirmación de H7.")

if __name__=="__main__":
    try: main()
    except Exception as exc:
        print("ERROR H7_09:",exc,file=sys.stderr)
        sys.exit(1)
