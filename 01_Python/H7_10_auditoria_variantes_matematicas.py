#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_10: auditoria matematica y reconstruccion de agregaciones; NO prueba H7.
Ubicar en Proyecto_IEEE/01_Python. Salidas nuevas en 02_Data/H7/Resultados_Python.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED = {
"H1_resultados(1).csv":"ff4f0227006f6929d7270ccc0d4f94e7e6848cad31dcb442d7b2fc86625d5bf5",
"H2_original.csv":"0425506dcbace9f0be6aec427bf3f7bc614f2772af2bcdc9f8fd8b1e86c66f96",
"H3_original.csv":"f365532b24165e676fa61b21f9faff77d9ddcfa00ededb3fc9428e68bfec2a84",
"H4_original.csv":"3c3e1ca18561687937e3245d83d093717655a0b8065008c9f4f6f82a3e84c502",
"H5_original.csv":"f549c7d07eb4eebdae44676e517aff0823212a54a994e8be9a4dbbda9bbba04e",
}
PHI_SCALES = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
METHODS = ("arithmetic","quadratic","geometric","harmonic","minimum","penalized","hierarchical")
COMPONENTS = ("c1","c2","c3","c4","c5")
MAX_ROWS = sum((40,60,580,160,140))*7*7

def digest(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def require(test:bool, msg:str)->None:
    if not test: raise ValueError("ERROR DE AUDITORIA: "+msg)

def aggregate(c:np.ndarray,method:str)->np.ndarray:
    """Cada fila representa un registro; pesos iguales, como en eqs. 17-20."""
    c=np.asarray(c,dtype=np.float64)
    require(c.ndim==2 and c.shape[1]==5,"dimensiones de componentes invalidas")
    require(np.all(np.isfinite(c)) and np.all((c>=-1e-12)&(c<=1+1e-12)),
            "componentes fuera de [0,1]")
    c=np.clip(c,0,1)
    if method=="arithmetic": y=np.mean(c,axis=1)
    elif method=="quadratic": y=np.sqrt(np.mean(c*c,axis=1))
    elif method=="geometric":
        y=np.zeros(len(c))
        good=np.all(c>0,axis=1)
        y[good]=np.exp(np.mean(np.log(c[good]),axis=1))
    elif method=="harmonic":
        y=np.zeros(len(c))
        good=np.all(c>0,axis=1)
        y[good]=1/np.mean(1/c[good],axis=1)
    elif method=="minimum": y=np.min(c,axis=1)
    elif method=="penalized": y=np.maximum(0,np.mean(c,axis=1)-0.5*np.std(c,axis=1,ddof=0))
    elif method=="hierarchical":
        y=np.sqrt(np.sqrt(c[:,0]*c[:,1])*np.mean(c[:,2:],axis=1))
    else: raise ValueError(method)
    require(np.all(np.isfinite(y)) and np.all((y>=-1e-12)&(y<=1+1e-12)),
            "agregacion fuera de rango")
    return y

def catalog()->pd.DataFrame:
    rows=[
      ("17","arithmetic","AGREGACION","SI","Cinco componentes; pesos iguales","Indice original; control positivo"),
      ("17","geometric","AGREGACION","SI","Cinco componentes; pesos iguales","Cero componente implica indice cero"),
      ("18","quadratic","AGREGACION","SI","Cinco componentes; p=2","Media potencial; no cambia integracion"),
      ("18","harmonic","AGREGACION","SI","Cinco componentes; p=-1","Manejo exacto de componentes cero"),
      ("18","minimum","AGREGACION","SI","Cinco componentes; limite p->-infinito","El minimo es independiente de pesos positivos"),
      ("19","penalized","AGREGACION","SI","Cinco componentes; std poblacional ddof=0","Formula original no ponderada"),
      ("20","hierarchical","AGREGACION","SI","Cinco componentes; nucleo c1-c2, soporte c3-c5","Formula original no ponderada"),
      ("14","ratio","INTEGRACION","SI","Columna c1_ratio","Ya analizada con agregacion aritmetica; ahora cruces exploratorios"),
      ("9","normalized_phi0","INTEGRACION","SI","Columna phi y escala phi0","Seis escalas preexistentes"),
      ("15","causal_temporal_VAR1","INTEGRACION","NO","Estados por ensayo y tiempo; regresiones y covarianzas residuales","No reconstruible desde CSV agregados"),
      ("III-D","linear_phi_proxy","INTEGRACION","NO","Estados multivariados y particiones","Requiere datos dinamicos o simulaciones"),
      ("III-E","pca_standardized","AGREGACION","CONDICIONAL","Regla fija de ajuste PCA, orientacion y reescalado","No mezclar escalas ajustadas por condicion; evitar fuga de informacion"),
    ]
    return pd.DataFrame(rows,columns=["ecuacion","variante","clase","computable_ahora","insumos","limitacion"])

def main()->None:
    here=Path(__file__).resolve().parent
    root=here.parent
    require(here.name=="01_Python","colocar este programa en Proyecto_IEEE/01_Python")
    data=root/"02_Data"/"H7"
    inputs=data/"datos_originales"
    out=data/"Resultados_Python"
    require(inputs.is_dir() and out.is_dir(),"no existen las carpetas originales del proyecto")
    outfiles={
      "detalle":out/"H7_C14_agregaciones_matematicas_48020.csv",
      "resumen":out/"H7_C15_resumen_agregaciones.csv",
      "catalogo":out/"H7_C16_catalogo_viabilidad_matematica.csv",
      "auditoria":out/"H7_10_auditoria_matematica.json",
    }
    require(not any(p.exists() for p in outfiles.values()),
            "ya existe alguna salida H7_10; no se sobrescriben resultados")
    frames=[]
    info={}
    max_arith=0.
    max_geom=0.
    zeros=0
    for filename,sha in EXPECTED.items():
        p=inputs/filename
        require(p.is_file(),f"falta {p}")
        require(digest(p)==sha,f"SHA256 distinto en {filename}")
        df=pd.read_csv(p)
        need={"seed","condition","phi","c1_ratio","C","Cg",*COMPONENTS}
        require(need.issubset(df.columns),f"faltan columnas en {filename}")
        require(not df[list(need)].isna().any().any(),f"valores ausentes en {filename}")
        require(not df.duplicated(["seed","condition"]).any(),f"duplicados en {filename}")
        c=df[list(COMPONENTS)].to_numpy(dtype=float)
        phi=df["phi"].to_numpy(dtype=float)
        ratio=df["c1_ratio"].to_numpy(dtype=float)
        require(np.all(np.isfinite(phi)) and np.all(phi>=0),f"phi invalido en {filename}")
        require(np.all(np.isfinite(ratio)) and np.all((ratio>=0)&(ratio<=1)),f"ratio invalido en {filename}")
        arith=aggregate(c,"arithmetic")
        geom=aggregate(c,"geometric")
        err_a=float(np.max(np.abs(arith-df["C"].to_numpy(dtype=float))))
        err_g=float(np.max(np.abs(geom-df["Cg"].to_numpy(dtype=float))))
        require(err_a<1e-10 and err_g<1e-10,
                f"control positivo de C o Cg no reproduce {filename}: {err_a}, {err_g}")
        max_arith=max(max_arith,err_a)
        max_geom=max(max_geom,err_g)
        zeros+=int(np.any(c==0,axis=1).sum())
        info[filename]={"sha256":sha,"n_filas":len(df),
                        "error_max_C_original":err_a,"error_max_Cg_original":err_g}
        fields=df[["seed","condition"]].copy()
        fields.insert(0,"experimento",filename.replace("_original.csv","").replace("_resultados(1).csv",""))
        fields["accuracy_original"]=df["accuracy"].to_numpy(dtype=float)
        for mode,scale in [("normalized",v) for v in PHI_SCALES]+[("ratio",None)]:
            cc=c.copy()
            cc[:,0]=1-np.exp(-phi/scale) if scale is not None else ratio
            # Propiedades matematicas de las medias potenciales (control cruzado).
            m={name:aggregate(cc,name) for name in METHODS}
            tol=2e-12
            require(np.all(m["minimum"]<=m["harmonic"]+tol) and
                    np.all(m["harmonic"]<=m["geometric"]+tol) and
                    np.all(m["geometric"]<=m["arithmetic"]+tol) and
                    np.all(m["arithmetic"]<=m["quadratic"]+tol),
                    f"se viola el orden de medias potenciales en {filename}, {mode}, {scale}")
            require(np.all(m["penalized"]<=m["arithmetic"]+tol),
                    f"penalizacion supera media en {filename}, {mode}, {scale}")
            for method in METHODS:
                piece=fields.copy()
                piece["integration"]=mode
                piece["phi0"]=scale if scale is not None else np.nan
                piece["aggregation"]=method
                piece["C_alternativo"]=m[method]
                frames.append(piece)
    detail=pd.concat(frames,ignore_index=True)
    require(len(detail)==MAX_ROWS,f"esperadas {MAX_ROWS} filas, hay {len(detail)}")
    require(not detail.duplicated(["experimento","seed","condition","integration","phi0","aggregation"],
                                  keep=False).any(),
            "duplicados inesperados (la clave requiere phi0 no nulo para normalizadas)")
    group=["experimento","integration","phi0","aggregation"]
    summary=detail.groupby(group,dropna=False,sort=False)["C_alternativo"].agg(
       n="size",media="mean",desviacion="std",minimo="min",maximo="max").reset_index()
    require(len(summary)==5*7*7,"se esperaban 245 grupos experimentales")
    cat=catalog()
    detail.to_csv(outfiles["detalle"],index=False,float_format="%.17g")
    summary.to_csv(outfiles["resumen"],index=False,float_format="%.17g")
    cat.to_csv(outfiles["catalogo"],index=False)
    audit={
      "estado":"H7_10_AUDITORIA_MATEMATICA_NO_PRUEBA_INFERENCIAL",
      "n_registros_fuente":sum(v["n_filas"] for v in info.values()),
      "n_combinaciones_integracion_agregacion":49,
      "n_filas_detalle":len(detail),"n_filas_resumen":len(summary),
      "integraciones":["normalized phi0="+str(v) for v in PHI_SCALES]+["ratio"],
      "agregaciones":list(METHODS),
      "pesos":"iguales (0.2 cada componente); penalizada y jerarquica no ponderadas por definicion",
      "max_error_reproduccion_C":max_arith,
      "max_error_reproduccion_Cg":max_geom,
      "filas_originales_con_algun_componente_cero":zeros,
      "fuentes":info,
      "restricciones":[
        "No se realizan pruebas de hipotesis ni se reevalua H1-H5 en este paso.",
        "Las 49 combinaciones no son experimentos independientes.",
        "La variante causal-temporal requiere estados temporales; no se estima.",
        "La variante PCA exige protocolo de ajuste fijo; no se calcula.",
        "No se infiere un peso optimo ni una escala optima.",
        "Los experimentos H1-H5 pueden compartir registros; no se consideran independientes.",
        "Los indices con distintas agregaciones no son automaticamente intercambiables.",
        "No se generan SVG y no se modifican fuentes ni salidas anteriores."
      ],
      "salidas_sha256":{p.name:digest(p) for p in list(outfiles.values())[:3]}
    }
    outfiles["auditoria"].write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print("H7_10 COMPLETADO: auditoria matematica y reconstruccion de agregaciones")
    print("Registros originales:",audit["n_registros_fuente"])
    print("Filas reconstruidas:",len(detail),"resumen:",len(summary))
    print("Error maximo C:",max_arith,"Cg:",max_geom)
    print("Archivos:",*[str(p) for p in outfiles.values()],sep="\n - ")
    print("NO se ha realizado inferencia H1-H5; NO se han generado figuras.")

if __name__=="__main__":
    try:main()
    except Exception as exc:
        print(f"H7_10 DETENIDO: {exc}",file=sys.stderr)
        sys.exit(1)
