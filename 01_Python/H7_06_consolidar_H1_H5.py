#!/usr/bin/env python3
"""H7: consolidación controlada de las 3507 variantes H1-H5. No altera fuentes."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

H1_HASH="ff4f0227006f6929d7270ccc0d4f94e7e6848cad31dcb442d7b2fc86625d5bf5"
H5_HASH="f549c7d07eb4eebdae44676e517aff0823212a54a994e8be9a4dbbda9bbba04e"
H2_HASH="0425506dcbace9f0be6aec427bf3f7bc614f2772af2bcdc9f8fd8b1e86c66f96"
H3_HASH="f365532b24165e676fa61b21f9faff77d9ddcfa00ededb3fc9428e68bfec2a84"
LEVELS_HASH="12f22898eb82ffa133dff67d13923b43f8ae066d0ff180103a69a2b0ed0d023c"

def hashfile(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def key(df):
    return df.integration+"|"+df.weight_id+"|"+df.phi0.fillna(-1).round(8).astype(str)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prior-zip",type=Path,required=True)
    p.add_argument("--h4-detail",type=Path,required=True)
    p.add_argument("--h1",type=Path,required=True)
    p.add_argument("--h2",type=Path,required=True)
    p.add_argument("--h3",type=Path,required=True)
    p.add_argument("--levels",type=Path,required=True)
    p.add_argument("--h4",type=Path,required=True)
    p.add_argument("--h5",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    sources={"H1":(a.h1,H1_HASH),"H2":(a.h2,H2_HASH),
             "H3":(a.h3,H3_HASH),"H3_levels":(a.levels,LEVELS_HASH),
             "H5":(a.h5,H5_HASH)}
    for name,(path,expected) in sources.items():
        if hashfile(path)!=expected:
            raise ValueError(f"Huella incompatible para {name}: {path}")
    d1=pd.read_csv(a.h1);d2=pd.read_csv(a.h2)
    d3=pd.read_csv(a.h3);dl=pd.read_csv(a.levels)
    d4=pd.read_csv(a.h4);d5=pd.read_csv(a.h5)
    assert (len(d1),len(d2),len(d3),len(dl),len(d4),len(d5))==(40,60,580,580,160,140)
    assert sorted(d4.seed.unique())==list(range(200,220))
    assert d4.groupby("seed").size().eq(8).all()
    assert sorted(d5.seed.unique())==list(range(320,340))
    assert d5.groupby("seed").size().eq(7).all()
    assert sorted(d2.seed.unique())==list(range(100,120))
    assert d2.groupby("seed").size().eq(3).all()
    assert sorted(d3.seed.unique())==list(range(100,120))
    assert d3.groupby("seed").size().eq(29).all()
    # Igualdad numérica entre dos etiquetas de H3, sin borrar filas históricas.
    b=d3[d3.condition=="baseline"].sort_values("seed").reset_index(drop=True)
    g=d3[d3.condition=="ge_1.0"].sort_values("seed").reset_index(drop=True)
    assert len(b)==len(g)==20
    common=[c for c in b.columns if c in g.columns and
            pd.api.types.is_numeric_dtype(b[c])]
    assert np.allclose(b[common],g[common],rtol=0,atol=1e-12,equal_nan=True)
    for name,df in (("H1",d1),("H2",d2),("H3",d3),("H4",d4),("H5",d5)):
        if not np.allclose(df.C,df[["c1","c2","c3","c4","c5"]].mean(axis=1),
                           atol=1e-10):
            raise ValueError("Índice C inconsistente: "+name)
        if not np.allclose(df.c1,-np.expm1(-df.phi/.35),atol=1e-10):
            raise ValueError("Ecuación c1 inconsistente: "+name)
    with zipfile.ZipFile(a.prior_zip) as z:
        prev=pd.read_csv(io.BytesIO(z.read(
            "H7_H1_H2_H3_H5_COMPARACION_EXPLORATORIA.csv")))
        old_audit=json.loads(z.read("H7_H2_H3_integridad.json"))
    for name,keyname in (("H2", "H2_60"),("H3","recurrent_580"),
                         ("H3_levels","levels_580")):
        if old_audit["sources"][keyname]!=sources[name][1]:
            raise ValueError("El paquete anterior usa fuentes incompatibles.")
    h4=pd.read_csv(a.h4_detail)
    if len(prev)!=3507 or len(h4)!=3507:
        raise ValueError("Las dos mallas deben tener 3507 configuraciones.")
    prev["config_key"]=key(prev);h4["config_key"]=key(h4)
    if not prev.config_key.is_unique or not h4.config_key.is_unique:
        raise ValueError("Claves de configuración duplicadas.")
    joined=prev.merge(h4,on="config_key",validate="one_to_one",
                      suffixes=("_previous","_h4"))
    if len(joined)!=3507:
        raise ValueError("No coinciden todas las configuraciones.")
    for k in ("lambda1","lambda2","lambda3","lambda4","lambda5"):
        if not np.allclose(joined[k+"_previous"],joined[k+"_h4"],atol=0,rtol=0):
            raise ValueError("Pesos incompatibles: "+k)
    for k in ("integration","weight_id"):
        if not (joined[k+"_previous"]==joined[k+"_h4"]).all():
            raise ValueError("Identificador incompatible: "+k)
    if not np.allclose(joined.phi0_previous.fillna(-1),
                       joined.phi0_h4.fillna(-1),atol=0,rtol=0):
        raise ValueError("Escalas incompatibles.")
    baseline=joined[(joined.integration_previous=="normalized") &
                    (joined.phi0_previous==.35) &
                    (joined.weight_id_previous=="equal")]
    if len(baseline)!=1:
        raise ValueError("No existe una sola configuración original.")
    b=baseline.iloc[0]
    # Coherencia con artículo H1-H6: H3 = 28 medias; H5 primer Holm C=70%, accuracy=80%.
    if not np.isclose(b.h3_spearman_C_kmean,.6299945265462507,atol=1e-12):
        raise ValueError("Correlación original H3-κ no coincide.")
    if not np.isclose(b.h3_spearman_C_L,.17862201762533486,atol=1e-12):
        raise ValueError("Correlación original H3-L no coincide.")
    if not (np.isclose(b.h5_first_C,.7) and np.isclose(b.h5_first_accuracy,.8)):
        raise ValueError("Primeras reducciones H5 incompatibles.")
    if not (b.h1_supported and b.h2_four_reductions_holm and b.H4_supported):
        raise ValueError("Criterios originales H1/H2/H4 no reproducidos.")
    output=pd.DataFrame({
        "integration":joined.integration_previous,
        "phi0":joined.phi0_previous,
        "weight_id":joined.weight_id_previous,
        **{f"lambda{k}":joined[f"lambda{k}_previous"] for k in range(1,6)},
        "H1_criterio_tres_contrastes":joined.h1_supported,
        "H2_criterio_cuatro_contrastes":joined.h2_four_reductions_holm,
        "H3_rho_C_kappa_descriptivo":joined.h3_spearman_C_kmean,
        "H3_rho_C_L_descriptivo":joined.h3_spearman_C_L,
        "H3_ambas_direcciones_positivas_NO_confirmacion":joined.h3_both_rho_positive,
        "H4_cuatro_contrastes":joined.H4_supported,
        "H4_C_central_mayor_baja":joined.H4_C_low,
        "H4_C_central_mayor_alta":joined.H4_C_high,
        "H5_orden_grupal_Holm_NO_orden_individual":joined.h5_supported,
        "H5_primera_poda_C":joined.h5_first_C,
        "H5_primera_poda_exactitud":joined.h5_first_accuracy
    })
    supported_cols=["H1_criterio_tres_contrastes","H2_criterio_cuatro_contrastes",
                    "H4_cuatro_contrastes","H5_orden_grupal_Holm_NO_orden_individual"]
    output["H1_H2_H4_H5_simultaneos_EXPLORATORIO"]=output[supported_cols].all(axis=1)
    summary=output.groupby(["integration","phi0"],dropna=False).agg(
        configuraciones=("weight_id","size"),
        H1=("H1_criterio_tres_contrastes","sum"),
        H2=("H2_criterio_cuatro_contrastes","sum"),
        H3_ambas_rho_positivas_SOLO_descriptivo=(
            "H3_ambas_direcciones_positivas_NO_confirmacion","sum"),
        H4=("H4_cuatro_contrastes","sum"),
        H5_orden_grupal=("H5_orden_grupal_Holm_NO_orden_individual","sum"),
        H1_H2_H4_H5_simultaneos=("H1_H2_H4_H5_simultaneos_EXPLORATORIO","sum")
    ).reset_index()
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError("La carpeta de salida no debe tener archivos.")
    a.out.mkdir(parents=True,exist_ok=True)
    output.to_csv(a.out/"H7_H1_H5_matriz_consolidada.csv",index=False)
    summary.to_csv(a.out/"H7_H1_H5_resumen_por_variante.csv",index=False)
    report={
        "status":"CONSOLIDACION_EXPLORATORIA_NO_DICTAMEN_H7",
        "source_sha256":{k:hashfile(v[0]) for k,v in sources.items()},
        "H4_source_sha256":hashfile(a.h4),
        "H4_sensitivity_sha256":hashfile(a.h4_detail),
        "prior_zip_sha256":hashfile(a.prior_zip),
        "sample_sizes":{"H1":40,"H2":60,"H3":580,"H3_distinct_conditions":28,
                        "H4":160,"H5":140},
        "matched_configs":len(output),
        "baseline":{"H3_rho_kappa":float(b.h3_spearman_C_kmean),
                    "H3_rho_L":float(b.h3_spearman_C_L),
                    "H5_first_C":float(b.h5_first_C),
                    "H5_first_accuracy":float(b.h5_first_accuracy),
                    "H4_four_contrasts":bool(b.H4_supported)},
        "counts":{k:int(output[k].sum()) for k in supported_cols+
                  ["H3_ambas_direcciones_positivas_NO_confirmacion",
                   "H1_H2_H4_H5_simultaneos_EXPLORATORIO"]},
        "limitations":[
            "H3: correlaciones descriptivas; no se repitieron 10000 permutaciones, Holm y bootstrap para 3507 variantes.",
            "H5: orden de primera significación grupal; no reproduce el análisis de precedencia individual, que no apoyó H5 de forma uniforme.",
            "Variante ratio requiere validación adicional frente a ecuación 14 en fuentes originales.",
            "Falta variante causal de integración (ecuación 15), que necesita estados temporales.",
            "Faltan agregaciones alternativas (ecuaciones 18-20).",
            "Los 3507 puntos de la malla no son réplicas independientes ni una probabilidad de robustez.",
            "No se hizo validación inferencial independiente en RStudio.",
            "No se cambia ninguna conclusión ni dato de H1-H6."
        ]
    }
    (a.out/"H7_auditoria_consolidacion.json").write_text(
        json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report["counts"],indent=2))
    print(summary.to_string(index=False))

if __name__=="__main__":
    main()
