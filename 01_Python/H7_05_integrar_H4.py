#!/usr/bin/env python3
"""H7: sensibilidad H4, sin alterar fuentes. Python >=3.10; numpy, pandas, scipy."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PHI_GRID = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
REGIONS = {"low": (0.5, 0.75), "central": (1.0, 1.25, 1.5),
           "high": (3.0, 3.5, 4.0)}
COLS = ("c1", "c2", "c3", "c4", "c5")
EXPECTED_GAINS = sorted(x for v in REGIONS.values() for x in v)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.maximum.accumulate(
        np.minimum(1.0, p[order] * (len(p) - np.arange(len(p))))
    )
    return adjusted

def verify(df, metadata):
    needed = {"seed", "condition", "g_e", "phi", "C", "accuracy",
              "c1_ratio", *COLS}
    if needed - set(df.columns):
        raise ValueError(f"Columnas ausentes: {sorted(needed-set(df.columns))}")
    if len(df) != 160 or df.duplicated(["seed", "g_e"]).any():
        raise ValueError("Se esperan 160 pares semilla–ganancia únicos.")
    seeds = sorted(df.seed.unique().tolist())
    if seeds != list(range(200, 220)):
        raise ValueError(f"Semillas inesperadas: {seeds}")
    gains = sorted(df.g_e.unique().tolist())
    if not np.allclose(gains, EXPECTED_GAINS, atol=1e-12):
        raise ValueError(f"Ganancias inesperadas: {gains}")
    if (df.groupby("seed").size() != 8).any():
        raise ValueError("Cada semilla debe contener ocho ganancias.")
    if not np.all(np.isfinite(df[list(needed - {"condition"})].to_numpy(float))):
        raise ValueError("Faltantes o no finitos en las variables requeridas.")
    if not np.allclose(df.c1, -np.expm1(-df.phi / 0.35), atol=1e-10):
        raise ValueError("c1 no reproduce la ecuación (9) con φ0=0,35.")
    if not np.allclose(df.C, df[list(COLS)].mean(axis=1), atol=1e-10):
        raise ValueError("C no reproduce la ecuación (17) con pesos iguales.")
    if not df.accuracy.between(0, 1).all():
        raise ValueError("Exactitud fuera de [0,1].")
    if not df.c1_ratio.between(0, 1).all():
        raise ValueError("c1_ratio fuera de [0,1].")
    if not np.allclose(df.condition.str.replace("ge_", "", regex=False).astype(float),
                       df.g_e, atol=1e-12):
        raise ValueError("condition y g_e no coinciden.")
    if metadata.get("seeds") != seeds:
        raise ValueError("Semillas incompatibles con metadatos.")
    if not np.allclose(metadata["gains"], gains):
        raise ValueError("Ganancias incompatibles con metadatos.")
    for region, gains_expected in REGIONS.items():
        if not np.allclose(metadata["regions"][region], gains_expected):
            raise ValueError(f"Región {region} incompatible con metadatos.")
    if abs(float(metadata["config"]["phi_0"]) - .35) > 1e-12:
        raise ValueError("Escala original distinta de 0,35.")

def contrasts(df, Cvar):
    work = df[["seed", "g_e", "accuracy"]].copy()
    work["Cvar"] = Cvar
    group_means = {}
    for region, gains in REGIONS.items():
        group_means[region] = (
            work[work.g_e.isin(gains)]
            .groupby("seed")[["Cvar", "accuracy"]].mean().sort_index()
        )
    results = []
    # Orden de cuatro contrastes del protocolo de H4.
    for metric in ("Cvar", "accuracy"):
        for flank in ("low", "high"):
            delta = (group_means["central"][metric] -
                     group_means[flank][metric]).to_numpy(float)
            if np.allclose(delta, 0, atol=1e-14):
                p = 1.0
            else:
                # Contraste pareado exacto (n=20), reproduciendo el
                # procedimiento registrado en la auditoría original.
                # scipy exact ignora el efecto de empates de |delta|;
                # documentamos la convención para mantener continuidad.
                has_zero = np.any(np.abs(delta) <= 1e-14)
                p = float(wilcoxon(delta, alternative="greater",
                                   zero_method="wilcox",
                                   method="exact" if not has_zero else "auto").pvalue)
            results.append({"metric":metric, "flank":flank,
                            "mean_difference":float(delta.mean()),
                            "p_raw":p,
                            "positive_pairs":int((delta>0).sum()),
                            "negative_pairs":int((delta<0).sum())})
    adjusted = holm([x["p_raw"] for x in results])
    for r, adj in zip(results, adjusted):
        r["p_holm"] = float(adj)
        r["supported"] = bool(r["mean_difference"]>0 and adj<0.05)
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv",required=True,type=Path)
    parser.add_argument("--metadata",required=True,type=Path)
    parser.add_argument("--audit",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--n-weights",type=int,default=500)
    parser.add_argument("--weight-seed",type=int,default=20261208)
    a=parser.parse_args()
    if a.n_weights < 1:
        raise ValueError("n-weights debe ser positivo.")
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError("Salida no vacía: "+str(a.out))
    df=pd.read_csv(a.csv)
    metadata=json.loads(a.metadata.read_text(encoding="utf-8"))
    audit=json.loads(a.audit.read_text(encoding="utf-8"))
    verify(df, metadata)
    if audit.get("n_principales") != 160:
        raise ValueError("La auditoría de H4 no declara 160 registros.")
    baseline=contrasts(df, df.C.to_numpy(float))
    # Reproducir los cuatro p originales antes de variar el índice.
    for calc, original in zip(baseline, audit["cuatro_contrastes"]):
        if abs(calc["mean_difference"]-original["diferencia_media"])>1e-10:
            raise ValueError("Diferencia original no reproducida: "+str(calc))
        if abs(calc["p_holm"]-original["p_holm"])>1e-8:
            raise ValueError("p Holm original no reproducido: "+str(calc))
    weights=[("equal", np.ones(5)/5)]
    rng=np.random.default_rng(a.weight_seed)
    weights += [(f"dirichlet_{i+1:03d}",w)
                for i,w in enumerate(rng.dirichlet(np.ones(5),size=a.n_weights))]
    rows=[]
    for integ, scale in [("normalized",x) for x in PHI_GRID]+[("ratio",None)]:
        c1=(-np.expm1(-df.phi.to_numpy(float)/scale)
            if integ=="normalized" else df.c1_ratio.to_numpy(float))
        components=np.column_stack([c1,df[["c2","c3","c4","c5"]].to_numpy(float)])
        for weight_id,w in weights:
            four=contrasts(df,components@w)
            rows.append({
                "integration":integ,"phi0":scale,"weight_id":weight_id,
                **{f"lambda{i+1}":float(v) for i,v in enumerate(w)},
                "H4_C_low":four[0]["supported"],
                "H4_C_high":four[1]["supported"],
                "H4_accuracy_low":four[2]["supported"],
                "H4_accuracy_high":four[3]["supported"],
                "H4_supported":all(x["supported"] for x in four),
                **{f"diff_{x['metric']}_{x['flank']}":x["mean_difference"] for x in four},
                **{f"p_holm_{x['metric']}_{x['flank']}":x["p_holm"] for x in four},
            })
    a.out.mkdir(parents=True,exist_ok=True)
    detail=pd.DataFrame(rows)
    detail.to_csv(a.out/"H7_H4_detalle.csv",index=False)
    summary=(detail.groupby(["integration","phi0"],dropna=False)
             .agg(configuraciones=("H4_supported","size"),
                  proporcion_H4=("H4_supported","mean"),
                  proporcion_C_baja=("H4_C_low","mean"),
                  proporcion_C_alta=("H4_C_high","mean"))
             .reset_index())
    summary.to_csv(a.out/"H7_H4_resumen.csv",index=False)
    report={
        "status":"exploratorio_no_confirmatorio",
        "source_hashes":{str(x.name):sha256(x) for x in (a.csv,a.metadata,a.audit)},
        "n_configurations":len(detail),
        "n_random_weights":a.n_weights,
        "weight_seed":a.weight_seed,
        "weight_distribution":"Dirichlet(1,1,1,1,1)",
        "phi0_values":PHI_GRID,
        "integration_variants":["normalized","ratio"],
        "aggregation":"arithmetic_weighted",
        "original_four_contrasts_reproduced":True,
        "baseline":baseline,
        "limitations":[
            "No incluye integración causal temporal (ecuación 15).",
            "No incluye agregaciones geométrica, potencial ni jerárquica.",
            "La malla de sensibilidad es exploratoria y no equivale a una prueba global de H7.",
            "El resultado de H4 se limita a cuatro contrastes regionales; no demuestra una parábola.",
            "No se alteran las fuentes ni se sustituyen las inferencias de H1-H6."
        ]
    }
    (a.out/"H7_H4_auditoria.json").write_text(
        json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Configuraciones:",len(detail))
    print("H4 apoyada:",int(detail.H4_supported.sum()),"/",len(detail))
    print("Basal:",detail.query("integration=='normalized' and phi0==0.35 and weight_id=='equal'").H4_supported.tolist())
    print(summary.to_string(index=False))

if __name__=="__main__":
    main()
