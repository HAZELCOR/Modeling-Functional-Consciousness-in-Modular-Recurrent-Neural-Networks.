#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_10B: auditoría NUMÉRICA de c1 en phi0=0.35; NO reevalúa H7.
Colocar en Proyecto_IEEE/01_Python.
Lee H1-H5 originales y H7_C14; escribe SOLO nuevas salidas H7_10B.
No altera fuentes, no genera figuras.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PHI0 = 0.35
ORIGINALS = {
    "H1_resultados(1).csv": ("H1", "ff4f0227006f6929d7270ccc0d4f94e7e6848cad31dcb442d7b2fc86625d5bf5"),
    "H2_original.csv": ("H2", "0425506dcbace9f0be6aec427bf3f7bc614f2772af2bcdc9f8fd8b1e86c66f96"),
    "H3_original.csv": ("H3", "f365532b24165e676fa61b21f9faff77d9ddcfa00ededb3fc9428e68bfec2a84"),
    "H4_original.csv": ("H4", "3c3e1ca18561687937e3245d83d093717655a0b8065008c9f4f6f82a3e84c502"),
    "H5_original.csv": ("H5", "f549c7d07eb4eebdae44676e517aff0823212a54a994e8be9a4dbbda9bbba04e"),
}
DETAIL_SHA = "c7f7b37edcc8689bd015d203c158f89c8c9f84a2b289f8f13610cf4476293283"
METHODS = ("geometric", "hierarchical")
THRESHOLD = 1e-12

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError("AUDITORÍA DETENIDA: " + msg)

def aggregate(x: np.ndarray, method: str) -> np.ndarray:
    """Reproduce exactamente las definiciones de H7_10, sin cambiar umbrales."""
    x = np.asarray(x, dtype=np.float64)
    check(x.ndim == 2 and x.shape[1] == 5, "forma de componentes")
    check(np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all(), "componentes fuera de [0,1]")
    if method == "geometric":
        y = np.zeros(len(x), dtype=np.float64)
        good = np.all(x > 0, axis=1)
        y[good] = np.exp(np.mean(np.log(x[good]), axis=1))
    elif method == "hierarchical":
        y = np.sqrt(np.sqrt(x[:, 0] * x[:, 1]) * np.mean(x[:, 2:], axis=1))
    else:
        raise ValueError(method)
    return y

def float_stats(a: np.ndarray) -> dict:
    return {
        "max_abs": float(np.max(np.abs(a))),
        "mean_abs": float(np.mean(np.abs(a))),
        "n_abs_gt_1e_12": int(np.sum(np.abs(a) > THRESHOLD)),
        "n_abs_gt_1e_15": int(np.sum(np.abs(a) > 1e-15)),
        "n_exact_nonzero": int(np.count_nonzero(a)),
    }

def main() -> None:
    script = Path(__file__).resolve()
    check(script.parent.name == "01_Python", "coloque el .py en Proyecto_IEEE/01_Python")
    base = script.parent.parent / "02_Data" / "H7"
    src = base / "datos_originales"
    results = base / "Resultados_Python"
    check(src.is_dir() and results.is_dir(), "faltan carpetas del proyecto")
    source_detail = results / "H7_C14_agregaciones_matematicas_48020.csv"
    check(source_detail.is_file(), "falta H7_C14 en Resultados_Python")
    check(sha256(source_detail) == DETAIL_SHA, "SHA256 de H7_C14 no coincide con archivo auditado")

    outputs = {
        "c1": results / "H7_C17_auditoria_c1_escala_basal_980.csv",
        "agregaciones": results / "H7_C18_impacto_geometrica_jerarquica_1960.csv",
        "resumen": results / "H7_C19_resumen_discrepancias_numericas.csv",
        "manifiesto": results / "H7_10B_auditoria_numerica.json",
    }
    check(not any(p.exists() for p in outputs.values()), "ya existe alguna salida H7_10B; no sobrescribir")
    frames = []
    sources = {}
    for name, (experiment, expected_sha) in ORIGINALS.items():
        path = src / name
        check(path.is_file(), f"falta fuente {name}")
        check(sha256(path) == expected_sha, f"fuente modificada {name}")
        df = pd.read_csv(path, float_precision="round_trip")
        need = {"seed", "condition", "phi", "c1", "c2", "c3", "c4", "c5"}
        check(need.issubset(df.columns), f"columnas faltantes {name}")
        check(not df[list(need)].isna().any().any(), f"nulos {name}")
        check(not df.duplicated(["seed", "condition"]).any(), f"claves duplicadas {name}")
        df = df[list(need)].copy()
        df.insert(0, "experimento", experiment)
        frames.append(df)
        sources[name] = {"sha256": expected_sha, "filas": len(df)}
    orig = pd.concat(frames, ignore_index=True)
    check(len(orig) == 980, "se esperaban 980 registros originales")
    phi = orig["phi"].to_numpy(np.float64)
    c1 = orig["c1"].to_numpy(np.float64)
    check(np.isfinite(phi).all() and (phi >= 0).all(), "phi inválida")
    x = -phi / PHI0
    c1_naive = 1.0 - np.exp(x)
    c1_stable = -np.expm1(x)
    check(np.isfinite(c1_naive).all() and np.isfinite(c1_stable).all(), "c1 no finita")
    c1out = orig[["experimento", "seed", "condition", "phi", "c1"]].rename(columns={"c1":"c1_original"}).copy()
    c1out["c1_1_menos_exp"] = c1_naive
    c1out["c1_menos_expm1"] = c1_stable
    c1out["delta_1_menos_exp_vs_original"] = c1_naive - c1
    c1out["delta_expm1_vs_original"] = c1_stable - c1
    c1out["delta_1_menos_exp_vs_expm1"] = c1_naive - c1_stable
    c1out["error_relativo_1_menos_exp_vs_original"] = np.where(c1 != 0, np.abs(c1_naive-c1)/np.maximum(np.abs(c1), np.finfo(float).tiny), np.nan)
    c1out["error_relativo_expm1_vs_original"] = np.where(c1 != 0, np.abs(c1_stable-c1)/np.maximum(np.abs(c1), np.finfo(float).tiny), np.nan)
    c1out["c1_original_muy_pequeno"] = c1 < 1e-10
    c1out["1_menos_exp_resulta_cero"] = c1_naive == 0
    c1out["expm1_resulta_cero"] = c1_stable == 0

    detail = pd.read_csv(source_detail, float_precision="round_trip")
    req = {"experimento", "seed", "condition", "integration", "phi0", "aggregation", "C_alternativo"}
    check(req.issubset(detail.columns), "columnas faltantes H7_C14")
    detail = detail.loc[
        (detail["integration"] == "normalized") &
        (np.isclose(detail["phi0"].to_numpy(float), PHI0, rtol=0, atol=1e-14)) &
        detail["aggregation"].isin(METHODS),
        ["experimento", "seed", "condition", "aggregation", "C_alternativo"]
    ].copy()
    check(len(detail) == 1960, f"se esperaban 1960 índices de referencia, hay {len(detail)}")
    check(not detail.duplicated(["experimento","seed","condition","aggregation"]).any(),
          "duplicados H7_C14 en escala basal")
    merged = detail.merge(orig, on=["experimento", "seed", "condition"],
                          how="left", validate="many_to_one", indicator=True)
    check((merged["_merge"] == "both").all(), "índices sin registro original")
    merged = merged.drop(columns="_merge")
    components = merged[["c1","c2","c3","c4","c5"]].to_numpy(float)
    phi2 = merged["phi"].to_numpy(float)
    candidate_c1 = {
        "original": components[:, 0].copy(),
        "1_menos_exp": 1 - np.exp(-phi2 / PHI0),
        "menos_expm1": -np.expm1(-phi2 / PHI0),
    }
    y = {}
    methods = merged["aggregation"].to_numpy()
    for name, new_c1 in candidate_c1.items():
        cc = components.copy()
        cc[:,0] = new_c1
        y[name] = np.empty(len(merged), dtype=float)
        for method in METHODS:
            idx = methods == method
            y[name][idx] = aggregate(cc[idx], method)

    impact = merged[["experimento","seed","condition","aggregation","phi","c1","C_alternativo"]].rename(
        columns={"c1":"c1_original","C_alternativo":"C_H7_C14"}
    ).copy()
    for name in candidate_c1:
        impact["C_" + name] = y[name]
        impact["delta_" + name + "_vs_H7_C14"] = y[name] - impact["C_H7_C14"].to_numpy(float)
        impact["error_relativo_" + name + "_vs_H7_C14"] = np.abs(y[name]-impact["C_H7_C14"].to_numpy(float)) / np.maximum(
            np.abs(impact["C_H7_C14"].to_numpy(float)), np.finfo(float).tiny)
        impact["diferencia_material_1e_12_" + name] = np.abs(y[name]-impact["C_H7_C14"].to_numpy(float)) > THRESHOLD
    impact["delta_expm1_vs_1_menos_exp"] = y["menos_expm1"] - y["1_menos_exp"]
    impact["delta_expm1_vs_original"] = y["menos_expm1"] - y["original"]

    summary = []
    for method in METHODS:
        for experiment in list(ORIGINALS.values()):
            label = experiment[0]
            sub = impact[(impact["aggregation"] == method) & (impact["experimento"] == label)]
            row = {"experimento":label,"aggregation":method,"n":len(sub)}
            for name in candidate_c1:
                v = sub["delta_"+name+"_vs_H7_C14"].to_numpy(float)
                row[f"max_abs_{name}"] = float(np.max(np.abs(v)))
                row[f"n_abs_gt_1e_12_{name}"] = int(np.sum(np.abs(v)>THRESHOLD))
                row[f"media_abs_{name}"] = float(np.mean(np.abs(v)))
            summary.append(row)
    summary = pd.DataFrame(summary)
    check(len(summary)==10 and len(impact)==1960 and len(c1out)==980,"recuento de salidas incorrecto")
    c1out.to_csv(outputs["c1"], index=False, float_format="%.17g")
    impact.to_csv(outputs["agregaciones"], index=False, float_format="%.17g")
    summary.to_csv(outputs["resumen"], index=False, float_format="%.17g")
    stats = {
        "c1_naive_vs_original":float_stats(c1_naive-c1),
        "c1_expm1_vs_original":float_stats(c1_stable-c1),
        "c1_naive_vs_expm1":float_stats(c1_naive-c1_stable),
        "agregacion_original_vs_H7_C14":float_stats(y["original"]-impact["C_H7_C14"].to_numpy(float)),
        "agregacion_naive_vs_H7_C14":float_stats(y["1_menos_exp"]-impact["C_H7_C14"].to_numpy(float)),
        "agregacion_expm1_vs_H7_C14":float_stats(y["menos_expm1"]-impact["C_H7_C14"].to_numpy(float)),
        "agregacion_expm1_vs_naive":float_stats(y["menos_expm1"]-y["1_menos_exp"]),
    }
    audit = {
        "estado":"H7_10B_AUDITORIA_NUMERICA_NO_INFERENCIAL",
        "phi0_basal":PHI0,
        "tolerancia_de_reporte_abs":THRESHOLD,
        "fuentes":sources,
        "H7_C14_sha256":DETAIL_SHA,
        "filas_c1":len(c1out),
        "filas_impacto":len(impact),
        "filas_resumen":len(summary),
        "estadisticas":stats,
        "advertencias":[
            "No se cambia H7_10, no se sobrescriben fuentes ni resultados previos.",
            "La discrepancia entre rutas numéricas no demuestra por sí sola qué versión del programa produjo H7_C14.",
            "1-exp presenta cancelación para phi muy pequeño; -expm1 reduce esa cancelación.",
            "Los c1 originales son referencias históricas, no verdad de precisión arbitraria.",
            "No se ejecutan pruebas de H1-H5 ni se concluye sobre H7.",
            "No se generan SVG ni imágenes."
        ],
        "salidas_sha256":{p.name:sha256(p) for key,p in outputs.items() if key!="manifiesto"},
    }
    outputs["manifiesto"].write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print("H7_10B COMPLETADO")
    print("c1:",len(c1out),"filas; agregaciones:",len(impact),"filas")
    for k,v in stats.items():
        print(k, "max_abs=",format(v["max_abs"],".9g"),"n>1e-12=",v["n_abs_gt_1e_12"])
    print("No se modificaron resultados anteriores; no se generaron imágenes.")
    for p in outputs.values():
        print("SALIDA:",p)

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print(f"H7_10B DETENIDO: {exc}",file=sys.stderr)
        sys.exit(1)
