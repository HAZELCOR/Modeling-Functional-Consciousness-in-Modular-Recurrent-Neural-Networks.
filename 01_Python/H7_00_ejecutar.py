#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7 — Punto de entrada reproducible"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

PYTHON_DIR = Path(__file__).resolve().parent
PROJECT = PYTHON_DIR.parent
if PYTHON_DIR.name != "01_Python" or not (PROJECT / "02_Data").is_dir():
    raise SystemExit(
        "ERROR: coloca H7_00_ejecutar.py en Proyecto_IEEE/01_Python/ "
        "y comprueba que existe Proyecto_IEEE/02_Data/"
    )
H7_DIR = PROJECT / "02_Data" / "H7"
ORIG = H7_DIR / "datos_originales"
CON = H7_DIR / "datos_consolidados"
OUT = H7_DIR / "Resultados_Python"
MAP = {
    "H1": ("H1_resultados(1).csv", 40),
    "H2": ("H2_original.csv", 60),
    "H3": ("H3_original.csv", 580),
    "H3_levels": ("H3_levels_original.csv", 580),
    "H4": ("H4_original.csv", 160),
    "H5": ("H5_original.csv", 140),
}
EXPECTED = {
    "H1": "ff4f0227006f6929d7270ccc0d4f94e7e6848cad31dcb442d7b2fc86625d5bf5",
    "H2": "0425506dcbace9f0be6aec427bf3f7bc614f2772af2bcdc9f8fd8b1e86c66f96",
    "H3": "f365532b24165e676fa61b21f9faff77d9ddcfa00ededb3fc9428e68bfec2a84",
    "H3_levels": "12f22898eb82ffa133dff67d13923b43f8ae066d0ff180103a69a2b0ed0d023c",
    "H5": "f549c7d07eb4eebdae44676e517aff0823212a54a994e8be9a4dbbda9bbba04e",
}
COLS = ["H1_criterio_tres_contrastes", "H2_criterio_cuatro_contrastes",
        "H4_cuatro_contrastes", "H5_orden_grupal_Holm_NO_orden_individual"]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_sources():
    audit = json.loads((CON / "H7_auditoria_consolidacion.json").read_text(encoding="utf-8"))
    if audit["matched_configs"] != 3507:
        raise ValueError("Auditoría consolidada no contiene 3507 configuraciones.")
    hashes = {}
    for key, (name, n) in MAP.items():
        f = ORIG / name
        actual = sha(f)
        if key in EXPECTED and actual != EXPECTED[key]:
            raise ValueError("Huella SHA-256 incompatible para " + key)
        if key in audit["source_sha256"] and actual != audit["source_sha256"][key]:
            raise ValueError("La fuente difiere de la auditoría consolidada: " + key)
        d = pd.read_csv(f)
        if len(d) != n:
            raise ValueError("Filas inesperadas para " + key)
        if key != "H3_levels":
            if not np.allclose(d["c1"], -np.expm1(-d["phi"] / .35), atol=1e-10):
                raise ValueError("c1 incompatible con ecuación (9): " + key)
            if not np.allclose(d["C"], d[["c1","c2","c3","c4","c5"]].mean(axis=1), atol=1e-10):
                raise ValueError("C incompatible con ecuación (17): " + key)
        hashes[key] = actual
    return audit, hashes

def main():
    audit, hashes = verify_sources()
    matpath = CON / "H7_H1_H5_matriz_consolidada.csv"
    mat = pd.read_csv(matpath)
    if len(mat) != 3507:
        raise ValueError("La matriz no contiene 3507 configuraciones.")
    key = ["integration", "phi0", "weight_id"]
    if mat[key].fillna("ratio").duplicated().any():
        raise ValueError("Configuraciones duplicadas.")
    for j in range(1, 6):
        if f"lambda{j}" not in mat:
            raise ValueError("Falta lambda" + str(j))
    if not np.allclose(mat[[f"lambda{j}" for j in range(1,6)]].sum(axis=1), 1, atol=1e-12):
        raise ValueError("Los pesos no suman uno.")
    b = mat[(mat.integration == "normalized") & (mat.phi0 == .35) &
            (mat.weight_id == "equal")]
    if len(b) != 1 or not bool(b.iloc[0][COLS].all()):
        raise ValueError("Configuración basal no coincide con la auditoría.")
    OUT.mkdir(parents=True, exist_ok=True)
    # Protección: no sobrescribir resultados existentes que difieran.
    for existing in [OUT / f"H7_C0{i}_{name}.csv" for i, name in [
        (1, "matriz_3507_configuraciones"),
        (2, "criterios_exploratorios"),
        (3, "por_variante_phi0"),
        (4, "pesos_iguales"),
    ]] + [OUT / "H7_manifiesto_integridad.json"]:
        if existing.exists():
            raise FileExistsError(
                "Ya existe una salida H7. Para preservar resultados previos, "
                "revísala y archívala antes de ejecutar de nuevo: " + str(existing)
            )
    # El script crea los archivos desde datos previamente auditados;
    # no rehace todavía pruebas de permutación ni simulaciones temporales.
    mat.to_csv(OUT / "H7_C01_matriz_3507_configuraciones.csv", index=False)
    overall = pd.DataFrame({
        "criterio": COLS + ["H3_ambas_direcciones_positivas_NO_confirmacion"],
        "n_configuraciones": len(mat),
        "n_conservan": [int(mat[c].sum()) for c in COLS +
                        ["H3_ambas_direcciones_positivas_NO_confirmacion"]],
    })
    overall["porcentaje_en_malla"] = 100 * overall.n_conservan / overall.n_configuraciones
    overall["alcance"] = [
        "contrastes exploratorios", "contrastes exploratorios",
        "contrastes exploratorios", "precedencia grupal exploratoria",
        "solo signo de correlaciones, no inferencia"
    ]
    overall.to_csv(OUT / "H7_C02_criterios_exploratorios.csv", index=False)
    by = mat.groupby(["integration", "phi0"], dropna=False).agg(
        n=("weight_id", "size"),
        H1=(COLS[0], "sum"),
        H2=(COLS[1], "sum"),
        H3_signo=("H3_ambas_direcciones_positivas_NO_confirmacion", "sum"),
        H4=(COLS[2], "sum"),
        H5_grupal=(COLS[3], "sum")
    ).reset_index()
    by.to_csv(OUT / "H7_C03_por_variante_phi0.csv", index=False)
    equal = mat[mat.weight_id == "equal"].copy()
    if len(equal) != 7:
        raise ValueError("Se esperan 7 configuraciones de pesos iguales.")
    equal.to_csv(OUT / "H7_C04_pesos_iguales.csv", index=False)
    report = {
        "estado": "COMPUTACIONAL_EXPLORATORIO_NO_CONFIRMATORIO",
        "hipotesis": "H7 robustez H1-H5",
        "configuraciones": 3507,
        "datos_originales_sha256": hashes,
        "matriz_sha256": sha(matpath),
        "resultados_csv_sha256": {f.name: sha(f) for f in sorted(OUT.glob("*.csv"))},
        "restricciones": [
            "No se crean SVG: las figuras las elegirá primero el investigador.",
            "No se ejecutan pruebas inferenciales nuevas.",
            "H3: signo descriptivo no equivale a significación.",
            "H5: precedencia grupal no equivale a precedencia individual.",
            "Faltan integración causal temporal y agregaciones alternativas.",
            "Los datos originales no se modifican.",
            "No se modifican los resultados del artículo H1-H6."
        ]
    }
    (OUT / "H7_manifiesto_integridad.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nH7: comprobación correcta. 3507 configuraciones.")
    print(overall.to_string(index=False))
    print("\nCSV en:", OUT)
    print("NO se han generado imágenes SVG (pendiente de su selección).")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("ERROR DE AUDITORÍA:", exc, file=sys.stderr)
        sys.exit(1)
