"""H6: experimento confirmatorio independiente.

No modifica H1-H5, las ecuaciones originales ni sus resultados.
Ejecutar primero con --verificar.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
import scipy
import sklearn
from contextlib import contextmanager
from itertools import combinations
from datetime import datetime, timezone
import copy
import csv
import hashlib
import json
import platform
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import h6_diagnostico_multi_inicio as base
from cmodel import prune_weights
from h6_arquitecturas import construir
from h6_metricas import evaluar_c
from h6_experimento import (
    fijar_semilla,
    preparar_patrones,
    conjunto_evaluacion,
    DATA_AMPLITUDES,
    auditar_patrones,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

PRIOR = (
    ROOT / "02_Data" / "H6"
    / "Validacion_Multi_Inicio_Independiente"
)

OUT = ROOT / "02_Data" / "H6" / "Confirmatorio"

PREFIX = "H6_confirmatorio_"

H6_REFUERZO_V2 = True

CONTROL = ROOT / "02_Data" / "H6" / "Control_Confirmatorio"
RECEIPT = CONTROL / "H6_verificacion_previa.json"
OLD_PREFIX = "H6_validacion_multi_inicio_"

ARCHS = ("rnn", "rnn_refinada")
SEEDS = tuple(range(700, 720))
OFFSETS = (10000, 20000, 30000)

STEPS = 3000
CHECKPOINTS = (1000, 1500, 2000, 3000)
LEVELS = (0., .30, .50, .70, .80, .90, .95)
THRESHOLDS = (.90, .95)

NAMP = 60
NSTEPS = 70
TEST_OFFSET = 2900000

CRITERIA = {
    "accuracy_global": .8,
    "balanced_accuracy_sup": .9,
    "recall_min_sup": .8,
}

SOURCES = (
    "cmodel.py",
    "deeprnn.py",
    "h6_arquitecturas.py",
    "h6_metricas.py",
    "h6_experimento.py",
    "h6_diagnostico_multi_inicio.py",
    "h6_validacion_multi_inicio_independiente.py",
)

METRICS = ("phi", "c1", "c2", "c3", "c4", "c5", "C", "Cg")

CONDITIONS = (
    [("baseline", 0., False), ("ablate_3", 0., True)]
    + [(f"prune_{f}", f, False) for f in LEVELS[1:]]
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(
            data, f, indent=2,
            ensure_ascii=False, allow_nan=False
        )


def write_csv(path, rows):
    require(bool(rows), f"Tabla vacía: {path}")
    fields = list(rows[0])

    with Path(path).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def close(a, b, tolerance=1e-7):
    if a is None:
        return b in ("", None)

    if b in ("", None):
        return False

    return bool(np.isclose(
        float(a), float(b),
        atol=tolerance, rtol=0.
    ))


def numeric_row(row):
    result = dict(row)

    for key in (
        "seed", "init_seed", "step", "cumple",
        "accuracy_global", "balanced_accuracy_global",
        "nll_global", "accuracy_supraliminal",
        "balanced_accuracy_supraliminal",
        "recall_min_supraliminal",
    ):
        if key in result:
            result[key] = (
                float(result[key])
                if result[key] != "" else None
            )

    for key in ("seed", "init_seed", "step", "cumple"):
        if key in result:
            result[key] = int(result[key])

    return result


def prior_key(row):
    return (
        row["arquitectura"],
        int(row["seed"]),
        int(row["init_seed"]),
        int(row["step"]),
        row["conjunto"],
    )


def unique_index(rows, key_function):
    index = {}

    for row in rows:
        key = key_function(row)
        require(key not in index, f"Registro duplicado: {key}")
        index[key] = row

    return index


def audit_prior():
    """Audita la validación independiente sin modificarla."""

    print("AUDITORÍA DE LA VALIDACIÓN PREVIA", flush=True)

    protocol_path = PRIOR / (OLD_PREFIX + "protocolo.json")
    metadata_path = PRIOR / (OLD_PREFIX + "metadata.json")

    protocol = read_json(protocol_path)
    metadata = read_json(metadata_path)

    require(metadata["completed"], "Validación incompleta")
    require(metadata["gate_pass"], "Criterio previo no superado")
    require(metadata["n_runs"] == 30, "Número previo incorrecto")
    require(metadata["n_cases"] == 10, "Casos previos incorrectos")
    require(metadata["development_pass"] == 10, "Desarrollo previo")
    require(metadata["holdout_pass"] == 10, "Holdout previo")
    require(metadata["source_hashes_unchanged"], "Fuentes alteradas")
    require(
        metadata["both_pass_by_arch"] ==
        {"rnn": 5, "rnn_refinada": 5},
        "Criterios por arquitectura incompatibles"
    )

    require(
        sha(protocol_path) == metadata["protocol_sha256"],
        "Protocolo anterior alterado"
    )

    hashes = {name: sha(HERE / name) for name in SOURCES}

    for name, digest in protocol["sha256"].items():
        require(hashes[name] == digest, f"Fuente alterada: {name}")

    require(
        hashes["h6_diagnostico_multi_inicio.py"]
        == protocol["base_script_sha256"],
        "Código de entrenamiento diferente"
    )

    require(
        hashes["h6_validacion_multi_inicio_independiente.py"]
        == protocol["script_sha256"],
        "Código de validación diferente"
    )

    expected_protocol = {
        "init_offsets": list(OFFSETS),
        "checkpoints": list(CHECKPOINTS),
        "steps": STEPS,
        "reader": "final",
        "balanced": True,
        "batch": 32,
        "ntrain": 300,
        "n_steps": NSTEPS,
        "n_per_amplitude": NAMP,
        "lr_initial": .003,
        "lr_min": .0003,
        "loss_weights": {
            "class_": 1.,
            "value": .5,
            "self_": 1.,
        },
        "development_offset": 900000,
        "holdout_offset": 1900000,
        "criteria": CRITERIA,
    }

    for key, value in expected_protocol.items():
        require(
            protocol.get(key) == value,
            f"Protocolo previo incompatible: {key}"
        )

    tables = {}

    for name in (
        "resultados", "amplitud", "predicciones",
        "curvas", "seleccion"
    ):
        tables[name] = read_csv(
            PRIOR / (OLD_PREFIX + name + ".csv")
        )

    expected_sizes = {
        "resultados": 130,
        "amplitud": 1300,
        "predicciones": 78000,
        "curvas": 3630,
        "seleccion": 10,
    }

    for name, count in expected_sizes.items():
        require(
            len(tables[name]) == count,
            f"Número de registros incorrecto: {name}"
        )

    results = unique_index(tables["resultados"], prior_key)

    amplitudes = unique_index(
        tables["amplitud"],
        lambda r: (prior_key(r), float(r["amplitude"]))
    )

    groups = defaultdict(list)

    for row in tables["predicciones"]:
        groups[prior_key(row)].append(row)

    require(set(groups) == set(results), "Grupos de predicción")

    expected_amplitudes = np.repeat(DATA_AMPLITUDES, NAMP)

    previous_labels = {}

    for key, rows in groups.items():
        rows.sort(key=lambda r: int(r["sample"]))

        require(len(rows) == 600, f"Predicciones incompletas: {key}")
        require(
            [int(r["sample"]) for r in rows] == list(range(600)),
            f"Muestras duplicadas: {key}"
        )

        y = np.array([int(r["y_true"]) for r in rows])
        p = np.array([
            [float(r[f"p{k}"]) for k in range(4)]
            for r in rows
        ], dtype=np.float32)

        pred = np.array([int(r["y_pred"]) for r in rows])

        require(np.isfinite(p).all(), f"Probabilidad inválida: {key}")
        require(np.all((p >= 0) & (p <= 1)), "Probabilidades fuera de rango")
        require(
            np.allclose(p.sum(axis=1), 1., atol=1e-6, rtol=0),
            "Probabilidades no normalizadas"
        )
        require(np.array_equal(pred, p.argmax(axis=1)), "Predicciones distintas")
        require(
            np.allclose(
                [float(r["amplitude"]) for r in rows],
                expected_amplitudes,
                atol=1e-12, rtol=0
            ),
            "Orden de amplitudes incompatible"
        )

        _, seed, _, _, split = key
        label_key = (seed, split)

        if label_key not in previous_labels:
            offset = 900000 if split == "desarrollo" else 1900000
            require(
                split in ("desarrollo", "holdout_desarrollo"),
                "Conjunto previo desconocido"
            )
            _, original_y = conjunto_evaluacion(
                preparar_patrones(8, seed),
                seed + offset,
                NAMP, NSTEPS
            )
            previous_labels[label_key] = original_y

        require(
            np.array_equal(y, previous_labels[label_key]),
            f"Etiquetas previas no reproducidas: {key}"
        )

        reconstructed = base.summary(y, p)

        for metric, value in reconstructed.items():
            require(
                close(value, results[key][metric], 2e-6),
                f"Métrica previa incompatible: {key}, {metric}"
            )

        for i, amp in enumerate(DATA_AMPLITUDES):
            sl = slice(i * NAMP, (i + 1) * NAMP)
            measured = base.metrics(y[sl], p[sl])
            stored = amplitudes[(key, amp)]

            for metric, value in measured.items():
                require(
                    close(value, stored[metric], 2e-6),
                    f"Métrica por amplitud incompatible: {key}"
                )

    curves = defaultdict(list)

    for row in tables["curvas"]:
        key = (
            row["arquitectura"],
            int(row["seed"]),
            int(row["init_seed"]),
        )
        curves[key].append(row)

    require(len(curves) == 30, "Grupos de curvas incorrectos")

    expected_steps = [1] + list(range(25, 3001, 25))

    for key, rows in curves.items():
        require(
            sorted(int(r["step"]) for r in rows) == expected_steps,
            f"Curva incompleta: {key}"
        )

        for row in rows:
            require(
                close(base.lr_at(int(row["step"])), row["lr"]),
                "Tasa de aprendizaje incompatible"
            )

            loss = (
                float(row["loss_class"])
                + .5 * float(row["loss_value"])
                + float(row["loss_self"])
            )

            require(
                np.isfinite(loss)
                and close(loss, row["loss_total"], 2e-6),
                f"Función de pérdida incompatible: {key}"
            )

            require(
                np.isfinite(float(row["grad_norm_before_clip"])),
                "Gradiente previo no finito"
            )

    selections = unique_index(
        tables["seleccion"],
        lambda r: (r["arquitectura"], int(r["seed"]))
    )

    for arch in ARCHS:
        for seed in range(620, 625):
            candidates = [
                numeric_row(results[
                    (arch, seed, seed + offset, 3000, "desarrollo")
                ])
                for offset in OFFSETS
            ]

            selected = max(candidates, key=base.rank)
            stored = selections[(arch, seed)]

            require(
                selected["init_seed"] == int(stored["init_seed"]),
                "Selección histórica no reproducida"
            )

            require(
                sum(r["cumple"] for r in candidates)
                == int(stored["n_inicios_cumplen"]),
                "Número de inicios satisfactorios incorrecto"
            )

            holdout = results[
                (
                    arch, seed, selected["init_seed"],
                    3000, "holdout_desarrollo"
                )
            ]

            for prefix, row in (
                ("desarrollo", selected),
                ("holdout", holdout),
            ):
                for stored_name, original_name in (
                    ("accuracy", "accuracy_global"),
                    ("balanced_sup", "balanced_accuracy_supraliminal"),
                    ("recall_min", "recall_min_supraliminal"),
                    ("cumple", "cumple"),
                ):
                    require(
                        close(
                            row[original_name],
                            stored[f"{prefix}_{stored_name}"]
                        ),
                        "Selección previa inconsistente"
                    )

            require(
                int(selected["cumple"]) == 1
                and int(holdout["cumple"]) == 1
                and int(stored["cumple_ambos"]) == 1,
                "Validación histórica incompatible"
            )

    print("Auditoría previa satisfactoria.", flush=True)

    prior_hashes = {
        path.name: sha(path)
        for path in [
            protocol_path,
            metadata_path,
            *[
                PRIOR / (OLD_PREFIX + name + ".csv")
                for name in tables
            ],
        ]
    }

    return {
        "source_hashes": hashes,
        "prior_hashes": prior_hashes,
        "prior_counts": expected_sizes,
        "prior_audit_pass": True,
    }


def protocol_for(audit):
    return {
        "hypothesis": "H6",
        "hypothesis_text": (
            "Las conclusiones de H1 y H5 se replican "
            "en arquitecturas de aprendizaje profundo "
            "entrenadas por gradiente."
        ),
        "stage": "confirmatory",
        "architectures": list(ARCHS),
        "seeds": list(SEEDS),
        "initialization_offsets": list(OFFSETS),
        "training_steps": STEPS,
        "checkpoints": list(CHECKPOINTS),
        "development_offset": 900000,
        "test_offset": TEST_OFFSET,
        "ntrain": 300,
        "n_per_amplitude": NAMP,
        "n_steps": NSTEPS,
        "d": 8,
        "batch": 32,
        "reader": "final",
        "balanced_batches": True,
        "optimizer": "Adam",
        "lr_initial": .003,
        "lr_min": .0003,
        "loss_weights": {
            "class": 1.,
            "value": .5,
            "self": 1.,
        },
        "criteria": CRITERIA,
        "selection": "base.rank at step 3000, development only",
        "pruning_levels": list(LEVELS),
        "pruning_operator": "cmodel.prune_weights on masked W",
        "fine_tuning_after_intervention": False,
        "retention_thresholds": list(THRESHOLDS),
        "primary_accuracy": "last 3 amplitude bins",
        "secondary_accuracy": "all 10 amplitude bins",
        "ablation": "zero M3 incoming/outgoing W and clamp state",
        "c4_limitation": (
            "Refined local layers are excluded from c4. "
            "The original formula is preserved."
        ),
        "inference_unit": "seed",
        "H1_test": "paired two-sided Wilcoxon",
        "H5_test": "paired one-sided Wilcoxon, baseline > pruning",
        "multiplicity": (
            "Holm jointly across architectures within each family: "
            "6 ablation contrasts and 24 pruning contrasts"
        ),
        "bootstrap_replicates": 10000,
        "statistical_decision": statistical_rules(),
        "environment": environment_info(),
        "precedence": (
            "first observed crossing at or below .90 and .95; "
            "binomial comparison exploratory"
        ),
        "exclude_failed_learning": False,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
        "script_sha256": sha(Path(__file__)),
        **audit,
    }


def new_stage(parent, label):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(
        prefix=f".incomplete_{label}_",
        dir=parent
    ))


def commit(stage, destination):
    manifest = {
        path.name: sha(path)
        for path in stage.iterdir()
        if path.is_file()
    }

    write_json(stage / "manifest.json", manifest)

    require(not destination.exists(), f"Ya existe: {destination}")
    stage.rename(destination)


def verify_commit(directory):
    manifest = read_json(directory / "manifest.json")

    actual = {
        p.name for p in directory.iterdir()
        if p.is_file() and p.name != "manifest.json"
    }

    require(actual == set(manifest), f"Archivos inesperados: {directory}")

    for name, digest in manifest.items():
        require(
            sha(directory / name) == digest,
            f"Archivo alterado: {directory / name}"
        )


def save_training(directory, arch, seed, init):
    if directory.exists():
        verify_commit(directory)
        print("Entrenamiento recuperado:", directory.name, flush=True)
        return

    model, results, amps, preds, curves = base.train(
        arch, seed, init, STEPS, CHECKPOINTS
    )

    require(
        [len(v) for v in (results, amps, preds, curves)]
        == [
            len(CHECKPOINTS),
            len(CHECKPOINTS) * len(DATA_AMPLITUDES),
            len(CHECKPOINTS) * len(DATA_AMPLITUDES) * NAMP,
            len({1, STEPS, *range(25, STEPS + 1, 25)}),
        ],
        "Entrenamiento incompleto"
    )

    stage = new_stage(directory.parent, directory.name)

    for name, rows in (
        ("resultados", results),
        ("amplitud", amps),
        ("predicciones", preds),
        ("curvas", curves),
    ):
        write_csv(stage / (name + ".csv"), rows)

    torch.save(model.state_dict(), stage / "pesos.pt")

    commit(stage, directory)


def load_model(directory, arch, init):
    verify_commit(directory)
    fijar_semilla(init)

    model = construir(arch, d=8, lectura="final")

    weights = torch.load(
        directory / "pesos.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def intervene(model, fraction, ablate):
    candidate = copy.deepcopy(model)

    with torch.no_grad():
        allowed = candidate.mask.bool()
        effective = (
            candidate.W * candidate.mask
        ).detach().cpu().numpy().copy()

        baseline_nonzero = int(np.count_nonzero(effective))

        require(baseline_nonzero > 0, "W recurrente vacía")

        if fraction:
            changed = prune_weights(effective, fraction)
        else:
            changed = effective.copy()

        if ablate:
            d = candidate.d
            changed[2*d:3*d, :] = 0.
            changed[:, 2*d:3*d] = 0.

        candidate.W.copy_(torch.as_tensor(
            changed,
            dtype=candidate.W.dtype
        ))

        require(
            torch.count_nonzero(candidate.W[~allowed]).item() == 0,
            "Conexiones fuera de la máscara"
        )

        if ablate:
            require(
                np.count_nonzero(changed[2*d:3*d, :]) == 0
                and np.count_nonzero(changed[:, 2*d:3*d]) == 0,
                "Desconexión incompleta de M3"
            )

        remaining = int(np.count_nonzero(changed))
        removed = baseline_nonzero - remaining

    return candidate, {
        "n_weights_allowed": int(allowed.sum()),
        "n_weights_baseline_active": baseline_nonzero,
        "n_weights_remaining": remaining,
        "n_weights_removed": removed,
        "fraction_realized": removed / baseline_nonzero,
    }


def measure(model, x, y, seed, ablate):
    states, probabilities = [], []

    model.eval()

    with torch.no_grad():
        for start in range(0, len(y), 120):
            batch = torch.from_numpy(x[start:start + 120])
            output = model(batch, ablate_gw=ablate)

            states.append(output["states"].cpu().numpy())
            probabilities.append(
                torch.softmax(output["logits"], dim=-1)
                .cpu().numpy()
            )

    z = np.concatenate(states, axis=0)
    p = np.concatenate(probabilities, axis=0)

    require(
        z.shape == (len(y), NSTEPS, 6, 8),
        "Dimensiones temporales incorrectas"
    )
    require(np.isfinite(z).all(), "Estados no finitos")
    require(np.isfinite(p).all(), "Probabilidades no finitas")
    require(
        np.allclose(p.sum(axis=1), 1., atol=1e-6, rtol=0),
        "Probabilidades inválidas"
    )

    if ablate:
        require(
            np.count_nonzero(z[:, :, 2, :]) == 0,
            "M3 no permanece anulado"
        )

    # No se redefine ninguna métrica matemática.
    m = evaluar_c(
        z, model,
        seed=seed + TEST_OFFSET + 700000,
        ablate_gw=ablate
    )

    for key in METRICS:
        require(np.isfinite(m[key]), f"Métrica inválida: {key}")

    components = np.array(
        [m[f"c{i}"] for i in range(1, 6)]
    )

    require(
        np.all((components >= -1e-9)
               & (components <= 1. + 1e-9)),
        "Componentes fuera de rango"
    )

    require(
        close(m["C"], components.mean(), 1e-10),
        "Inconsistencia aritmética en C"
    )

    require(
        close(m["Cg"], np.prod(components) ** .2, 1e-10),
        "Inconsistencia geométrica en Cg"
    )

    s = base.summary(y, p)

    return m, s, p


def first_cross(rows, metric, threshold):
    baseline = next(
        float(r[metric]) for r in rows
        if r["condition"] == "baseline"
    )

    if baseline <= 0:
        return None, False

    for fraction in LEVELS[1:]:
        row = next(
            r for r in rows
            if r["condition"] == f"prune_{fraction}"
        )

        if float(row[metric]) / baseline <= threshold:
            return fraction, True

    return None, True


def threshold_rows(rows, arch, seed):
    output = []

    for threshold in THRESHOLDS:
        c, valid_c = first_cross(rows, "C", threshold)
        a, valid_a = first_cross(rows, "accuracy", threshold)

        if not valid_c or not valid_a:
            order = "baseline_invalido"
        elif c is None and a is None:
            order = "sin_cruce"
        elif c is None:
            order = "accuracy_primero"
        elif a is None:
            order = "C_primero"
        elif c < a:
            order = "C_primero"
        elif a < c:
            order = "accuracy_primero"
        else:
            order = "simultaneo"

        output.append({
            "arquitectura": arch,
            "seed": seed,
            "umbral_retencion": threshold,
            "primer_cruce_C": c,
            "primer_cruce_accuracy": a,
            "orden": order,
        })

    return output


def evaluate_case(model, arch, seed, init):
    x, y = conjunto_evaluacion(
        preparar_patrones(8, seed),
        seed + TEST_OFFSET,
        NAMP, NSTEPS
    )

    rows, amps, preds = [], [], []
    original_weights = model.W.detach().clone()

    for condition, fraction, ablate in CONDITIONS:
        candidate, sparsity = intervene(model, fraction, ablate)
        m, s, p = measure(candidate, x, y, seed, ablate)

        tag = {
            "arquitectura": arch,
            "seed": seed,
            "init_seed": init,
            "condition": condition,
            "fraction_requested": fraction,
        }

        rows.append({
            **tag,
            **sparsity,
            **m,
            **s,
            "accuracy": s["accuracy_supraliminal"],
        })

        for i, amp in enumerate(DATA_AMPLITUDES):
            sl = slice(i * NAMP, (i + 1) * NAMP)

            amps.append({
                **tag,
                "amplitude": amp,
                **base.metrics(y[sl], p[sl]),
            })

        for i in range(len(y)):
            preds.append({
                **tag,
                "sample": i,
                "amplitude": DATA_AMPLITUDES[i // NAMP],
                "y_true": int(y[i]),
                "y_pred": int(p[i].argmax()),
                **{f"p{k}": float(p[i, k]) for k in range(4)},
            })

        require(
            torch.equal(model.W.detach(), original_weights),
            "El modelo intacto fue modificado"
        )

        print(
            arch, seed, condition,
            f"C={m['C']:.6f}",
            f"acc_sup={s['accuracy_supraliminal']:.4f}",
            f"acc_global={s['accuracy_global']:.4f}",
            flush=True
        )

    require(
        [len(rows), len(amps), len(preds)] == [8, 80, 4800],
        "Condiciones experimentales incompletas"
    )

    return rows, amps, preds, threshold_rows(rows, arch, seed)


def verify_practical():
    """Prueba reducida separada de la confirmación."""

    seed = 690

    for arch in ARCHS:
        model, results, amps, preds, curves = base.train(
            arch, seed, seed + OFFSETS[0], 2, (2,)
        )

        require(len(results) == 1, "Prueba de entrenamiento")
        require(len(preds) == 600, "Prueba de predicción")

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "pesos.pt"

            torch.save(model.state_dict(), path)

            restored = construir(arch, d=8, lectura="final")
            restored.load_state_dict(
                torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True
                ),
                strict=True
            )
            restored.eval()

            for key, value in model.state_dict().items():
                require(
                    torch.equal(value, restored.state_dict()[key]),
                    "Error de recuperación de pesos"
                )

            rows, amps, preds, thresholds = evaluate_case(
                restored, arch, seed, seed + OFFSETS[0]
            )

            require(
                [len(rows), len(amps), len(preds), len(thresholds)]
                == [8, 80, 4800, 2],
                "Prueba reducida incompleta"
            )

            write_csv(directory / "prueba.csv", rows)
            require(
                len(read_csv(directory / "prueba.csv")) == 8,
                "Error de exportación"
            )

    print(
        "VERIFICACIÓN REDUCIDA SATISFACTORIA. "
        "No se generaron resultados confirmatorios.",
        flush=True
    )


def publish_csv(path, rows):
    """Publica sin sobrescribir resultados anteriores distintos."""

    stage = new_stage(path.parent, path.stem)
    temp = stage / path.name

    write_csv(temp, rows)

    if path.exists():
        require(
            sha(path) == sha(temp),
            f"Salida existente incompatible: {path}"
        )
        temp.unlink()
    else:
        temp.rename(path)

    stage.rmdir()


def execute(protocol, resume):
    protocol_path = OUT / (PREFIX + "protocolo.json")

    if OUT.exists() and any(OUT.iterdir()):
        require(
            resume,
            "Existen resultados. Utiliza --reanudar."
        )
        require(
            protocol_path.exists(),
            "Falta el protocolo congelado"
        )
        require(
            read_json(protocol_path) == protocol,
            "Protocolo, versiones o fuentes diferentes"
        )
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        publish_json(protocol_path, protocol)

    protocol_digest = sha(protocol_path)

    pattern_data = pattern_rows(SEEDS)

    publish_csv(
        OUT / (PREFIX + "patrones.csv"),
        pattern_data
    )

    checkpoint_root = OUT / "Checkpoints"
    cases_root = OUT / "Casos"

    results, amps, preds = [], [], []
    curves, selections, thresholds = [], [], []
    development_results = []

    for arch in ARCHS:
        for seed in SEEDS:
            case_name = f"{arch}_{seed}"
            candidates = []

            for offset in OFFSETS:
                init = seed + offset

                directory = (
                    checkpoint_root / case_name / str(init)
                )

                print("Entrenamiento:", arch, seed, init, flush=True)

                save_training(directory, arch, seed, init)

                history = read_csv(directory / "resultados.csv")

                require(
                    len(history) == len(CHECKPOINTS),
                    "Historial incompleto"
                )

                final = next(
                    r for r in history
                    if int(r["step"]) == STEPS
                    and r["conjunto"] == "desarrollo"
                )

                candidates.append(numeric_row(final))
                development_results.extend(history)

                curves.extend(read_csv(
                    directory / "curvas.csv"
                ))

            selected = max(candidates, key=base.rank)
            init = selected["init_seed"]

            selection = {
                "arquitectura": arch,
                "seed": seed,
                "init_seed": init,
                "n_inicios": len(candidates),
                "n_inicios_cumplen": sum(
                    r["cumple"] for r in candidates
                ),
                "desarrollo_cumple": selected["cumple"],
                "desarrollo_accuracy": selected["accuracy_global"],
                "desarrollo_balanced_sup":
                    selected["balanced_accuracy_supraliminal"],
                "desarrollo_recall_min":
                    selected["recall_min_supraliminal"],
            }

            case_dir = cases_root / case_name

            if not case_dir.exists():
                model = load_model(
                    checkpoint_root / case_name / str(init),
                    arch, init
                )

                stage = new_stage(cases_root, case_name)

                # La selección queda registrada antes del test.
                write_json(stage / "seleccion.json", selection)

                r, a, p, t = evaluate_case(
                    model, arch, seed, init
                )

                for name, rows in (
                    ("resultados", r),
                    ("amplitud", a),
                    ("predicciones", p),
                    ("umbrales", t),
                ):
                    write_csv(stage / (name + ".csv"), rows)

                commit(stage, case_dir)

            verify_commit(case_dir)

            require(
                read_json(case_dir / "seleccion.json") == selection,
                "Selección recuperada incompatible"
            )

            r = read_csv(case_dir / "resultados.csv")
            a = read_csv(case_dir / "amplitud.csv")
            p = read_csv(case_dir / "predicciones.csv")
            t = read_csv(case_dir / "umbrales.csv")

            require(
                [len(r), len(a), len(p), len(t)] == [8, 80, 4800, 2],
                "Caso recuperado incompleto"
            )

            baseline = next(
                row for row in r
                if row["condition"] == "baseline"
            )

            selection["test_cumple"] = int(baseline["cumple"])
            selection["test_accuracy_global"] = float(
                baseline["accuracy_global"]
            )

            selections.append(selection)
            results.extend(r)
            amps.extend(a)
            preds.extend(p)
            thresholds.extend(t)

    ncases = len(ARCHS) * len(SEEDS)
    nruns = ncases * len(OFFSETS)
    nconditions = len(CONDITIONS)
    namplitudes = len(DATA_AMPLITUDES)
    ncurve = len({1, STEPS, *range(25, STEPS + 1, 25)})

    expected = [
        ncases * nconditions,
        ncases * nconditions * namplitudes,
        ncases * nconditions * namplitudes * NAMP,
        nruns * ncurve,
        ncases,
        ncases * len(THRESHOLDS),
        nruns * len(CHECKPOINTS),
    ]

    actual = [
        len(results), len(amps), len(preds),
        len(curves), len(selections), len(thresholds),
        len(development_results),
    ]

    require(actual == expected, f"Registros inesperados: {actual}")

    keys = unique_index(
        results,
        lambda r: (
            r["arquitectura"],
            int(r["seed"]),
            r["condition"]
        )
    )

    expected_keys = {
        (arch, seed, condition)
        for arch in ARCHS
        for seed in SEEDS
        for condition, _, _ in CONDITIONS
    }

    require(set(keys) == expected_keys, "Diseño factorial incompleto")

    for name, digest in protocol["source_hashes"].items():
        require(sha(HERE / name) == digest, f"Fuente alterada: {name}")

    for name, digest in protocol["prior_hashes"].items():
        require(sha(PRIOR / name) == digest, f"Datos previos alterados: {name}")

    require(
        sha(protocol_path) == protocol_digest,
        "Protocolo alterado durante la ejecución"
    )

    outputs = {
        "resultados": results,
        "amplitud": amps,
        "predicciones": preds,
        "curvas": curves,
        "seleccion": selections,
        "umbrales": thresholds,
        "desarrollo": development_results,
        "patrones": pattern_data,
    }

    audit_report = audit_new(
        results, amps, preds, selections,
        thresholds, development_results, curves
    )

    audit_report["protocol_sha256"] = protocol_digest

    publish_json(
        OUT / (PREFIX + "auditoria.json"),
        audit_report
    )

    for name, rows in outputs.items():
        publish_csv(
            OUT / (PREFIX + name + ".csv"),
            rows
        )

    metadata = {
        "completed": True,
        "hypothesis_confirmed": None,
        "statistical_inference_pending": True,
        "audit_pass": True,
        "audit_sha256": sha(
            OUT / (PREFIX + "auditoria.json")
        ),
        "n_training_runs": nruns,
        "n_selected_models": ncases,
        "n_training_steps": nruns * STEPS,
        "n_cases": ncases,
        "counts": {name: len(rows) for name, rows in outputs.items()},
        "development_pass": sum(r["desarrollo_cumple"] for r in selections),
        "test_pass": sum(r["test_cumple"] for r in selections),
        "excluded_cases": 0,
        "protocol_sha256": protocol_digest,
        "source_hashes_unchanged": True,
        "output_sha256": {
            name: sha(OUT / (PREFIX + name + ".csv"))
            for name in outputs
        },
    }

    meta_path = OUT / (PREFIX + "metadata.json")

    if meta_path.exists():
        require(
            read_json(meta_path) == metadata,
            "Metadatos finales incompatibles"
        )
    else:
        publish_json(meta_path, metadata)

    print("EXPERIMENTO FINALIZADO", flush=True)
    print("Resultados:", OUT.resolve(), flush=True)
    print("Contraste estadístico pendiente.", flush=True)



def environment_info():
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": str(np.__version__),
        "torch": str(torch.__version__),
        "scipy": str(scipy.__version__),
        "scikit_learn": str(sklearn.__version__),
        "device": "cpu",
        "torch_threads_configured": 1,
    }


def statistical_rules():
    return {
        "alpha": 0.05,
        "unit": "seed within architecture",
        "architectures_share_seed_ids": True,
        "pool_architectures_as_independent": False,
        "H1": {
            "endpoints": ["c2", "C", "accuracy"],
            "alternative": "two-sided",
            "paired_difference": "baseline minus ablation",
            "holm_family_size": 6,
            "support_per_architecture": (
                "All three adjusted p-values < 0.05, "
                "positive mean paired reductions and "
                "positive signed-rank direction."
            ),
        },
        "H5": {
            "endpoints": ["C", "accuracy"],
            "alternative": "baseline greater than pruned",
            "holm_family_size": 24,
            "support_per_architecture": (
                "Both endpoints have at least one "
                "significant reduction, and the first "
                "Holm-significant pruning level for C "
                "is strictly smaller than that for accuracy."
            ),
            "interpretation": (
                "Earlier statistical detectability only; "
                "not equivalence, temporal causality, "
                "or proof of individual precedence."
            ),
        },
        "first_crossing": {
            "thresholds": [0.90, 0.95],
            "rule": "first observed retention <= threshold",
            "no_crossing": "right-censored beyond sampled grid",
            "one_endpoint_crosses": (
                "Crossing endpoint is first within grid."
            ),
            "both_no_crossing": "sin_cruce",
            "same_level": "simultaneo",
            "nonpositive_baseline": "baseline_invalido",
            "binomial_alternative": "C-first proportion > 0.5",
            "binomial_denominator": (
                "Only C-first and accuracy-first cases."
            ),
            "inferential_status": "exploratory",
        },
        "bootstrap": {
            "replicates": 10000,
            "confidence_level": 0.95,
            "method": "paired percentile",
            "resampling_unit": "complete seed profile",
            "rng_seed": 20261201,
            "multiplicity_adjusted": False,
        },
        "wilcoxon": {
            "implementation": "R stats::wilcox.test",
            "paired": True,
            "exact": False,
            "continuity_correction": True,
            "zero_differences": "discard for signed ranks",
            "all_zero_differences": "p = 1",
            "multiple_testing": "Holm",
        },
        "H6_interpretation": {
            "both_H1_H5_in_both_architectures": (
                "Support for generalization of the "
                "previous operational findings."
            ),
            "some_but_not_all_blocks_supported": (
                "Partial or architecture-dependent support."
            ),
            "no_blocks_supported": (
                "Not supported under this protocol."
            ),
            "individual_precedence": (
                "Exploratory additional evidence only."
            ),
            "failed_learning": (
                "Retain all cases; report basal failures "
                "and qualify interpretation."
            ),
            "scope": (
                "Two related recurrent architectures "
                "trained by gradient. No universal claim."
            ),
        },
    }


@contextmanager
def execution_lock():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock_path = CONTROL / "H6_confirmatorio.lock"

    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(
                handle.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            raise RuntimeError(
                "Ya existe otra ejecución H6 activa."
            )

        try:
            yield
        finally:
            fcntl.flock(
                handle.fileno(),
                fcntl.LOCK_UN
            )


def publish_json(path, data):
    if path.exists():
        require(
            read_json(path) == data,
            f"JSON existente incompatible: {path}"
        )
        return

    stage = new_stage(path.parent, path.stem)
    temporary = stage / path.name

    write_json(temporary, data)

    # Enlace exclusivo: no sobrescribe otro resultado.
    os.link(temporary, path)
    temporary.unlink()
    stage.rmdir()


def pattern_rows(seeds):
    rows = []

    for seed in seeds:
        patterns = preparar_patrones(8, seed)
        diagnostic = auditar_patrones(patterns)

        row = {
            "seed": seed,
            "n_classes": diagnostic["n_classes"],
            "dimension": diagnostic["dimension"],
            "unique_patterns": diagnostic["unique_patterns"],
            "minimum_pairwise_distance":
                diagnostic["minimum_pairwise_distance"],
            "all_patterns_distinguishable":
                int(diagnostic["unique_patterns"] == 4),
            "patterns": json.dumps(patterns.tolist()),
        }

        for i, j in combinations(range(4), 2):
            row[f"euclidean_{i}_{j}"] = (
                diagnostic["euclidean_distances"][i][j]
            )
            row[f"hamming_{i}_{j}"] = (
                diagnostic["hamming_distances"][i][j]
            )

        rows.append(row)

    return rows


def audit_new(results, amps, preds, selections,
              thresholds, development, curves):

    def case_key(row):
        return (
            row["arquitectura"],
            int(row["seed"])
        )

    def result_key(row):
        return (
            *case_key(row),
            row["condition"]
        )

    result_index = unique_index(results, result_key)

    amp_index = unique_index(
        amps,
        lambda r: (
            result_key(r),
            float(r["amplitude"])
        )
    )

    selection_index = unique_index(selections, case_key)

    expected_cases = {
        (arch, seed)
        for arch in ARCHS
        for seed in SEEDS
    }

    require(
        set(selection_index) == expected_cases,
        "Selecciones confirmatorias incompletas"
    )

    expected_results = {
        (*case, condition)
        for case in expected_cases
        for condition, _, _ in CONDITIONS
    }

    require(
        set(result_index) == expected_results,
        "Claves confirmatorias incompletas"
    )

    require(
        set(amp_index) == {
            (key, float(amp))
            for key in expected_results
            for amp in DATA_AMPLITUDES
        },
        "Amplitudes confirmatorias incompletas"
    )

    dev_index = unique_index(development, prior_key)

    expected_development = {
        (
            arch, seed, seed + offset,
            step, "desarrollo"
        )
        for arch, seed in expected_cases
        for offset in OFFSETS
        for step in CHECKPOINTS
    }

    require(
        set(dev_index) == expected_development,
        "Desarrollo confirmatorio incompleto"
    )

    curve_index = unique_index(
        curves,
        lambda r: (
            *case_key(r),
            int(r["init_seed"]),
            int(r["step"])
        )
    )

    expected_curve_steps = {
        1, STEPS, *range(25, STEPS + 1, 25)
    }

    require(
        set(curve_index) == {
            (arch, seed, seed + offset, step)
            for arch, seed in expected_cases
            for offset in OFFSETS
            for step in expected_curve_steps
        },
        "Curvas confirmatorias incompletas"
    )

    for key, row in curve_index.items():
        require(
            close(base.lr_at(key[-1]), row["lr"]),
            "Tasa de aprendizaje incompatible"
        )

        expected_loss = (
            float(row["loss_class"])
            + .5 * float(row["loss_value"])
            + float(row["loss_self"])
        )

        require(
            np.isfinite(expected_loss)
            and close(
                expected_loss,
                row["loss_total"], 2e-6
            ),
            "Pérdida confirmatoria incompatible"
        )

        require(
            np.isfinite(
                float(row["grad_norm_before_clip"])
            ),
            "Gradiente confirmatorio no finito"
        )

    for arch, seed in expected_cases:
        candidates = [
            numeric_row(dev_index[
                (
                    arch, seed, seed + offset,
                    STEPS, "desarrollo"
                )
            ])
            for offset in OFFSETS
        ]

        selected = max(candidates, key=base.rank)
        stored = selection_index[(arch, seed)]

        require(
            selected["init_seed"]
            == int(stored["init_seed"]),
            "Selección confirmatoria incorrecta"
        )

        require(
            sum(r["cumple"] for r in candidates)
            == int(stored["n_inicios_cumplen"]),
            "Conteo de inicios incorrecto"
        )

        require(
            int(stored["desarrollo_cumple"])
            == int(selected["cumple"]),
            "Criterio de desarrollo incorrecto"
        )

    groups = defaultdict(list)

    for row in preds:
        groups[result_key(row)].append(row)

    require(
        set(groups) == expected_results,
        "Grupos de predicciones incompletos"
    )

    expected_labels = {}
    expected_amplitudes = np.repeat(
        DATA_AMPLITUDES, NAMP
    )

    nsamples = len(expected_amplitudes)

    for key, rows in groups.items():
        arch, seed, condition = key

        rows.sort(key=lambda r: int(r["sample"]))

        require(
            len(rows) == nsamples,
            f"Predicciones incompletas: {key}"
        )

        require(
            [int(r["sample"]) for r in rows]
            == list(range(nsamples)),
            f"Muestras duplicadas: {key}"
        )

        init = int(
            selection_index[(arch, seed)]["init_seed"]
        )

        require(
            all(int(r["init_seed"]) == init for r in rows),
            "Predicciones de una inicialización incorrecta"
        )

        y = np.array([
            int(r["y_true"]) for r in rows
        ])

        p = np.array([
            [float(r[f"p{k}"]) for k in range(4)]
            for r in rows
        ], dtype=np.float32)

        require(
            np.isfinite(p).all()
            and np.all((p >= 0) & (p <= 1)),
            "Probabilidades inválidas"
        )

        require(
            np.allclose(
                p.sum(axis=1), 1.,
                atol=1e-6, rtol=0.
            ),
            "Probabilidades no normalizadas"
        )

        require(
            np.array_equal(
                p.argmax(axis=1),
                [int(r["y_pred"]) for r in rows]
            ),
            "Predicción incompatible"
        )

        require(
            np.allclose(
                [float(r["amplitude"]) for r in rows],
                expected_amplitudes,
                atol=1e-12, rtol=0.
            ),
            "Orden de amplitudes incorrecto"
        )

        if seed not in expected_labels:
            _, labels = conjunto_evaluacion(
                preparar_patrones(8, seed),
                seed + TEST_OFFSET,
                NAMP, NSTEPS
            )
            expected_labels[seed] = labels

        require(
            np.array_equal(y, expected_labels[seed]),
            f"Etiquetas de test incompatibles: {key}"
        )

        stored = result_index[key]

        require(
            int(stored["init_seed"]) == init,
            "Resultado de inicialización incorrecta"
        )

        calculated = base.summary(y, p)

        for metric, value in calculated.items():
            require(
                close(value, stored[metric], 2e-6),
                f"Métrica incompatible: {key}, {metric}"
            )

        require(
            close(
                calculated["accuracy_supraliminal"],
                stored["accuracy"]
            ),
            "Exactitud principal incompatible"
        )

        if condition == "baseline":
            selection = selection_index[(arch, seed)]

            require(
                int(selection["test_cumple"])
                == int(calculated["cumple"]),
                "Criterio de test incompatible"
            )

            require(
                close(
                    calculated["accuracy_global"],
                    selection["test_accuracy_global"]
                ),
                "Exactitud basal incompatible"
            )

        for i, amp in enumerate(DATA_AMPLITUDES):
            sl = slice(i * NAMP, (i + 1) * NAMP)

            metrics = base.metrics(y[sl], p[sl])
            stored_amp = amp_index[(key, float(amp))]

            require(
                int(stored_amp["init_seed"]) == init,
                "Amplitud de inicialización incorrecta"
            )

            for metric, value in metrics.items():
                require(
                    close(value, stored_amp[metric], 2e-6),
                    f"Métrica por amplitud: {key}, {metric}"
                )

        components = np.array([
            float(stored[f"c{k}"])
            for k in range(1, 6)
        ])

        require(
            np.isfinite(components).all()
            and np.all(components >= 0)
            and np.all(components <= 1 + 1e-9),
            "Componentes funcionales inválidos"
        )

        require(
            close(
                components.mean(),
                stored["C"], 1e-10
            ),
            "Error de reconstrucción de C"
        )

        require(
            close(
                np.prod(components) ** .2,
                stored["Cg"], 1e-10
            ),
            "Error de reconstrucción de Cg"
        )

        active = int(stored["n_weights_baseline_active"])
        remaining = int(stored["n_weights_remaining"])
        removed = int(stored["n_weights_removed"])

        require(
            active > 0
            and 0 <= remaining <= active
            and removed == active - remaining,
            "Conteo de pesos incompatible"
        )

        require(
            close(
                removed / active,
                stored["fraction_realized"]
            ),
            "Fracción efectiva incompatible"
        )

        if condition == "baseline":
            require(
                removed == 0,
                "Modelo basal intervenido"
            )

    threshold_index = unique_index(
        thresholds,
        lambda r: (
            *case_key(r),
            float(r["umbral_retencion"])
        )
    )

    require(
        set(threshold_index) == {
            (*case, threshold)
            for case in expected_cases
            for threshold in THRESHOLDS
        },
        "Umbrales confirmatorios incompletos"
    )

    for arch, seed in expected_cases:
        case_results = [
            result_index[(arch, seed, condition)]
            for condition, _, _ in CONDITIONS
        ]

        fractions = [
            float(r["fraction_realized"])
            for r in case_results
            if r["condition"] != "ablate_3"
        ]

        require(
            fractions == sorted(fractions),
            "Poda efectiva no monótona"
        )

        reconstructed = threshold_rows(
            case_results, arch, seed
        )

        for row in reconstructed:
            stored = threshold_index[
                (arch, seed, row["umbral_retencion"])
            ]

            require(
                row["orden"] == stored["orden"],
                "Orden de deterioro incompatible"
            )

            for metric in (
                "primer_cruce_C",
                "primer_cruce_accuracy"
            ):
                require(
                    close(row[metric], stored[metric]),
                    "Primer cruce incompatible"
                )

    print(
        "AUDITORÍA CONFIRMATORIA SATISFACTORIA",
        flush=True
    )

    return {
        "passed": True,
        "n_cases": len(expected_cases),
        "n_results": len(results),
        "n_amplitude_records": len(amps),
        "n_predictions": len(preds),
        "n_selections": len(selections),
        "n_thresholds": len(thresholds),
        "n_development_records": len(development),
        "n_curve_records": len(curves),
        "duplicates": 0,
        "prediction_metrics_reconstructed": True,
        "labels_reproduced": True,
        "selection_reconstructed": True,
        "C_and_Cg_reconstructed": True,
        "crossings_reconstructed": True,
        "weights_counts_checked": True,
    }


def verify_pipeline(audit):
    global OUT, SEEDS, STEPS, CHECKPOINTS
    global evaluate_case

    original = (
        OUT, SEEDS, STEPS, CHECKPOINTS
    )

    original_evaluate = evaluate_case
    original_train = base.train

    calls = {"training": 0, "cases": 0}

    class SimulatedInterruption(Exception):
        pass

    def counted_train(*args, **kwargs):
        calls["training"] += 1
        return original_train(*args, **kwargs)

    def interrupted_case(*args, **kwargs):
        calls["cases"] += 1

        if calls["cases"] == 2:
            raise SimulatedInterruption(
                "Interrupción técnica controlada"
            )

        return original_evaluate(*args, **kwargs)

    try:
        with tempfile.TemporaryDirectory(
            prefix="H6_verificacion_"
        ) as temporary:

            OUT = Path(temporary) / "Prueba"
            SEEDS = (690,)
            STEPS = 2
            CHECKPOINTS = (2,)

            protocol = protocol_for(audit)
            protocol["stage"] = "technical_smoke_test"

            base.train = counted_train
            evaluate_case = interrupted_case

            interrupted = False

            try:
                execute(protocol, False)
            except SimulatedInterruption:
                interrupted = True

            require(
                interrupted,
                "No se reprodujo la interrupción"
            )

            require(
                calls["training"] == 6,
                "Número de entrenamientos de prueba"
            )

            require(
                not (
                    OUT / (PREFIX + "metadata.json")
                ).exists(),
                "Se publicó una prueba incompleta"
            )

            completed_runs = sorted(
                (OUT / "Checkpoints").glob(
                    "*/*/manifest.json"
                )
            )

            completed_cases = sorted(
                (OUT / "Casos").glob(
                    "*/manifest.json"
                )
            )

            require(
                len(completed_runs) == 6
                and len(completed_cases) == 1,
                "Persistencia parcial incompatible"
            )

            preserved = {
                str(path): sha(path)
                for path in (
                    completed_runs + completed_cases
                )
            }

            evaluate_case = original_evaluate

            # Reanudación real de la misma ruta.
            execute(protocol, True)

            require(
                calls["training"] == 6,
                "Se repitió un entrenamiento completo"
            )

            for name, digest in preserved.items():
                require(
                    sha(Path(name)) == digest,
                    "Se modificó un registro recuperado"
                )

            metadata = read_json(
                OUT / (PREFIX + "metadata.json")
            )

            require(
                metadata["completed"]
                and metadata["audit_pass"]
                and metadata["n_training_runs"] == 6
                and metadata["n_training_steps"] == 12
                and metadata["counts"]["resultados"] == 16
                and metadata["counts"]["predicciones"] == 9600,
                "Prueba integral incompleta"
            )

            # Una segunda recuperación debe ser idempotente.
            before = {
                p.name: sha(p)
                for p in OUT.iterdir()
                if p.is_file()
            }

            execute(protocol, True)

            after = {
                p.name: sha(p)
                for p in OUT.iterdir()
                if p.is_file()
            }

            require(
                before == after
                and calls["training"] == 6,
                "Reanudación no idempotente"
            )

    finally:
        OUT, SEEDS, STEPS, CHECKPOINTS = original
        base.train = original_train
        evaluate_case = original_evaluate

    print(
        "PRUEBA INTEGRAL DE REANUDACIÓN SATISFACTORIA",
        flush=True
    )


def save_receipt(protocol):
    data = {
        "passed": True,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "protocol": protocol,
        "prior_audit_pass": True,
        "recovery_test_pass": True,
        "idempotence_test_pass": True,
        "technical_pipeline_test_pass": True,
        "confirmatory_test_executed": False,
    }

    stage = new_stage(CONTROL, "verificacion")
    temporary = stage / RECEIPT.name

    write_json(temporary, data)

    # Conserva certificados previos de otras revisiones.
    if RECEIPT.exists():
        old_digest = sha(RECEIPT)
        archived = CONTROL / (
            "H6_verificacion_" + old_digest + ".json"
        )

        if not archived.exists():
            os.link(RECEIPT, archived)

    os.replace(temporary, RECEIPT)
    stage.rmdir()


def require_receipt(protocol):
    require(
        RECEIPT.is_file(),
        "Ejecuta primero --verificar"
    )

    receipt = read_json(RECEIPT)

    require(
        receipt.get("passed") is True
        and receipt.get("prior_audit_pass") is True
        and receipt.get("recovery_test_pass") is True
        and receipt.get("idempotence_test_pass") is True
        and receipt.get("technical_pipeline_test_pass") is True,
        "Certificado de verificación no satisfactorio"
    )

    require(
        receipt.get("protocol") == protocol,
        "Código, protocolo o entorno cambiado. "
        "Ejecuta nuevamente --verificar."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument("--verificar", action="store_true")
    mode.add_argument("--reanudar", action="store_true")

    args = parser.parse_args()

    with execution_lock():
        audit = audit_prior()
        protocol = protocol_for(audit)

        if args.verificar:
            verify_pipeline(audit)
            save_receipt(protocol)

            print(
                "VERIFICACIÓN INTEGRAL SATISFACTORIA.",
                flush=True
            )
            print(
                "Certificado:", RECEIPT,
                flush=True
            )
            return

        require_receipt(protocol)
        execute(protocol, args.reanudar)


if __name__ == "__main__":
    main()
