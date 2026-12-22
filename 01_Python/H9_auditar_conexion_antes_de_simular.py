#!/usr/bin/env python3
"""Auditoría PREVIA de H9: no ejecuta la simulación confirmatoria ni modifica fuentes.
Uso: python3 H9_auditar_conexion_antes_de_simular.py --source-dir /ruta/01_Python
"""
import argparse
import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-dir', required=True, type=Path)
    ap.add_argument('--report', type=Path, default=None)
    args = ap.parse_args()
    root = args.source_dir.expanduser().resolve()
    tests = {}
    def check(name, predicate, detail=''):
        tests[name] = {'pass': bool(predicate), 'detail': str(detail)}
        print(('PASS' if predicate else 'FAIL'), name, detail)

    for name in ('cmodel.py', 'pci.py', 'experiments.py'):
        if not (root / name).is_file():
            ap.error(f'Falta {root / name}; no se debe ejecutar H9.')
    sys.path.insert(0, str(root))
    for name in ('cmodel', 'pci', 'experiments'):
        sys.modules.pop(name, None)
    cm = importlib.import_module('cmodel')
    pc = importlib.import_module('pci')
    ex = importlib.import_module('experiments')
    for name in ('cmodel', 'pci', 'experiments'):
        module = {'cmodel': cm, 'pci': pc, 'experiments': ex}[name]
        check(f'import_real_{name}', Path(module.__file__).resolve() == root / f'{name}.py', module.__file__)
    check('PCI_acepta_coupling', 'coupling' in inspect.signature(pc.perturbational_complexity).parameters)
    check('PCI_acepta_ablate', 'ablate' in inspect.signature(pc.perturbational_complexity).parameters)
    check('matriz_efectiva_disponible', callable(getattr(cm, 'effective_intermodule_weights', None)))
    if not all(t['pass'] for t in tests.values()):
        return finish(args, root, tests)

    cfg = cm.ModelConfig(d=2, n_steps=16)
    W = cm.initialize_weights(cfg, 101)
    original = W.copy()
    effective = cm.effective_intermodule_weights(W, cfg.d, 0.5)
    check('W_no_mutada', np.array_equal(W, original))
    same = True; half = True
    for i in range(6):
        for j in range(6):
            sl_i = slice(i*cfg.d, (i+1)*cfg.d)
            sl_j = slice(j*cfg.d, (j+1)*cfg.d)
            a, b = effective[sl_i, sl_j], W[sl_i, sl_j]
            same &= np.array_equal(a, b) if i == j else True
            half &= np.allclose(a, 0.5*b, rtol=0, atol=1e-14) if i != j else True
    check('bloques_intramodulares_intactos', same)
    check('bloques_intermodulares_escalados_una_vez', half)
    patterns = cm.make_patterns(cfg.d, 200)
    labels = np.array([0, 1], dtype=int)
    amplitudes = np.array([0.5, 1.0])
    a = cm.run_trials(cfg, W, labels, amplitudes, patterns, 300, coupling=0.5)
    b = cm.run_trials(cfg, effective, labels, amplitudes, patterns, 300, coupling=1.0)
    check('equivalencia_dinamica_acoplamiento', np.array_equal(a, b), f'max_error={np.max(np.abs(a-b)):.3g}')

    calls = []
    def fake_trials(*pos, **kw):
        calls.append(kw)
        return np.zeros((4, cfg.n_steps, 6, cfg.d), dtype=float)
    with patch.object(pc, 'run_trials', fake_trials):
        pc.perturbational_complexity(cfg, W, patterns, 301, repeats=4, coupling=0.3, ablate=2)
    check('PCI_dos_simulaciones', len(calls) == 2)
    check('PCI_coupling_en_ambas', len(calls) == 2 and all(k.get('coupling') == 0.3 for k in calls))
    check('PCI_ablate_en_ambas', len(calls) == 2 and all(k.get('ablate') == 2 for k in calls))

    source = inspect.getsource(ex.evaluate)
    check('evaluate_entrega_coupling_a_PCI', 'coupling=coupling' in source and 'perturbational_complexity' in source)
    check('evaluate_usa_W_metric_efectiva', 'effective_intermodule_weights(W,cfg.d,coupling)' in source.replace(' ', ''))
    check('baseline_gi', np.isfinite(cfg.g_i), f'g_i={cfg.g_i}; verificar contra protocolo')
    for name, bits, expected in [
        ('lz_constante', [0]*8, 2),
        ('lz_alternante', [0,1]*4, 3),
        ('lz_mixta', [0,0,1,1,0,0,1,1], 4),
    ]:
        value = pc.lz76_count(bits)
        check(name, value == expected, f'obtenido={value}; esperado={expected} (solo prueba de regresión)')
    return finish(args, root, tests)


def finish(args, root, tests):
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (root/'cmodel.py', root/'pci.py', root/'experiments.py')}
    report = {'source_dir': str(root), 'sha256': hashes, 'checks': tests,
              'passed': all(v['pass'] for v in tests.values()),
              'scope': 'auditoria tecnica previa; no confirma H9 ni valida el protocolo matematico'}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Informe:', args.report)
    print('RESULTADO:', 'PRUEBAS TECNICAS SUPERADAS' if report['passed'] else 'BLOQUEADO: CORREGIR ANTES DE H9')
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
