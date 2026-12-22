from __future__ import annotations
import argparse
import copy
import csv
import importlib.util
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def cargar_verificador(path):
    spec = importlib.util.spec_from_file_location('h5_verificador_independiente', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ejecutar_semilla(seed, args, verificador):
    from deepgw import DeepGWNet, prepare_task, train_static
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    Xtrain, ytrain, Xtest, ytest, width, classes = prepare_task(args.task, seed)
    model = DeepGWNet(input_size=Xtrain.shape[1], width=width, classes=classes)
    train_static(model, Xtrain, ytrain, steps=args.steps, seed=seed)
    original = verificador.evaluate(model, Xtrain, Xtest, ytest, args.task, seed)
    resultados = [dict(seed=seed, task=args.task, condition='baseline', pruning=0.,
                       original_training_steps=args.steps, finetuning_steps=0,
                       learning_rate=args.finetune_lr, observed_sparsity=0.,
                       total_weights=sum(m.weight.numel() for m in verificador.capas(model)),
                       remaining_weights=sum(m.weight.numel() for m in verificador.capas(model)), **original)]
    for fraccion in args.levels:
        sparse = copy.deepcopy(model)
        masks, total, kept, sparsity = verificador.poda_global(sparse, fraccion)
        verificador.ajuste_fino(sparse, Xtrain, ytrain, args.finetune_steps,
                                args.finetune_lr, seed + 700000, masks)
        metrica = verificador.evaluate(sparse, Xtrain, Xtest, ytest, args.task, seed)
        resultados.append(dict(seed=seed, task=args.task, condition='prune_global_finetuned',
                               pruning=fraccion, original_training_steps=args.steps,
                               finetuning_steps=args.finetune_steps,
                               learning_rate=args.finetune_lr, observed_sparsity=sparsity,
                               total_weights=total, remaining_weights=kept, **metrica))
        print(seed, 'poda', fraccion, 'C', round(metrica['C_proxy_calibracion_independiente'], 5),
              'accuracy', round(metrica['accuracy'], 5), flush=True)
    return resultados


def guardar_atomico(path, registros):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(registros[0].keys()))
        writer.writeheader()
        writer.writerows(registros)
    tmp.replace(path)


def analizar(path, levels, n_seeds, threshold):
    df = pd.read_csv(path)
    metricas = ['C_proxy_calibracion_independiente', 'accuracy']
    conds = df.pivot(index='seed', columns='pruning', values=metricas)
    rets = {m: conds[m].div(conds[m][0.], axis=0) * 100 for m in metricas}
    if not np.all(np.isfinite(rets[metricas[0]].to_numpy())):
        raise ValueError('Retencion no finita en C')
    if not np.all(np.isfinite(rets[metricas[1]].to_numpy())):
        raise ValueError('Retencion no finita en accuracy')
    summary = []
    for level in levels:
        cr = rets[metricas[0]][level]
        ar = rets[metricas[1]][level]
        difference = ar - cr
        cmeans = df.loc[df.pruning == level, metricas[0]].mean()
        ameans = df.loc[df.pruning == level, metricas[1]].mean()
        cbase = df.loc[df.pruning == 0., metricas[0]].mean()
        abase = df.loc[df.pruning == 0., metricas[1]].mean()
        summary.append({'pruning':level, 'retencion_C_medias_pct':100*cmeans/cbase,
                        'retencion_accuracy_medias_pct':100*ameans/abase,
                        'diferencia_retenciones_pareada_pp':difference.mean(),
                        'semillas_accuracy_mayor_C':int((difference>0).sum())})
    summary_path = path.with_name(path.stem + '_resumen.csv')
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    onset = []
    for seed in rets[metricas[0]].index:
        entries = {'seed': seed}
        for metric, col in [('C', metricas[0]), ('accuracy', metricas[1])]:
            crosses = [level for level in levels if rets[col].loc[seed, level] <= threshold]
            entries[f'primer_nivel_{metric}'] = crosses[0] if crosses else np.nan
        first_c = entries['primer_nivel_C']
        first_a = entries['primer_nivel_accuracy']
        if np.isnan(first_c):
            entries['C_antes_accuracy'] = False
        elif np.isnan(first_a):
            entries['C_antes_accuracy'] = True
        else:
            entries['C_antes_accuracy'] = bool(first_c < first_a)
        onset.append(entries)
    onset_path = path.with_name(path.stem + '_umbrales.csv')
    pd.DataFrame(onset).to_csv(onset_path, index=False)
    print('\nResumen de retenciones:')
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print('\nUmbral de retencion:', threshold, '%')
    print('Semillas con deterioro de C antes que accuracy:',sum(item['C_antes_accuracy'] for item in onset),'de',n_seeds)
    print('Archivos:', path, summary_path, onset_path, sep='\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--finetune-script', required=True)
    parser.add_argument('--task', choices=['digits','patterns'], default='digits')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(100,115)))
    parser.add_argument('--levels', nargs='+', type=float, default=[.3,.5,.7,.8,.9])
    parser.add_argument('--steps', type=int, default=2500)
    parser.add_argument('--finetune-steps', type=int, default=300)
    parser.add_argument('--finetune-lr', type=float, default=.001)
    parser.add_argument('--threshold', type=float, default=90.)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if not 0 < args.threshold < 100:
        raise ValueError('Umbral fuera de rango')
    if not args.levels or any(not 0 < v < 1 for v in args.levels):
        raise ValueError('Los niveles de poda deben estar entre cero y uno')
    if len(set(args.levels)) != len(args.levels) or args.levels != sorted(args.levels):
        raise ValueError('Los niveles deben ser unicos y ascendentes')
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Semillas repetidas')
    sys.path.insert(0, str(Path(args.source).expanduser().resolve()))
    torch.set_num_threads(1)
    verificador = cargar_verificador(Path(args.finetune_script).expanduser().resolve())
    path = Path(args.out).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        rows = list(csv.DictReader(path.open(newline='', encoding='utf-8')))
        if not rows:
            raise ValueError('El CSV de salida existe pero esta vacio')
        for r in rows:
            if int(r['original_training_steps']) != args.steps or float(r['learning_rate']) != args.finetune_lr or r['task'] != args.task:
                raise ValueError('El CSV existente no coincide con el protocolo')
            if r['condition'] != 'baseline' and int(r['finetuning_steps']) != args.finetune_steps:
                raise ValueError('El CSV existente no coincide con los pasos de ajuste fino')
        expected = {0., *args.levels}
        existing = {int(r['seed']) for r in rows}
        for seed in existing:
            got = [float(r['pruning']) for r in rows if int(r['seed']) == seed]
            if len(got) != len(expected) or set(got) != expected:
                raise ValueError('Hay semillas incompletas o niveles incompatibles en el CSV existente')
            if seed not in args.seeds:
                raise ValueError('El CSV existente incluye semillas ajenas a esta ejecucion')
    else:
        rows = []
        existing = set()
    for seed in args.seeds:
        if seed in existing:
            print('Semilla ya completada:',seed,flush=True)
            continue
        new = ejecutar_semilla(seed,args,verificador)
        rows.extend(new)
        guardar_atomico(path,rows)
    analizar(path, args.levels, len(args.seeds), args.threshold)

if __name__ == '__main__':
    main()
