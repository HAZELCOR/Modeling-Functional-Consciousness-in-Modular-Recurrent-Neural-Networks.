from __future__ import annotations
import argparse
import copy
import csv
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune
from sklearn.linear_model import Ridge


def capas(model):
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


def poda_global(model, fraction):
    layers = capas(model)
    prune.global_unstructured([(m, 'weight') for m in layers], pruning_method=prune.L1Unstructured, amount=fraction)
    masks = [(m, m.weight_mask.detach().clone()) for m in layers]
    n = sum(mask.numel() for _, mask in masks)
    kept = sum(int(torch.count_nonzero(mask)) for _, mask in masks)
    return masks, n, kept, 1 - kept / n


def ajuste_fino(model, X, y, steps, lr, seed, masks, batch=128):
    generator = torch.Generator().manual_seed(seed + 500)
    xx = torch.as_tensor(X, dtype=torch.float32)
    yy = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        inds = torch.randint(len(xx), (min(batch, len(xx)),), generator=generator)
        x, labels = xx[inds], yy[inds]
        amplitude = torch.rand(len(inds), 1, generator=generator) * 1.5
        noise = torch.randn(x.shape, generator=generator) * (.5 if xx.shape[1] == 64 else .05)
        result = model(x * amplitude + noise)
        loss = model.loss(result, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for layer, mask in masks:
        if not torch.equal(layer.weight_mask, mask):
            raise AssertionError('La mascara de poda cambio durante el ajuste fino')
        if torch.count_nonzero(layer.weight.detach()[mask == 0]).item() != 0:
            raise AssertionError('Una conexion podada volvio a activarse')


def c3_calibracion_independiente(model, Xtrain, Xtest, sd, seed):
    train_rng = np.random.default_rng(seed + 8391)
    test_rng = np.random.default_rng(seed + 29317)
    xtr = np.asarray(Xtrain, dtype=np.float32)
    xte = np.asarray(Xtest, dtype=np.float32)
    model.eval()
    def activaciones(x, rng):
        z = []
        with torch.no_grad():
            for _ in range(2):
                ruido = rng.normal(0, sd, size=x.shape).astype(np.float32)
                out = model(torch.as_tensor(x + ruido))
                z.append(out['states'].detach().cpu().numpy())
        return np.stack(z, axis=1)
    ztrain = activaciones(xtr, train_rng)
    ztest = activaciones(xte, test_rng)
    width = ztrain.shape[-1]
    tr_targets = np.delete(np.linalg.norm(ztrain, axis=-1) / np.sqrt(width), 3, axis=-1)
    te_targets = np.delete(np.linalg.norm(ztest, axis=-1) / np.sqrt(width), 3, axis=-1)
    predictor = Ridge(alpha=1., fit_intercept=True)
    predictor.fit(ztrain[:, :, 3, :].reshape(-1, width), tr_targets.reshape(-1, 5))
    target = te_targets.reshape(-1, 5)
    guess = predictor.predict(ztest[:, :, 3, :].reshape(-1, width))
    sst = ((target - target.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    sse = ((target - guess) ** 2).sum(axis=0)
    scores = np.where(sst > 1e-12, 1 - sse / np.maximum(sst, 1e-12), 0.)
    return float(np.clip(scores.mean(), 0, 1))


def evaluate(model, Xtrain, Xtest, ytest, task, seed):
    from deepgw import eval_static
    sd = .5 if task == 'digits' else .05
    metricas_base = eval_static(model, Xtest, ytest, seed=seed, noise_sd=sd)
    c3_ind = c3_calibracion_independiente(model, Xtrain, Xtest, sd, seed)
    output = dict(metricas_base)
    output['c3_calibracion_independiente'] = c3_ind
    output['C_proxy_calibracion_independiente'] = float(np.mean([output['c1'], output['c2'], c3_ind, output['c4'], output['c5']]))
    output['c5_consistencia_perturbaciones'] = output['c5']
    output['c4_balance_capas_seleccionadas'] = output['c4']
    output['C_proxy_estatico'] = output['C']
    return output


def run_one(seed, task, steps, finetune_steps, learning_rate, fraction):
    from deepgw import DeepGWNet, prepare_task, train_static
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    Xtrain, ytrain, Xtest, ytest, width, classes = prepare_task(task, seed)
    model = DeepGWNet(input_size=Xtrain.shape[1], width=width, classes=classes)
    train_static(model, Xtrain, ytrain, steps=steps, seed=seed)
    baseline = evaluate(model, Xtrain, Xtest, ytest, task, seed)
    sparse = copy.deepcopy(model)
    masks, total, kept, sparsity = poda_global(sparse, fraction)
    before = evaluate(sparse, Xtrain, Xtest, ytest, task, seed)
    ajuste_fino(sparse, Xtrain, ytrain, finetune_steps, learning_rate, seed + 700000, masks)
    after = evaluate(sparse, Xtrain, Xtest, ytest, task, seed)
    records = []
    for condition, values in [('baseline', baseline), ('prune_global', before), ('prune_global_finetuned', after)]:
        records.append(dict(seed=seed, task=task, condition=condition, original_training_steps=steps,
                            finetuning_steps=finetune_steps if condition.endswith('finetuned') else 0,
                            learning_rate=learning_rate, target_pruning=fraction, observed_sparsity=sparsity,
                            total_weights=total, remaining_weights=kept, **values))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--task', choices=['patterns', 'digits'], default='digits')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(100, 115)))
    parser.add_argument('--steps', type=int, default=2500)
    parser.add_argument('--finetune-steps', type=int, default=300)
    parser.add_argument('--finetune-lr', type=float, default=.001)
    parser.add_argument('--pruning', type=float, default=.9)
    parser.add_argument('--out', default='h5_digits_verificacion_independiente.csv')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.source).expanduser().resolve()))
    torch.set_num_threads(1)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'El archivo ya existe: {destination}. Usa otra ruta para evitar mezclar experimentos.')
    rows = []
    for seed in args.seeds:
        group = run_one(seed, args.task, args.steps, args.finetune_steps, args.finetune_lr, args.pruning)
        rows.extend(group)
        with destination.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        a, b, c = group
        print(seed, 'C_proxy', round(a['C'], 5), round(b['C'], 5), round(c['C'], 5),
              'C_calibrado', round(a['C_proxy_calibracion_independiente'], 5),
              round(c['C_proxy_calibracion_independiente'], 5),
              'accuracy', round(a['accuracy'], 5), round(c['accuracy'], 5), flush=True)
    print(destination.resolve())


if __name__ == '__main__':
    main()
