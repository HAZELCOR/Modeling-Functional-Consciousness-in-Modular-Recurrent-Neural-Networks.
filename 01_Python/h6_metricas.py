"""Índice original C de cmodel.py, sin redefinir c1-c5.

ADVERTENCIA: en la red refinada, los módulos local1/local2 no están incluidos
por cmodel.index_components en el balance c4. Se devuelve c4 ORIGINAL
aplicado a la W recurrente, y el informe lo declara proxy incompleto.
"""
from __future__ import annotations
import numpy as np
from cmodel import ModelConfig, index_components


def pesos_efectivos(model, ablate_gw=False):
    w = (model.W.detach().cpu().numpy() * model.mask.detach().cpu().numpy()).copy()
    if ablate_gw:
        d = model.d
        w[2*d:3*d, :] = 0.
        w[:, 2*d:3*d] = 0.
    return w


def evaluar_c(states, model, *, seed=0, ablate_gw=False):
    x = np.asarray(states, dtype=np.float32)
    if x.ndim != 4 or x.shape[2:] != (6, model.d) or x.shape[0] < 4:
        raise ValueError(f'Esperado [B,T,6,{model.d}] con B>=4; recibido {x.shape}')
    cfg = ModelConfig(d=model.d, n_steps=x.shape[1])
    ret = index_components(x, pesos_efectivos(model, ablate_gw), cfg, seed=seed)
    if not np.isfinite([ret[k] for k in ('c1','c2','c3','c4','c5','C')]).all():
        raise RuntimeError('Componente no finito')
    return ret
