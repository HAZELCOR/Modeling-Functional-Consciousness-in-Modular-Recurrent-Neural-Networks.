"""Arquitecturas temporales para H6. No modifica el índice C de cmodel.py.

Dos arquitecturas y dos lectores CLARAMENTE DISTINTOS:
- final: lector original del último estado M6; conserva el piloto anterior;
- ventana: lector de la media temporal de M6 durante y después del estímulo
  (t=10..24). Es una MODIFICACIÓN EXPERIMENTAL EXPLORATORIA del lector,
  no una replicación confirmatoria del protocolo original.
"""
from __future__ import annotations
import torch
from torch import nn
from deeprnn import DeepGWRNN


class DeepGWRNNRefinada(DeepGWRNN):
    def __init__(self, d=8, classes=4, alpha=.3, beta=14., theta=.5):
        super().__init__(d=d, classes=classes, alpha=alpha, beta=beta, theta=theta)
        self.local1 = nn.Linear(d, d, bias=False)
        self.local2 = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.local2.weight)
        self.register_buffer('refine_scale', torch.tensor(.05, dtype=torch.float32))

    def step(self, x, u):
        z = super().step(x, u)
        modules = z.reshape(z.shape[0], 6, self.d)
        delta = self.local2(torch.tanh(self.local1(modules)))
        return (modules + self.refine_scale * torch.tanh(delta)).reshape(z.shape[0], 6*self.d)


class LectorTemporal(nn.Module):
    """Envuelve una red sin alterar su dinámica ni sus estados para C.

    El lector de clasificación usa M6, media temporal de t=10 a t=24.
    Sigue siendo una tarea de cuatro clases, pero cambia el tiempo de lectura.
    """
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.d = base.d
        self.mask = base.mask

    @property
    def W(self):
        return self.base.W

    @property
    def local1(self):
        return getattr(self.base, 'local1', None)

    @property
    def local2(self):
        return getattr(self.base, 'local2', None)

    def forward(self, sequence, ablate_gw=False):
        out = self.base(sequence, ablate_gw=ablate_gw)
        T = out['states'].shape[1]
        if T <= 15:
            raise ValueError('Lector temporal requiere al menos 16 pasos')
        M6 = out['states'][:, 10:min(25,T), 5, :].mean(dim=1)
        return {**out, 'logits': self.base.report(M6)}


def construir(arquitectura: str, d: int = 8, lectura: str = 'final'):
    if arquitectura == 'rnn':
        model = DeepGWRNN(d=d)
    elif arquitectura == 'rnn_refinada':
        model = DeepGWRNNRefinada(d=d)
    else:
        raise ValueError(f'Arquitectura desconocida: {arquitectura}')
    if lectura == 'final':
        return model
    if lectura == 'ventana':
        return LectorTemporal(model)
    raise ValueError('lectura debe ser final o ventana')


ARQUITECTURAS = ('rnn', 'rnn_refinada')
