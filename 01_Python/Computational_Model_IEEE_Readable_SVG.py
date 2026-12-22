#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figura computacional H8 legible a 181 mm. SVG sin resultados ni notas.
Verifica los originales frente al protocolo congelado antes de generar.
Ejemplo:
 python3 Computational_Model_IEEE_Readable_SVG.py --source-dir . --protocol ../02_Data/H8/H8_protocolo_congelado.json --out ../02_Data/H8/Figuras_Publicacion
"""
import argparse, hashlib, json, sys, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK='#162239'; MUTED='#42546A'; CYAN='#17BFD9'; BLUE='#DCF7FF'; GREEN='#E7FAD9'; PINK='#FFE5F5'; PALE='#F2F7FF'
MODULES=['M1 Perception','M2 Memory','M3 Global workspace','M4 Self-model','M5 Evaluation','M6 Action']

def verify_source(source,protocol):
    expected=protocol['source_sha256']
    for name in ('cmodel.py','experiments.py'):
        p=source/name
        if not p.is_file():raise FileNotFoundError(p)
        actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=expected[name]:raise ValueError(f'Hash distinto del protocolo: {name}')
    sys.path.insert(0,str(source.resolve()))
    from cmodel import connectivity_mask, ModelConfig, MODULES as source_modules
    if tuple(source_modules)!=('perception','memory','global_workspace','self_model','evaluation','action'):
        raise ValueError('Los módulos no coinciden')
    base=None
    for d in (8,12,16):
        ModelConfig(d=d)
        mask=connectivity_mask(d)
        if mask.shape!=(6*d,6*d):raise ValueError('Máscara con dimensiones incorrectas')
        blocks=np.array([[bool(mask[i*d,j*d]) for j in range(6)] for i in range(6)])
        if blocks.sum()!=21:raise ValueError('Número de bloques incorrecto')
        if base is not None and not np.array_equal(base,blocks):raise ValueError('Topología no constante')
        base=blocks
    if tuple(protocol['dimensions'])!=(8,12,16) or protocol['ntrain']!=300 or protocol['n_per_amplitude']!=60:
        raise ValueError('Dimensiones o tamaños de ensayo diferentes')
    for h,n in [('H1',2),('H4',8),('H5',7)]:
        if len(protocol['conditions'][h])!=n or len(protocol['seeds'][h])!=20:
            raise ValueError(f'Condiciones o semillas incompatibles: {h}')

def label(ax,x,y,s,size=8.5,color=INK,ha='left'):
    ax.text(x,y,s,fontsize=size,color=color,ha=ha,va='center',fontweight='normal',family='DejaVu Sans')

def rect(ax,x,y,w,h,fill=BLUE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.10,rounding_size=1.05',
                                linewidth=.8,edgecolor=CYAN,facecolor=fill))

def node(ax,x,y,w,h,lines,fill=BLUE,fs=8.5):
    rect(ax,x,y,w,h,fill)
    if len(lines)==1:label(ax,x+w/2,y+h/2,lines[0],fs,ha='center')
    elif len(lines)==2:
        label(ax,x+w/2,y+h*.35,lines[0],fs,ha='center')
        label(ax,x+w/2,y+h*.70,lines[1],fs,ha='center',color=MUTED)
    else:
        for i,s in enumerate(lines):label(ax,x+w/2,y+h*(.25+.25*i),s,fs if i==0 else fs-.2,ha='center',color=INK if i==0 else MUTED)

def arrow(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8,
                                 linewidth=.85,color=MUTED))

def draw(path):
    # At the intended 181-mm physical width, all principal labels use >=8 pt.
    width_mm,height_mm=181,118
    fig=plt.figure(figsize=(width_mm/25.4,height_mm/25.4),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,width_mm);ax.set_ylim(height_mm,0);ax.axis('off')
    label(ax,6,6.5,'Computational model and experimental design',10.5)
    label(ax,6,12.0,'Six-module recurrent architecture with fixed model family across dimensions',8.1,MUTED)
    # Panel a: main state and modules
    node(ax,6,17,52,13,['Recurrent state x(t)','6 modules × d units'],fs=8.5)
    node(ax,64,17,52,13,['Temporal dynamics','70 steps; stimulus t = 10–14'],fs=8.3)
    node(ax,122,17,53,13,['Structural dimensions','d = 8, 12, 16; D = 48, 72, 96'],fs=8.2)
    arrow(ax,58.5,23.5,63.5,23.5);arrow(ax,116.5,23.5,121.5,23.5)
    for i,s in enumerate(MODULES):
        x=6+(i%3)*33.5;y=34+(i//3)*9
        node(ax,x,y,31.5,7.3,[s],fill=BLUE if i==2 else '#F3FDFF',fs=8.0)
    node(ax,110,34,65,16.3,['Recurrent update','Coupling W; excitation/inhibition','Global-workspace gating'],fill=PALE,fs=8.2)
    arrow(ax,106.5,42.2,109.5,42.2)
    label(ax,90.5,54.4,'(a) Functional modules and recurrent dynamics',8.2,ha='center')
    # Panel b: interventions
    node(ax,6,60,52,18,['H1  |  M3 ablation','Baseline / M3 ablated','20 seeds; 2 conditions'],fill=GREEN,fs=8.5)
    node(ax,64,60,52,18,['H4  |  Excitatory gain','gₑ = 0.5, 0.75, 1, 1.25,','1.5, 3, 3.5, 4; 20 seeds'],fill=PINK,fs=8.2)
    node(ax,122,60,53,18,['H5  |  Recurrent pruning','Baseline / 30, 50, 70, 80,','90, 95%; 20 seeds'],fill=BLUE,fs=8.2)
    label(ax,90.5,82.2,'(b) Interventions repeated at each modular dimension',8.2,ha='center')
    # Panel c: pipeline
    names=[['Patterns','4 classes'],['Training','300 trials'],['Evaluation','10 amplitudes × 60'],['Readout','Ridge; module M6'],['Outputs','c₁…c₅, C, accuracy']]
    x_positions=[6,40.5,75,109.5,144]
    for i,(x,lines) in enumerate(zip(x_positions,names)):
        node(ax,x,88,31,16,lines,fill=PALE,fs=8.1)
        if i<4:arrow(ax,x+31.3,96,x_positions[i+1]-.3,96)
    label(ax,90.5,110.4,'(c) Simulation and evaluation per condition',8.2,ha='center')
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,format='svg',facecolor='white')
    plt.close(fig)
    raw=path.read_text(encoding='utf-8')
    match=re.search(r'<svg\b[^>]*\bwidth="([0-9.]+)pt"[^>]*\bheight="([0-9.]+)pt"',raw)
    if not match:raise RuntimeError('No se encontraron las dimensiones SVG')
    raw=raw.replace(f'width="{match.group(1)}pt"',f'width="{width_mm}mm"',1)
    raw=raw.replace(f'height="{match.group(2)}pt"',f'height="{height_mm}mm"',1)
    path.write_text(raw,encoding='utf-8')
    assert f'width="{width_mm}mm"' in raw and f'height="{height_mm}mm"' in raw
    print(f'SVG guardado: {path}\nTamaño físico: {width_mm} × {height_mm} mm')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='Carpeta de salida')
    a=p.parse_args()
    protocol=json.loads(a.protocol.read_text(encoding='utf-8'))
    verify_source(a.source_dir,protocol)
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','font.weight':'normal'})
    draw(a.out/'H8_FigA_Full_Computational_Model.svg')
    print('Auditoría de fuentes y protocolo: SUPERADA. No se calcularon resultados ni inferencias.')
if __name__=='__main__':main()
