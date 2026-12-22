"""H1 C2: esquema de tres paneles, 181 mm, SVG vectorial.

Ejecutar desde Proyecto_IEEE:
./.venv311/bin/python 01_Python/H1_C2_arquitectura_LIMPIO.py

La salida es una VISTA PREVIA independiente: H1_C2_vista_previa.svg.
No sobrescribe H1_C2_arquitectura.svg.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
from matplotlib import font_manager
from cmodel import ModelConfig, MODULES, connectivity_mask

cfg = ModelConfig(d=8)
A = connectivity_mask(cfg.d).reshape(6, cfg.d, 6, cfg.d).any(axis=(1,3))
assert A.shape == (6,6) and int(A.sum()) == 21 and int(np.trace(A)) == 6
assert tuple(MODULES) == ('perception','memory','global_workspace','self_model','evaluation','action')

if not any(f.name.lower() == 'times new roman' for f in font_manager.fontManager.ttflist):
    raise RuntimeError('Times New Roman no está disponible en este equipo.')
plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix',
                     'svg.fonttype':'none','axes.unicode_minus':False})
INK='#19283C'; MUTED='#607187'; LINE='#BBC6D3'
BLUE='#087DFF'; PURPLE='#8247E5'; PINK='#D81B73'; TEAL='#008E86'; GOLD='#A97000'

# El ancho físico es 181 mm; el alto se aumenta para conservar tamaño de letra.
fig = plt.figure(figsize=(181/25.4, 119/25.4), facecolor='white')
left   = fig.add_axes([.017,.168,.221,.748])
mid    = fig.add_axes([.258,.168,.463,.748])
right  = fig.add_axes([.742,.168,.241,.748])
footer = fig.add_axes([.017,.035,.966,.085])
for ax in (left,mid,right,footer):
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')

def box(ax, x,y,w,h,edge=LINE,face='#FFFFFF',lw=.85,r=.015,z=2):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0.002,rounding_size={r}',
                     transform=ax.transAxes,edgecolor=edge,facecolor=face,
                     linewidth=lw,zorder=z)
    ax.add_patch(p)

def txt(ax,x,y,s,size=7.5,c=INK,bold=False,ha='center'):
    return ax.text(x,y,s,ha=ha,va='center',transform=ax.transAxes,fontsize=size,
                   color=c,fontweight='bold' if bold else 'normal',zorder=8)

def arrow(ax,a,b,c=BLUE,lw=1.15,double=False):
    ax.add_patch(FancyArrowPatch(a,b,transform=ax.transAxes,
                arrowstyle='<->' if double else '-|>',mutation_scale=8.5,
                shrinkA=0,shrinkB=0,linewidth=lw,color=c,zorder=5))

def heading(ax,title):
    txt(ax,.5,.978,title,8.5,INK,True)
    box(ax,.012,.030,.976,.907,LINE,'#FCFDFE',.78,.015)

heading(left,'Stimulus preparation')
heading(mid,'Six-module recurrent architecture')
heading(right,'M3 integration mechanism')

# Preparación del estímulo: cuatro etapas claras y alineadas.
steps=[(.775,'Stimulus patterns',r'$P\in\{-1,+1\}^{4\times 8}$',BLUE,'#EAF3FF'),
       (.585,'Amplitude modulation',r'$aP_{\mathrm{label}}$',TEAL,'#EAF9F6'),
       (.395,'Temporal window',r'$10\leq t<15$',PURPLE,'#F3EEFF'),
       (.205,'Injection into M1','Pattern + input noise',BLUE,'#F4F8FF')]
for y,title,sub,col,bg in steps:
    box(left,.075,y,.85,.128,col,bg,1.0)
    txt(left,.5,y+.087,title,7.65,INK,True)
    txt(left,.5,y+.035,sub,7.25,col)
for y,col in [(.775,BLUE),(.585,TEAL),(.395,PURPLE)]:
    arrow(left,(.5,y-.005),(.5,y-.052),col)
txt(left,.5,.108,'External input to M1',6.9,MUTED)

# Arquitectura original: cuatro módulos a la izquierda y M3/M4 a la derecha.
# Las líneas indican enrutamiento agrupado; A determina qué conexiones existen.
def module(ax,x,y,w,h,title,subtitle,col,bg,fs=7.25):
    box(ax,x,y,w,h,col,bg,1.15,.02)
    txt(ax,x+w/2,y+h*.69,title,fs,INK,True)
    txt(ax,x+w/2,y+h*.29,subtitle,6.8,col)

left_nodes=[(0,.770,'M1 · Perception','Stimulus receiver',BLUE,'#EAF3FF'),
            (1,.584,'M2 · Memory','Bistable activation',PURPLE,'#F3EEFF'),
            (4,.398,'M5 · Evaluation','Recurrent module',TEAL,'#EAF9F6'),
            (5,.212,'M6 · Action','Decoder state',GOLD,'#FFF8EA')]
for idx,y,title,detail,col,bg in left_nodes:
    module(mid,.057,y,.320,.136,title,detail,col,bg,7.05)

module(mid,.518,.444,.265,.213,'M3 · Workspace','Gated + bistable',BLUE,'#DCEBFF',7.4)
module(mid,.829,.464,.145,.173,'M4','Self-model',PINK,'#FFF0F7',8.0)

# M1 -> M2 (el único bloque fuera de los acoplamientos con M3 o entradas a M4).
assert A[1,0]
arrow(mid,(.150,.770),(.150,.724),TEAL,1.1)

# Acoplamiento real bidireccional de M3 con los otros cinco módulos.
# Troncal que agrupa M1, M2, M5 y M6 y evita cruzar el texto de los módulos.
assert all(A[2,i] and A[i,2] for i in (0,1,3,4,5))
mid.plot([.442,.442],[.280,.838],color=BLUE,lw=1.0,
         transform=mid.transAxes,zorder=3)
for y in (.838,.652,.466,.280):
    mid.plot([.377,.442],[y,y],color=BLUE,lw=1.0,
             transform=mid.transAxes,zorder=3)
arrow(mid,(.445,.548),(.514,.548),BLUE,1.35,True)
arrow(mid,(.787,.548),(.824,.548),PINK,1.25,True)
txt(mid,.650,.709,'Bidirectional M3 coupling',6.75,BLUE,True)

# Entradas a M4 adicionales según conectividad real.
assert all(A[3,i] for i in (0,1,4,5))
box(mid,.512,.322,.437,.056,'#D5C9EC','#F7F3FF',.65,.010)
txt(mid,.730,.350,'M4 also receives M1, M2, M5, M6',6.45,PURPLE)
box(mid,.512,.231,.437,.054,LINE,'#F4F7FB',.65,.010)
txt(mid,.730,.258,'6 recurrent / 21 connectivity blocks',6.5,INK)
txt(mid,.510,.114,'Shared routing is schematic; updates are simultaneous',6.45,MUTED)

# Línea de entrada entre paneles (fuera de las cajas internas).
fig.add_artist(ConnectionPatch(xyA=(.925,.268),xyB=(.057,.838),
    coordsA='axes fraction',coordsB='axes fraction',axesA=left,axesB=mid,
    arrowstyle='-|>',mutation_scale=9,color=BLUE,lw=1.35,zorder=6))

# Mecanismo original de cinco fases, fórmulas sin desbordes laterales.
ops=[(.775,'Module activity',r'$a_j=\|x_j\|/\sqrt{d}$',PURPLE,'#F3EEFF'),
     (.615,'Activity-dependent gate',r'$\gamma_j=\sigma[\beta(a_j-\theta_{\rm eff})]$',BLUE,'#EAF3FF'),
     (.455,'Gated weighted sum',r'$s_3=\sum_j\gamma_j x_j\widetilde W_{3j}^{T}$',TEAL,'#EAF9F6'),
     (.295,'Bistable activation',r'$f_b(s_3)$',PURPLE,'#F3EEFF'),
     (.135,'Leaky state update',r'$x_3^{t+1}=(1-\alpha)x_3^t+\alpha f_b(s_3)+\epsilon_t$',PINK,'#FFF0F7')]
for y,title,formula,col,bg in ops:
    box(right,.054,y,.892,.122,col,bg,1.0)
    txt(right,.5,y+.082,title,7.15,INK,True)
    txt(right,.5,y+.033,formula,6.8 if y>.2 else 6.3,col)
for y,col in ((.775,PURPLE),(.615,BLUE),(.455,TEAL),(.295,PURPLE)):
    arrow(right,(.5,y-.004),(.5,y-.048),col,1.0)

box(footer,.008,.04,.984,.92,LINE,'#F6F8FB',.78,.012)
txt(footer,.5,.69,r'$x_{t+1}=(1-\alpha)x_t+\alpha f(I_t)+\epsilon_t$',8.1,INK)
txt(footer,.5,.27,'H1: disconnect M3 and clamp its state to zero   |   d = 8   |   70 time steps',7.2,MUTED)

out = Path(__file__).resolve().parent.parent/'03_Figuras'/'H1'/'H1_C2_vista_previa.svg'
out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out,format='svg',facecolor='white',bbox_inches=None,pad_inches=0)
print('VISTA PREVIA:',out.resolve())
print('DIMENSIONES: 181 × 119 mm')
print('BLOQUES:',int(A.sum()))
plt.show()
