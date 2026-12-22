#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7-F01: vista previa a tamaño IEEE Access (7.16 pulgadas).
No lee resultados, no ejecuta simulaciones y guarda exclusivamente SVG.
"""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import font_manager

C = {'cyan':'#00CFF3','pink':'#F000C9','blue':'#187CFF',
     'orange':'#FF7A00','green':'#52E900','yellow':'#FFD000',
     'violet':'#9C5DFF'}
INK='#141414'; GRAY='#888888'

def font_choice():
    installed={f.name for f in font_manager.fontManager.ttflist}
    for name in ('Times New Roman','Nimbus Roman','Liberation Serif'):
        if name in installed: return name
    raise RuntimeError('No hay fuente serif compatible. Comprueba Times New Roman en macOS.')

def txt(ax,x,y,s,size=8,bold=False,ha='center'):
    return ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=INK,
                   weight='bold' if bold else 'normal',zorder=6)

def rect(ax,x,y,w,h,color='none',lw=.65):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=color,edgecolor=INK,lw=lw,zorder=3))

def seg(ax,x1,y1,x2,y2,color=GRAY,lw=.7):
    ax.plot([x1,x2],[y1,y2],color=color,lw=lw,zorder=2)

def arr(ax,x1,y1,x2,y2,color=INK):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',
                                mutation_scale=8,lw=.95,color=color,
                                shrinkA=0,shrinkB=0,zorder=5))

def table(ax,x,y,width,heading,rows,split=.58):
    seg(ax,x,y,x+width,y,INK,.65)
    txt(ax,x+4,y-11,heading[0],7.6,True,'left')
    txt(ax,x+width*split,y-11,heading[1],7.6,True,'left')
    seg(ax,x,y-19,x+width,y-19,INK,.6)
    for j,(a,b) in enumerate(rows):
        yy=y-30-j*17
        txt(ax,x+4,yy,a,7.4,False,'left')
        txt(ax,x+width*split,yy,b,7.4,False,'left')
    seg(ax,x,y-19-17*len(rows),x+width,y-19-17*len(rows),INK,.65)

def main(output_path):
    with plt.rc_context({'font.family':font_choice(),'mathtext.fontset':'stix',
                         'figure.facecolor':'none','axes.facecolor':'none',
                         'svg.fonttype':'none'}):
        fig=plt.figure(figsize=(7.16,4.45),facecolor='none')
        ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,716); ax.set_ylim(0,445)
        ax.axis('off');fig.patch.set_alpha(0);ax.patch.set_alpha(0)
        # No hay titulo general dentro de la imagen.
        txt(ax,181,420,'Computational architecture',9.2)
        txt(ax,537,420,'Independent sensitivity experiments',9.2)
        seg(ax,17,405,345,405,'#AAAAAA');seg(ax,373,405,700,405,'#AAAAAA')
        seg(ax,358,397,358,32,'#BBBBBB',.6)
        table(ax,35,391,290,('Model layer','Elements'),
              [('Dynamic modules','6'),('Index components','5'),('Output','C')],.63)
        table(ax,392,391,290,('Sensitivity design','Configurations'),
              [('Weights × integration','501 × 7 = 3,507'),
               ('Aggregation × integration','7 × 7 = 49'),('H1–H5 criteria','5')],.64)
        txt(ax,180,293,'Six dynamic modules',8.4,True)
        module_labels=['Perception','Memory','Global\nworkspace','Self-model','Evaluation','Action']
        module_colors=['cyan','blue','green','pink','orange','yellow']
        for i,(label,key) in enumerate(zip(module_labels,module_colors)):
            col=i%3;row=i//3;x=31+col*104;y=249-row*34
            rect(ax,x,y,96,28,C[key]);txt(ax,x+48,y+14,label,7.4,True)
        # Contorno cerrado, una salida del conjunto; ninguna linea suspendida.
        rect(ax,26,209,312,73,'none',.65)
        arr(ax,182,209,182,192)
        rect(ax,107,167,150,25);txt(ax,182,179.5,r'Simulated state  $x(t)$',8,True)
        txt(ax,181,151,'Five computed index components',8,True)
        arr(ax,182,167,182,140,C['pink'])
        seg(ax,55,140,307,140,C['pink'],.9)
        for i,key in enumerate(['cyan','pink','blue','orange','green']):
            x=30+i*63; center=x+27
            arr(ax,center,140,center,131,C['pink'])
            rect(ax,x,105,54,26,C[key]);txt(ax,center,118,rf'$c_{{{i+1}}}$',9,True)
            seg(ax,center,105,center,97,C[key],.8)
        seg(ax,57,97,309,97,GRAY,.7)
        arr(ax,182,97,182,89)
        rect(ax,103,66,158,23);txt(ax,182,77.5,r'Aggregation of $c_1$–$c_5$',8,True)
        arr(ax,182,66,182,56)
        rect(ax,126,32,112,24,C['yellow']);txt(ax,182,44,'Index C',8.8,True)
        # Panel derecho: dos mallas independientes.
        txt(ax,537,306,'Two separate parameter grids',8.4,True)
        rect(ax,433,263,208,27)
        txt(ax,537,276.5,r'501 weight vectors  $\lambda_1,\ldots,\lambda_5$',8.2,True)
        for i,key in enumerate(['cyan','pink','blue','orange','green']):
            rect(ax,493+i*22,244,17,11,C[key],.55)
        arr(ax,537,241,537,224,C['green'])
        txt(ax,537,213,r'6 values of $\phi_0$ + ratio',8.1,True)
        for i,key in enumerate(['cyan','blue','pink','orange','green','yellow','violet']):
            rect(ax,456+i*24,187,19,15,C[key],.55)
        arr(ax,537,184,537,169,C['green'])
        rect(ax,474,144,126,25);txt(ax,537,156.5,'3,507 configurations',8.1,True)
        seg(ax,393,134,680,134,'#AAAAAA',.65)
        txt(ax,537,122,'Separate aggregation grid',8.2,True)
        for i,key in enumerate(['cyan','pink','blue','orange','green','yellow','violet']):
            x=453+i*24;rect(ax,x,98,19,15,C[key],.55);txt(ax,x+9.5,105.5,str(i+1),7.6,True)
        txt(ax,537,88,'7 aggregations × 7 integrations',7.7)
        arr(ax,537,78,537,66,C['orange'])
        rect(ax,488,43,98,23);txt(ax,537,54.5,'49 configurations',8,True)
        arr(ax,537,43,537,34,C['orange'])
        txt(ax,537,24,'Evaluate H1–H5 robustness',7.9,True)
        txt(ax,182,12,'(a)',8)
        txt(ax,537,12,'(b)',8)
        # Exportacion SVG unica: dimensiones 7.16 x 4.45 pulgadas, fondo transparente.
        output_path = Path(output_path)
        if output_path.parent.name != 'Resultados_Python':
            raise ValueError('Destino prohibido: el SVG debe estar en Resultados_Python')
        if output_path.suffix.lower() != '.svg':
            raise ValueError('La salida debe ser exclusivamente un archivo .svg')
        if not output_path.parent.is_dir():
            raise FileNotFoundError('La carpeta de destino debe existir: ' + str(output_path.parent))
        if output_path.exists():
            raise FileExistsError('No se sobrescribe un SVG existente: ' + str(output_path))
        fig.savefig(output_path, format='svg', transparent=True,
                    facecolor='none', edgecolor='none')
        plt.close(fig)
        print('SVG creado:', output_path.resolve())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Exportar H7-F01 solo en SVG.')
    destino = (Path.home() / 'Downloads' / 'Proyecto_IEEE_Final' / '04_Respaldos'
               / 'Proyecto_IEEE' / '02_Data' / 'H7' / 'Resultados_Python'
               / 'H7_F01_modelo_computacional.svg')
    parser.add_argument('--salida', default=str(destino),
                        help='Ruta del SVG dentro de Resultados_Python (carpeta existente).')
    args = parser.parse_args()
    main(args.salida)
