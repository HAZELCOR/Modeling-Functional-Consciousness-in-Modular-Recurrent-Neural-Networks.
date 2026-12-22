#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H6: figura integrada aprobada, fondo blanco, acentos neon.
Ejecutar en 01_Python. Por defecto muestra la figura sin exportar nada.
Solo --guardar autoriza la exportación SVG y PDF; --png añade PNG a 600 dpi.
No entrena ni modifica datos originales. SVG vectorial con texto en contornos.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path as MPath
from cmodel import connectivity_mask

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = ROOT / '02_Data/H6/Confirmatorio/H6_confirmatorio_protocolo.json'
OUT = ROOT / '02_Data/H6/Resultados_Python'
NAME = 'H6_01_Modelo_Computacional_IEEE'
COL = ['#00D9FF','#3065FF','#FF1493','#A855F7','#FF9100','#00DE72']
INK, MUTED = '#111827','#344054'
CYAN, GREEN, PURPLE = '#008FBB','#009B5C','#8A20E8'
W, H = 800, 785
WIDTH_MM, HEIGHT_MM = 181, 181*H/W

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate():
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    expected={'architectures':['rnn','rnn_refinada'],'d':8,'reader':'final',
              'n_steps':70,'seeds':list(range(700,720)),
              'training_steps':3000,'initialization_offsets':[10000,20000,30000]}
    for k,v in expected.items():
        if p.get(k)!=v: raise RuntimeError(f'Protocolo incompatible: {k}')
    for name,digest in p['source_hashes'].items():
        if sha(HERE/name)!=digest: raise RuntimeError(f'Fuente distinta: {name}')
    if sha(HERE/'h6_experimento_confirmatorio.py')!=p['script_sha256']:
        raise RuntimeError('Script confirmatorio distinto del protocolo')
    mask=connectivity_mask(8).reshape(6,8,6,8)
    blocks=mask.any(axis=(1,3)); expected=np.eye(6,dtype=bool)
    expected[2,:]=True;expected[:,2]=True;expected[3,:]=True;expected[1,0]=True
    if not np.array_equal(blocks,expected) or not np.array_equal(mask, np.broadcast_to(expected[:,None,:,None],mask.shape)) or mask.sum()!=1344:
        raise RuntimeError('Topologia incompatible')
    return blocks

def choose_font(names):
    available={f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in available),None)

def figure(blocks, sans, serif):
    fig=plt.figure(figsize=(WIDTH_MM/25.4,HEIGHT_MM/25.4),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(H,0),aspect='equal');ax.axis('off')
    def txt(x,y,s,size=8,color=INK,align='left',bold=False,family=None):
        return ax.text(x,y,s,fontsize=size,fontfamily=family or sans,fontweight='bold' if bold else 'normal',color=color,ha=align,va='center',zorder=8)
    def rect(x,y,w,h,edge,fill='white',lw=1.1,r=5,z=3):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',edgecolor=edge,facecolor=fill,linewidth=lw,zorder=z))
    def line(points,color=MUTED,lw=.8,ls='-',z=1):
        ax.plot(*zip(*points),color=color,lw=lw,ls=ls,zorder=z,solid_capstyle='round')
    def arrow(points,color=MUTED,ls='-',lw=1.15,curve=False,z=2):
        codes=[MPath.MOVETO]+([MPath.CURVE3]*2 if curve else [MPath.LINETO]*(len(points)-1))
        ax.add_patch(FancyArrowPatch(path=MPath(points,codes),arrowstyle='-|>',mutation_scale=7,color=color,linewidth=lw,linestyle=ls,zorder=z))
    def panel_label(y,s): txt(400,y,s,8,align='center',family=serif)
    # (a) topology. The complete block mask is the authoritative edge map.
    txt(18,23,'Six-module recurrent architecture',10)
    txt(18,43,'Activity-gated communication · 48 state variables',8,color=MUTED)
    rect(18,60,138,34,CYAN,'#F1FCFF',.9)
    txt(87,77,r'Stimulus $u(t)\in\mathbb{R}^{8}$',8,align='center')
    arrow([(87,94),(87,122)],CYAN)
    gated=(0,(4,2.5)); dotted=(0,(1,2.5))
    arrow([(156,155),(196,152),(225,206)],CYAN,gated,curve=True)
    arrow([(225,222),(190,173),(156,174)],GREEN,curve=True)
    arrow([(156,300),(198,299),(225,250)],CYAN,gated,curve=True)
    arrow([(225,237),(192,280),(156,282)],GREEN,curve=True)
    for y in (96,218,333):
        arrow([(375,213),(394,y+15),(427,y+15)],GREEN,curve=True)
        arrow([(427,y+30),(402,y+49),(375,242)],CYAN,gated,curve=True)
    arrow([(87,190),(87,264)])
    arrow([(156,139),(245,70),(427,86)],PURPLE,dotted,curve=True)
    arrow([(156,318),(194,318),(194,388),(405,388),(405,76),(427,76)],PURPLE,dotted)
    arrow([(565,243),(579,243),(579,119),(565,119)],PURPLE,dotted)
    arrow([(565,359),(592,359),(592,100),(565,100)],PURPLE,dotted)
    nodes=[(18,122,138,68,'M1','Perception'),(18,264,138,68,'M2','Memory'),
           (225,193,150,76,'M3','Global workspace'),(427,70,138,68,'M4','Self-model'),
           (427,192,138,68,'M5','Valuation'),(427,307,138,68,'M6','Action')]
    for i,(x,y,w,h,mid,label) in enumerate(nodes):
        rect(x,y,w,h,COL[i],'white',2.2 if i==2 else 1.25)
        rect(x+1,y+1,w-2,23,COL[i],COL[i],0,4,z=4)
        txt(x+10,y+12,mid,9,bold=True)
        # Self recurrence symbol; M3 self recurrence is gated too.
        # Use a vector loop instead of a glyph with platform-dependent coverage.
        cx,cy=x+w-15,y+12
        ax.add_patch(FancyArrowPatch((cx-4,cy-3),(cx+3,cy-3),connectionstyle='arc3,rad=-1.8',arrowstyle='-|>',mutation_scale=5,color=INK,linewidth=.8,zorder=8))
        txt(x+w/2,y+41,label,8.5,align='center',bold=True)
        txt(x+w/2,y+57,'Bistable · d = 8' if i in (1,2) else 'tanh · d = 8',8,color=MUTED,align='center')
    rect(225,131,150,47,CYAN,'#E9FBFF',.9)
    txt(300,143,'Ignition gate',8,align='center')
    txt(300,162,r'$\gamma_j(t)=\sigma[\beta(a_j-\theta)]$',8,align='center')
    # Annotation connector, not an additional connection between states.
    line([(300,178),(300,193)],CYAN,.9,gated,z=4)
    arrow([(496,375),(496,397)])
    txt(496,414,'Four-class readout',8.5,align='center')
    txt(698,74,'Connectivity mask',9,align='center')
    for i in range(6):
        txt(646+i*22,98,str(i+1),8,align='center')
        txt(625,116+i*22,str(i+1),8,align='center')
        for j in range(6):
            c='#F2F4F7' if not blocks[i,j] else ('#667085' if i==j else COL[0] if i==2 else COL[5] if j==2 else COL[3] if i==3 else COL[1])
            ax.add_patch(Rectangle((635+j*22,106+i*22),20,20,facecolor=c,edgecolor='white',lw=.4,zorder=3))
            if i==j==2: ax.add_patch(Rectangle((635+j*22,106+i*22),20,20,facecolor='none',edgecolor=CYAN,lw=1.2,zorder=4))
    for y,s in [(249,'21 directed blocks'),(267,'1,344 allowed weights'),(287,'Rows: destination'),(305,'Columns: source')]: txt(698,y,s,8,color=MUTED,align='center')
    for y,c,s,ls in [(329,CYAN,'Gated input',gated),(349,GREEN,'Global broadcast','-'),(369,PURPLE,'Self-model input',dotted),(389,MUTED,'M1 to M2','-')]:
        line([(620,y),(643,y)],c,1.2,ls);txt(652,y,s,8)
    txt(18,414,'Self-loops: recurrence (M3 gated)',8,color=MUTED)
    panel_label(437,'(a)')
    line([(18,450),(782,450)],'#E1E5EB',.6)
    # (b) no bold headings; approved original/refined comparison.
    txt(18,475,'Gradient-trained recurrent variants',10)
    rect(18,491,370,96,CYAN,'#F1FCFF',1.1)
    rect(412,491,370,96,COL[3],'#FAF5FF',1.1)
    txt(33,515,'Original RNN',9,color='#006D91')
    txt(33,541,r'$z_i=(1-\alpha)x_i+\alpha\varphi_i(I_i)$',10)
    txt(33,569,r'$x_i(t+1)=z_i$',9)
    txt(427,515,'Refined RNN',9,color='#7020BA')
    txt(427,541,r'$x_i(t+1)=z_i+0.05\tanh(A_2\tanh(A_1z_i))$',9)
    txt(427,569,'Shared local residual transformation',8,color=MUTED)
    panel_label(607,'(b)')
    line([(18,619),(782,619)],'#E1E5EB',.6)
    # (c) functional components, not additional neural modules.
    txt(18,642,'Functional measurement',10)
    for i,(label,c) in enumerate(zip(['Integration','Ignition','Self-model','E/I balance','Coherence'],[COL[0],COL[2],COL[3],COL[4],COL[5]])):
        x=18+i*115
        rect(x,659,106,56,c,'white',1.1,4)
        rect(x+1,660,104,23,c,c,0,3,z=4)
        txt(x+53,671,rf'$c_{i+1}$',10,align='center')
        txt(x+53,701,label,8,align='center')
        line([(x+53,715),(x+53,730)],'#667085',.7)
    arrow([(71,730),(607,730),(607,687),(621,687)],MUTED,lw=.9)
    rect(621,650,161,115,'#E60091','#FFF4FA',1.3,4)
    txt(701.5,662,'Functional index',8,align='center')
    txt(701.5,693,r'$C=\frac{1}{5}\sum_{i=1}^{5} c_i$',10,align='center')
    txt(701.5,741,r'$C_g=(\prod_{i=1}^{5}c_i)^{1/5}$',9,align='center')
    txt(18,750,r'$c_4$ is computed from the recurrent weights $W$ only.',8,color=MUTED)
    panel_label(776,'(c)')
    return fig

def preview(fig):
    """Vista previa SVG en memoria; no escribe imágenes ni crea carpetas."""
    buf = io.BytesIO()
    fig.savefig(buf, format='svg', facecolor='white', transparent=False,
                bbox_inches=None, pad_inches=0)
    svg = buf.getvalue()
    html = (b'<!doctype html><html lang="es"><meta charset="utf-8">'
            b'<title>H6 - Vista previa sin guardar</title>'
            b'<style>body{margin:0;background:#fff;color:#111;font:15px Arial,sans-serif}'
            b'header{padding:12px 20px;background:#f4f5f7;border-bottom:1px solid #ddd}'
            b'main{margin:12px auto;width: min(95vw, 1000px)}'
            b'img{width:100%;height:auto;display:block}</style>'
            b'<header>H6 | Vista previa. No se han guardado archivos de imagen. '
            b'Para cerrar, usa Ctrl+C en la terminal.</header>'
            b'<main><img src="/figura.svg" alt="H6 computational architecture"></main></html>')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/':
                payload, mime = html, 'text/html; charset=utf-8'
            elif self.path == '/figura.svg':
                payload, mime = svg, 'image/svg+xml'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print('VISTA PREVIA: abre esta dirección en tu navegador:', url, flush=True)
        print('No se guardaron imágenes. Pulsa Ctrl+C al terminar de revisar.', flush=True)
        try:
            webbrowser.open(url)
        except Exception:
            pass
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('Vista previa cerrada. No se guardaron imágenes.')


def export(fig, sans, serif, png):
    if not OUT.is_dir():
        raise FileNotFoundError(f'No existe la carpeta prevista: {OUT}')
    targets = [OUT / f'{NAME}.{ext}' for ext in ['svg', 'pdf'] + (['png'] if png else [])]
    meta = OUT / f'{NAME}_metadata.json'
    if any(p.exists() for p in targets + [meta]):
        raise FileExistsError('Ya existen archivos de esta figura. No se sobrescribirá nada.')
    # Renderizar todo antes de escribir; evitar resultados parciales si falla el dibujo.
    payloads = {}
    for p in targets:
        buf = io.BytesIO()
        fig.savefig(buf, format=p.suffix[1:], dpi=600, facecolor='white',
                    transparent=False, bbox_inches=None, pad_inches=0)
        payloads[p] = buf.getvalue()
    data = {'created_utc': datetime.now(timezone.utc).isoformat(),
            'protocol_sha256': sha(PROTOCOL), 'script_sha256': sha(Path(__file__)),
            'width_mm': WIDTH_MM, 'height_mm': HEIGHT_MM, 'font': sans,
            'panel_label_font': serif, 'panel_label_pt': 8, 'background': '#FFFFFF',
            'headings_weight': 'normal', 'palette': COL, 'training_steps_executed': 0,
            'files': {p.name: hashlib.sha256(b).hexdigest() for p,b in payloads.items()}}
    payloads[meta] = (json.dumps(data, indent=2, ensure_ascii=False)+'\n').encode('utf-8')
    created = []
    try:
        for p, b in payloads.items():
            with p.open('xb') as f:
                created.append(p)
                f.write(b)
    except BaseException:
        # Solo retirar archivos recién creados por este proceso.
        for p in created:
            p.unlink(missing_ok=True)
        raise
    for p in payloads:
        print('Guardado:', p)
    print('FIGURA GENERADA:', OUT)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--guardar', action='store_true', help='Exporta SVG y PDF explícitamente')
    mode.add_argument('--verificar', action='store_true', help='Comprueba fuentes, topología y dibujo en memoria, sin guardar')
    ap.add_argument('--png', action='store_true', help='Añade PNG de 600 dpi (requiere --guardar)')
    args=ap.parse_args()
    if args.png and not args.guardar:
        ap.error('--png requiere --guardar')
    blocks=validate()
    sans=choose_font(['Arial','Helvetica','Cambria'])
    serif=choose_font(['Times New Roman'])
    if not sans or not serif:
        raise RuntimeError('Se requiere Arial/Helvetica/Cambria y Times New Roman instaladas. Actívalas en Catálogo Tipográfico de macOS.')
    plt.rcParams.update({'font.family':sans,'font.size':9,'svg.fonttype':'path','pdf.fonttype':42,'mathtext.fontset':'stix','savefig.facecolor':'white','savefig.transparent':False})
    fig=figure(blocks,sans,serif)
    try:
        if args.verificar:
            fig.canvas.draw()
            print('VERIFICACIÓN SATISFACTORIA. No se guardaron figuras.')
        elif args.guardar:
            export(fig, sans, serif, args.png)
        else:
            preview(fig)
    finally:
        plt.close(fig)

if __name__=='__main__':main()
