#!/usr/bin/env python3
"""Figuras H9 SOLO tras corrida full v3 verificada y análisis R completo.
Uso: python3 H9_figuras_despues_de_cierre.py CARPETA_FULL CARPETA_RESULTADOS_R CARPETA_SALIDA_NUEVA
No altera datos originales ni crea figuras con preflight.
"""
import argparse,csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from H9_verificar_corrida import verify
CONDITIONS=['gi_1.5','gi_2','gi_3','gi_4','ge_0.8_gi_2','ge_0.6_gi_3','coupling_0.7','coupling_0.5','coupling_0.3']
def read(p):
 with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def main(full,r_dir,out):
 verify(full)
 import json
 meta=json.loads((full/'run_metadata.json').read_text())
 if meta.get('mode')!='full' or meta.get('ntrain')!=300 or meta.get('n_per_amplitude')!=60:
  raise RuntimeError('Figuras prohibidas: solo FULL 20 semillas, ntrain=300 y nper=60')
 contrasts=read(r_dir/'H9_18_contrastes.csv');decisions=read(r_dir/'H9_decision_conjunta.csv')
 if len(contrasts)!=18 or len(decisions)!=9:raise RuntimeError('R incompleto')
 if {(r['metric'],r['condition']) for r in contrasts}!={(m,c) for m in ('C','pci') for c in CONDITIONS}:
  raise RuntimeError('Contrastes de R incompatibles')
 if {r['condition'] for r in decisions}!=set(CONDITIONS):raise RuntimeError('Decisiones R incompletas')
 main_rows=read(full/'experiment_results.csv')
 if len(main_rows)!=200:raise RuntimeError('No son 200 resultados')
 by={(int(r['seed']),r['condition']):r for r in main_rows}
 for metric in ('C','pci'):
  deltas=np.array([[float(by[s,c][metric])-float(by[s,'baseline'][metric]) for s in range(100,120)] for c in CONDITIONS])
  for j,c in enumerate(CONDITIONS):
   r=next(x for x in contrasts if x['metric']==metric and x['condition']==c)
   if abs(deltas[j].mean()-float(r['mean_delta']))>1e-11:raise RuntimeError('Resultados R no conciliados con Python')
  fig,ax=plt.subplots(figsize=(10,5.5))
  ax.axhline(0,color='black',lw=.9)
  ax.boxplot(deltas.T,positions=np.arange(1,10),showfliers=True)
  ax.set_xticks(range(1,10),CONDITIONS,rotation=40,ha='right')
  ax.set_ylabel('Diferencia pareada frente a basal: '+metric)
  ax.set_title('H9 — '+metric+' (20 semillas; reproducción computacional)')
  fig.tight_layout()
  fig.savefig(out/f'H9_delta_{metric}.svg',format='svg',bbox_inches='tight')
  plt.close(fig)
 components=np.array([[np.mean([float(by[s,c]['c'+str(j)])-float(by[s,'baseline']['c'+str(j)]) for s in range(100,120)]) for j in range(1,6)] for c in CONDITIONS])
 fig,ax=plt.subplots(figsize=(10,5.8))
 im=ax.imshow(components,aspect='auto',cmap='coolwarm',vmin=-max(abs(components.min()),abs(components.max())),vmax=max(abs(components.min()),abs(components.max())))
 ax.set_xticks(range(5),['c1','c2','c3','c4','c5']);ax.set_yticks(range(9),CONDITIONS)
 ax.set_title('H9 — Cambios medios de los componentes de C frente a basal')
 fig.colorbar(im,ax=ax,label='Diferencia media pareada')
 fig.tight_layout();fig.savefig(out/'H9_componentes_C.svg',format='svg',bbox_inches='tight');plt.close(fig)
 print('Tres SVG generados después de verificar FULL y conciliar R')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('full');p.add_argument('resultados_r');p.add_argument('salida_nueva');a=p.parse_args()
 full=Path(a.full).resolve();rr=Path(a.resultados_r).resolve();out=Path(a.salida_nueva).resolve()
 if out.exists():raise SystemExit('La carpeta de figuras ya existe; no sobrescribir')
 if not (rr/'H9_18_contrastes.csv').is_file() or not (rr/'H9_decision_conjunta.csv').is_file():raise SystemExit('Falta análisis R completo')
 # Primero validar, después crear carpeta nueva.
 # La función de figuras requiere carpeta para guardar; evitar artefactos si falla conciliación: crear tras validar con una pasada temporal no es necesario para preflight.
 import json
 if json.loads((full/'run_metadata.json').read_text()).get('mode')!='full':raise SystemExit('No crear figuras con preflight')
 out.mkdir(parents=True,exist_ok=False)
 main(full,rr,out)
