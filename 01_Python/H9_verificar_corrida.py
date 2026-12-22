#!/usr/bin/env python3
"""Verificación de solo lectura de una corrida H9 terminada. No modifica archivos."""
import argparse,csv,hashlib,json,math
from pathlib import Path
CONDITIONS=('baseline','gi_1.5','gi_2','gi_3','gi_4','ge_0.8_gi_2','ge_0.6_gi_3','coupling_0.7','coupling_0.5','coupling_0.3')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def read_csv(p):
 with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def close(a,b,tol=1e-12):return math.isclose(float(a),float(b),rel_tol=0,abs_tol=tol)
def verify(root):
 m=json.loads((root/'run_metadata.json').read_text())
 if m.get('status')!='COMPLETA':raise ValueError('Estado no COMPLETA')
 mode=m['mode'];seeds=[100] if mode=='preflight' else list(range(100,120))
 if mode not in ('preflight','full'):raise ValueError('Modo desconocido')
 names=[c['name'] for c in m['conditions']]
 if mode=='full' and names!=list(CONDITIONS):raise ValueError('Condiciones FULL incorrectas')
 if len(set(names))!=len(names):raise ValueError('Condiciones duplicadas')
 files=('experiment_results.csv','amplitude_results.csv','matrix_hashes.csv')
 for name in files:
  if sha(root/name)!=m['output_sha256'][name]:raise ValueError('Hash de salida incorrecto: '+name)
 main,amp,mats=(read_csv(root/name) for name in files)
 keys={(int(r['seed']),r['condition']) for r in main}
 expected={(s,c) for s in seeds for c in names}
 if len(main)!=len(expected) or keys!=expected:raise ValueError('Filas principales faltantes/duplicadas')
 if len(mats)!=len(expected) or {(int(r['seed']),r['condition']) for r in mats}!=expected:raise ValueError('Matrices faltantes/duplicadas')
 if len(amp)!=len(expected)*10:raise ValueError('Cantidad de amplitudes incorrecta')
 ampkeys={(int(r['seed']),r['condition'],round(float(r['amplitude']),12)) for r in amp}
 if len(ampkeys)!=len(amp):raise ValueError('Amplitudes duplicadas')
 for row in main:
  if any(not math.isfinite(float(row[k])) for k in ('C','pci','c1','c2','c3','c4','c5','accuracy','ignition')):raise ValueError('Métrica no finita')
  if not close(row['C'],sum(float(row['c'+str(i)]) for i in range(1,6))/5,1e-10):raise ValueError('Componentes C')
  sub=sorted((a for a in amp if int(a['seed'])==int(row['seed']) and a['condition']==row['condition']),key=lambda a:float(a['amplitude']))
  if len(sub)!=10 or any(not close(a['amplitude'],j/9) for j,a in enumerate(sub)):raise ValueError('Amplitudes inválidas')
  if not close(row['accuracy'],sum(float(a['accuracy']) for a in sub[-3:])/3):raise ValueError('Exactitud inválida')
  if not close(row['ignition'],sum(float(a['ignition']) for a in sub)/10):raise ValueError('Ignición inválida')
 cp=root/'checkpoints';manifest_file=cp/'checkpoint_sha256.json'
 if not manifest_file.is_file():raise ValueError('Falta manifiesto de checkpoints (requiere v3)')
 ch=json.loads(manifest_file.read_text())
 if set(ch)!={f'seed_{s}.json' for s in seeds}:raise ValueError('Checkpoints incompletos')
 if m.get('checkpoint_manifest_sha256')!=sha(manifest_file):raise ValueError('Manifiesto modificado')
 for seed in seeds:
  name=f'seed_{seed}.json';p=cp/name
  if sha(p)!=ch[name]:raise ValueError('Checkpoint alterado '+name)
  pack=json.loads(p.read_text())
  if pack.get('seed')!=seed:raise ValueError('Semilla incorrecta')
  for category, csvrows in [('main',main),('amplitude',amp),('matrices',mats)]:
   part=[r for r in csvrows if int(r['seed'])==seed]
   if len(pack[category])!=len(part):raise ValueError('Filas checkpoint inconsistentes')
   for a,b in zip(pack[category],part):
    if set(a)!=set(b):raise ValueError('Columnas checkpoint diferentes')
    for k,v in a.items():
     if isinstance(v,(int,float)) and not isinstance(v,bool):
      if not close(v,b[k],1e-11):raise ValueError('Valor checkpoint alterado')
     elif str(v)!=b[k]:raise ValueError('Texto checkpoint diferente')
 print('PASS: auditoría de solo lectura,',len(main),'filas principales y',len(amp),'amplitudes')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('carpeta');a=p.parse_args();verify(Path(a.carpeta).resolve())
