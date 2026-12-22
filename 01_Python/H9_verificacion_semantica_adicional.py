#!/usr/bin/env python3
"""Auditoría adicional SOLO LECTURA para salidas H9 v3.
Complementa, no reemplaza, H9_verificar_corrida.py. No autoriza full por sí sola.
"""
import argparse,csv,hashlib,json,math,re
from pathlib import Path
EXPECTED_SHA={
 'cmodel.py':'46df398e2424b118fab10948752ddda3b6098f1041bba81c9f00a8388a331042',
 'pci.py':'6a24d99c86df88fadb8b566b110235fde005c958bd7244ac00cc053db94562f3',
 'experiments.py':'df5d684c01412d00db4939966834a9c987cfccab8d880667ef39ba466b335591'}
CONDS=[('baseline',1,1,1),('gi_1.5',1,1.5,1),('gi_2',1,2,1),('gi_3',1,3,1),('gi_4',1,4,1),('ge_0.8_gi_2',.8,2,1),('ge_0.6_gi_3',.6,3,1),('coupling_0.7',1,1,.7),('coupling_0.5',1,1,.5),('coupling_0.3',1,1,.3)]
COLUMNS=['seed','condition','d','ntrain','n_per_amplitude','g_e','g_i','coupling','phi','c1','c1_ratio','c2','c3','c4','c5','C','Cg','pci','accuracy','ignition']
AMP=['seed','condition','d','amplitude','accuracy','ignition']
MATS=['seed','condition','W_original_sha256','W_efectiva_sha256']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def require(ok,msg):
 if not ok:raise ValueError(msg)
def near(a,b,tol=1e-12):
 a,b=float(a),float(b)
 return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,abs_tol=tol,rel_tol=0)
def rows(path,cols):
 with path.open(encoding='utf-8',newline='') as f:
  r=csv.DictReader(f)
  require(r.fieldnames==cols,f'Columnas incorrectas: {path.name}')
  out=list(r)
  require(all(None not in row and None not in row.values() for row in out),f'CSV irregular: {path.name}')
  return out
def verify(root):
 m=json.loads((root/'run_metadata.json').read_text(encoding='utf-8'))
 require(m.get('status')=='COMPLETA','Estado incorrecto')
 mode=m.get('mode');require(mode in ('preflight','full'),'Modo desconocido')
 require(m.get('source_sha256')==EXPECTED_SHA,'Huella de fuentes no coincide con referencia original')
 require(re.fullmatch('[a-f0-9]{64}',str(m.get('runner_sha256',''))) is not None,'Hash del ejecutor mal formado')
 require(m.get('historical_raw_data_available') is False and m.get('historical_table_reconstructed') is False and m.get('not_an_independent_confirmation') is True,'Procedencia histórica incorrecta')
 require(m.get('pci_repeats')==40 and m.get('n_amplitudes')==10,'PCI o amplitudes incorrectos')
 require(near(m.get('pci_threshold_z'),2) and near(m.get('pci_amplitude'),1),'PCI configuración incorrecta')
 require(m.get('reader_training')=='retrained_per_condition (experiments.train_reader)','Lector incorrecto')
 require(m.get('c3_decoder')=='condition_specific Ridge in cmodel.index_components','Decodificador incorrecto')
 cfg=m.get('model_config',{})
 require(cfg.get('d')==8 and cfg.get('n_steps')==70,'Configuración dinámica incorrecta')
 require(all(isinstance(m.get(k),str) and m[k] for k in ('python','numpy','scipy','scikit_learn')),'Versiones ausentes')
 expected_seeds=[100] if mode=='preflight' else list(range(100,120))
 require(m.get('seeds')==expected_seeds and m.get('completed_seeds')==len(expected_seeds),'Semillas no coinciden')
 require(m.get('ntrain')==(12 if mode=='preflight' else 300),'ntrain contradictorio')
 require(m.get('n_per_amplitude')==(3 if mode=='preflight' else 60),'n_per_amplitude contradictorio')
 require(m.get('purpose')==('technical_preflight' if mode=='preflight' else 'historical_protocol_computational_reproduction'),'Propósito incompatible')
 if mode=='full':
  require(re.fullmatch('[a-f0-9]{64}',str(m.get('protocol_sha256',''))) is not None,'Falta huella de protocolo')
  require(re.fullmatch('[a-f0-9]{64}',str(m.get('audit_report_sha256',''))) is not None,'Falta huella de auditoría instrumental')
 else:
  require(m.get('protocol_sha256') is None and m.get('audit_report_sha256') is None,'Preflight con referencias inesperadas')
 actual=m.get('conditions')
 require(isinstance(actual,list) and len(actual) in (3,10),'Condiciones inválidas')
 expected_cond=[{'name':n,'g_e':ge,'g_i':gi,'coupling':cp} for n,ge,gi,cp in CONDS]
 quick=[expected_cond[i] for i in (0,5,8)]
 require(actual==expected_cond or (mode=='preflight' and actual==quick),'Parámetros o condiciones incorrectos')
 names=[x['name'] for x in actual]
 require(m.get('n_rows_main')==len(expected_seeds)*len(names),'Conteo principal metadatos incorrecto')
 require(m.get('n_rows_amplitude')==len(expected_seeds)*len(names)*10,'Conteo amplitudes metadatos incorrecto')
 files={'experiment_results.csv':COLUMNS,'amplitude_results.csv':AMP,'matrix_hashes.csv':MATS}
 for file in files:
  require(sha(root/file)==m['output_sha256'][file],'Huella CSV incorrecta: '+file)
 main,amp,mats=[rows(root/name,cols) for name,cols in files.items()]
 expected={(s,c) for s in expected_seeds for c in names}
 for label,rs in [('main',main),('matrices',mats)]:
  keys=[(int(r['seed']),r['condition']) for r in rs]
  require(len(keys)==len(expected) and set(keys)==expected,'Claves incorrectas '+label)
 akeys=[(int(r['seed']),r['condition'],round(float(r['amplitude']),12)) for r in amp]
 require(len(akeys)==len(expected)*10 and len(set(akeys))==len(akeys),'Amplitudes incompletas o duplicadas')
 cpdir=root/'checkpoints';mp=cpdir/'checkpoint_sha256.json'
 require(sha(mp)==m.get('checkpoint_manifest_sha256'),'Hash de manifiesto no coincide')
 manifest=json.loads(mp.read_text(encoding='utf-8'))
 require(set(manifest)=={f'seed_{s}.json' for s in expected_seeds},'Lista checkpoints incompleta')
 for seed in expected_seeds:
  name=f'seed_{seed}.json';p=cpdir/name
  require(sha(p)==manifest[name],'Checkpoint alterado '+name)
  pack=json.loads(p.read_text(encoding='utf-8'))
  require(pack.get('seed')==seed,'Seed checkpoint incorrecta')
  require(pack.get('source_sha256')==m['source_sha256'],'Fuente checkpoint distinta')
  for cat,rs in [('main',main),('amplitude',amp),('matrices',mats)]:
   subset=[r for r in rs if int(r['seed'])==seed]
   originals=pack.get(cat)
   require(isinstance(originals,list) and len(originals)==len(subset),'Longitud checkpoint incorrecta '+cat)
   # Exactitud semántica: comparar todos los campos, sin tolerancias para procedencia.
   for a,b in zip(originals,subset):
    require(set(a)==set(b),'Campos checkpoint distintos '+cat)
    for k,v in a.items():
     if isinstance(v,(int,float)) and not isinstance(v,bool):
      require(float(b[k])==float(v),'Valor checkpoint distinto '+cat+'/'+k)
     else:require(str(v)==b[k],'Texto checkpoint distinto '+cat+'/'+k)
  matrix_rows=[r for r in mats if int(r['seed'])==seed]
  require(len({r['W_original_sha256'] for r in matrix_rows})==1,'Matriz basal no uniforme')
  for r in matrix_rows:
   require(all(re.fullmatch('[a-f0-9]{64}',r[k]) for k in ('W_original_sha256','W_efectiva_sha256')),'Hash matriz mal formado')
   if next(c for c in actual if c['name']==r['condition'])['coupling']==1:
    require(r['W_original_sha256']==r['W_efectiva_sha256'],'Matriz modificada sin desconexión')
 for row in main:
  cond=next(c for c in actual if c['name']==row['condition'])
  require(int(row['d'])==8 and int(row['ntrain'])==m['ntrain'] and int(row['n_per_amplitude'])==m['n_per_amplitude'],'Parámetros de fila no coinciden')
  require(all(near(row[k],cond[k]) for k in ('g_e','g_i','coupling')),'Ganancias de fila incorrectas')
  for k in ('phi','c1','c1_ratio','c2','c3','c4','c5','C','Cg','pci','accuracy','ignition'):
   require(math.isfinite(float(row[k])),'Valor no finito '+k)
  components=[float(row[f'c{i}']) for i in range(1,6)]
  require(near(row['C'],sum(components)/5,1e-10),'C no reconstruible')
  require(all(x>=0 for x in components),'Componente C negativo')
  require(near(row['Cg'],math.prod(components)**.2,1e-10),'Cg no reconstruible')
  per=sorted((a for a in amp if a['condition']==row['condition'] and a['seed']==row['seed']),key=lambda a:float(a['amplitude']))
  require(len(per)==10,'Faltan amplitudes')
  for j,a in enumerate(per):
   require(int(a['d'])==8 and near(a['amplitude'],j/9),'Amplitud incorrecta')
   require(all(math.isfinite(float(a[k])) and 0<=float(a[k])<=1 for k in ('accuracy','ignition')),'Amplitud fuera de rango')
  require(near(row['accuracy'],sum(float(a['accuracy']) for a in per[-3:])/3),'Exactitud incorrecta')
  require(near(row['ignition'],sum(float(a['ignition']) for a in per)/10),'Ignición incorrecta')
 print(f'PASS SEMÁNTICO: {mode}, {len(main)} filas principales, {len(amp)} amplitudes; no sustituye auditoría científica')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('carpeta',type=Path);a=p.parse_args();verify(a.carpeta.resolve(strict=True))
