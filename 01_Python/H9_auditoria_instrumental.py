#!/usr/bin/env python3
"""Auditoría instrumental H9 sin modificar módulos científicos ni escribir en H1-H8.

Intercepta la matriz REAL recibida por gated_weighted_input durante entrenamiento,
evaluación de C y las dos ramas PCI. Comprueba escalado, identidad y la fórmula
exacta de accuracy (media de las tres últimas amplitudes).
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, datetime
from pathlib import Path
from dataclasses import replace
import numpy as np
import cmodel, experiments, pci

EXPECTED = {
 'cmodel.py':'46df398e2424b118fab10948752ddda3b6098f1041bba81c9f00a8388a331042',
 'pci.py':'6a24d99c86df88fadb8b566b110235fde005c958bd7244ac00cc053db94562f3',
 'experiments.py':'df5d684c01412d00db4939966834a9c987cfccab8d880667ef39ba466b335591',
}
CONDITIONS = (
 ('baseline',1.,1.,1.),('gi_1.5',1.,1.5,1.),('gi_2',1.,2.,1.),
 ('gi_3',1.,3.,1.),('gi_4',1.,4.,1.),('ge_0.8_gi_2',.8,2.,1.),
 ('ge_0.6_gi_3',.6,3.,1.),('coupling_0.7',1.,1.,.7),
 ('coupling_0.5',1.,1.,.5),('coupling_0.3',1.,1.,.3),
)
def digest(b): return hashlib.sha256(b).hexdigest()
def arrhash(a): return digest(np.ascontiguousarray(a).tobytes())
def verify_source(root):
 for name, h in EXPECTED.items():
  p=root/name
  if not p.is_file() or digest(p.read_bytes())!=h: raise RuntimeError('Fuente ausente o modificada: '+str(p))

def check_blocks(original, actual, d, factor):
 assert original.shape==actual.shape==(6*d,6*d)
 for i in range(6):
  for j in range(6):
   sl=np.s_[i*d:(i+1)*d,j*d:(j+1)*d]
   if not np.allclose(actual[sl],original[sl]*(factor if i!=j else 1.),rtol=0,atol=1e-14):
    raise AssertionError(f'Bloque erróneo ({i},{j}) factor={factor}')

def audit(seed=100, ntrain=12, nper=3):
 root=Path(__file__).resolve().parent
 verify_source(root)
 cfg=cmodel.ModelConfig(d=8)
 W=cmodel.initialize_weights(cfg,seed)
 W_hash=arrhash(W)
 patterns=cmodel.make_patterns(cfg.d,seed+500)
 original_gwi=cmodel.gated_weighted_input
 original_run=cmodel.run_trials
 original_exp_run=experiments.run_trials
 original_pci_run=pci.run_trials
 active={'context':None,'expected':None,'n_calls':0,'first_hash':None}
 records=[]
 def instrumented_gwi(x,W_effective,cfg_in):
  if active['context'] is None: raise AssertionError('Llamada sin contexto')
  if active['first_hash'] is None: active['first_hash']=arrhash(W_effective)
  if active['first_hash']!=arrhash(W_effective): raise AssertionError('Matriz varió durante la simulación')
  if not np.array_equal(W_effective,active['expected']):
   if not np.allclose(W_effective,active['expected'],rtol=0,atol=1e-14):
    raise AssertionError('Matriz efectiva REAL diferente de la esperada')
  active['n_calls']+=1
  return original_gwi(x,W_effective,cfg_in)
 def instrumented_run(cfg_in, W_in, labels, amplitudes, patterns_in, runseed, **kwargs):
  if active['context'] is not None: raise AssertionError('Anidamiento inesperado')
  cp=float(kwargs.get('coupling',1.))
  ablate=kwargs.get('ablate')
  if ablate is not None: raise AssertionError('No se esperaba ablación en H9')
  if arrhash(W_in)!=W_hash: raise AssertionError('run_trials recibió W diferente de la basal')
  effective=cmodel.effective_intermodule_weights(W_in,cfg_in.d,cp)
  check_blocks(W,effective,cfg_in.d,cp)
  if runseed==seed+300000: label='entrenamiento'
  elif runseed==seed+400000: label='evaluacion_C'
  elif runseed==seed+800000:
   aa=np.asarray(amplitudes)
   if np.all(aa==0): label='PCI_control'
   elif np.all(aa==1): label='PCI_perturbacion'
   else: raise AssertionError('PCI amplitudes inesperadas')
  else: raise AssertionError(f'Semilla interna inesperada {runseed}')
  active.update(context=label,expected=effective,n_calls=0,first_hash=None)
  try:
   out=original_run(cfg_in,W_in,labels,amplitudes,patterns_in,runseed,**kwargs)
   if active['n_calls']!=cfg_in.n_steps: raise AssertionError('No se interceptaron todos los pasos')
   records.append({'route':label,'coupling':cp,'effective_hash':active['first_hash'],
                   'g_e':cfg_in.g_e,'g_i':cfg_in.g_i,'steps':active['n_calls']})
   return out
  finally:
   active.update(context=None,expected=None,n_calls=0,first_hash=None)
 cmodel.gated_weighted_input=instrumented_gwi
 experiments.run_trials=instrumented_run
 pci.run_trials=instrumented_run
 checks=[]
 try:
  for name,ge,gi,cp in CONDITIONS:
   start=len(records)
   cc=replace(cfg,g_e=ge,g_i=gi)
   reader=experiments.train_reader(cc,W,patterns,seed,ntrain=ntrain,coupling=cp)
   ev=experiments.evaluate(cc,W,patterns,seed,reader,n_per_amp=nper,coupling=cp,compute_pci=True)
   part=records[start:]
   labels=[r['route'] for r in part]
   if labels!=['entrenamiento','evaluacion_C','PCI_control','PCI_perturbacion']:
    raise AssertionError(f'Rutas faltantes o desordenadas {name}: {labels}')
   expected=cmodel.effective_intermodule_weights(W,cfg.d,cp)
   h=arrhash(expected)
   if any(r['effective_hash']!=h or r['coupling']!=cp or r['g_e']!=ge or r['g_i']!=gi for r in part):
    raise AssertionError('Divergencia de matrices/configuración entre rutas')
   acc=float(np.mean(ev['acc_by_amplitude'][-3:]))
   if not math.isclose(float(ev['accuracy']),acc,abs_tol=1e-14,rel_tol=0):
    raise AssertionError('Accuracy no corresponde a últimas 3 amplitudes')
   ign=float(np.mean(ev['ign_by_amplitude']))
   if not math.isclose(float(ev['ignition']),ign,abs_tol=1e-14,rel_tol=0):
    raise AssertionError('Ignición no corresponde a las 10 amplitudes')
   if arrhash(W)!=W_hash: raise AssertionError('La matriz basal fue mutada')
   checks.append({'condition':name,'g_e':ge,'g_i':gi,'coupling':cp,
                  'effective_sha256':h,'routes':part,'accuracy':float(ev['accuracy']),
                  'accuracy_reconstructed':acc,'ignition':float(ev['ignition']),
                  'ignition_reconstructed':ign,'C':float(ev['C']),'pci':float(ev['pci']),
                  'status':'PASS'})
   print(f'PASS {name}: matriz idéntica en entrenamiento, C, PCI-control y PCI-perturbación; accuracy e ignición reconstruidas',flush=True)
 finally:
  cmodel.gated_weighted_input=original_gwi
  experiments.run_trials=original_exp_run
  pci.run_trials=original_pci_run
 return {'status':'PASS','purpose':'technical_instrumental_audit_not_scientific_confirmation',
         'seed':seed,'ntrain':ntrain,'n_per_amplitude':nper,'W_original_sha256':W_hash,
         'sources_sha256':EXPECTED,'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'accuracy_definition':'mean of last 3 acc_by_amplitude (amplitudes 7/9,8/9,1)',
         'ignition_definition':'mean of all 10 ign_by_amplitude',
         'checks':checks}

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--out',required=True,help='Ruta JSON nueva, dentro de Resultados_Python')
 a=p.parse_args()
 root=(Path(__file__).resolve().parent.parent/'02_Data'/'H9'/'Resultados_Python').resolve()
 out=Path(a.out).resolve()
 if root not in out.parents or out.suffix!='.json': raise ValueError('Destino JSON debe estar bajo Resultados_Python')
 if not root.is_dir(): raise FileNotFoundError(root)
 if out.exists(): raise FileExistsError('No sobrescribir: '+str(out))
 result=audit()
 with out.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
 print('AUDITORÍA PASS:',out)
if __name__=='__main__': main()
