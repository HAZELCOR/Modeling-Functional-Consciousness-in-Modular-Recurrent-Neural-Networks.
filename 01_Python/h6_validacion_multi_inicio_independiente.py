"""H6: validacion independiente de desarrollo, semillas 620–624.
Reutiliza exactamente el entrenamiento y la seleccion del diagnostico anterior.
No es confirmacion de H6. No calcula C, no realiza ablacion ni poda.
"""
import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import h6_diagnostico_multi_inicio as base

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / '02_Data/H6/Validacion_Multi_Inicio_Independiente'
PRIOR = HERE.parent / '02_Data/H6/Diagnostico_Multi_Inicio'
CASES = tuple((arch, seed) for arch in ('rnn','rnn_refinada') for seed in range(620,625))
PREFIX = 'H6_validacion_multi_inicio_'
EXPECTED_BASE = '971fa6712b1dd207b4555670cf4d540d511625a2275688fefbf9a637aa7af0ed'

def verify():
    protocol = json.loads((PRIOR/'H6_multi_inicio_protocolo.json').read_text())
    meta = json.loads((PRIOR/'H6_multi_inicio_metadata.json').read_text())
    if not (meta['completed'] and meta['n_runs']==9 and meta['holdout_pass']==3 and meta['development_pass']==3 and meta['source_hashes_unchanged']):
        raise RuntimeError('Diagnostico previo incompleto o incompatible')
    if base.sha(PRIOR/'H6_multi_inicio_protocolo.json') != meta['protocol_sha256']:
        raise RuntimeError('Protocolo previo alterado')
    if base.sha(Path(base.__file__)) != EXPECTED_BASE or protocol['script_sha256'] != EXPECTED_BASE:
        raise RuntimeError('Script de multi-inicio distinto del original')
    hashes = {n:base.sha(HERE/n) for n in base.SOURCES}
    if hashes != protocol['sha256']:
        raise RuntimeError('Fuentes originales distintas; no modificar')
    if protocol['init_offsets'] != list(base.OFFSETS) or protocol['checkpoints'] != list(base.STEPS) or protocol['criteria'] != dict(accuracy_global=.8, balanced_accuracy_sup=.9, recall_min_sup=.8) or protocol['development_offset']!=900000 or protocol['holdout_offset']!=1900000:
        raise RuntimeError('Protocolo previo incompatible')
    return hashes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verificar',action='store_true')
    args=parser.parse_args()
    hashes=verify()
    if args.verificar:
        for arch in ('rnn','rnn_refinada'):
            m,r,a,p,c=base.train(arch,620,10620,2,(2,))
            assert (len(r),len(a),len(p),len(c))==(1,10,600,2)
            xh,yh=base.conjunto_evaluacion(base.preparar_patrones(8,620),620+1900000,base.NAMP,70)
            base.evaluate(m,xh,yh,dict(arquitectura=arch,seed=620,init_seed=10620,step=2,conjunto='holdout_desarrollo'),r,a,p)
            assert (len(r),len(a),len(p))==(2,20,1200)
        print('Verificacion reducida correcta. Sin resultados experimentales guardados.',flush=True)
        return
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'No se sobrescriben resultados: {OUT}')
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(hypothesis='H6',etapa='validacion_independiente_desarrollo',created_utc=datetime.now(timezone.utc).isoformat(),cases=CASES,init_offsets=base.OFFSETS,checkpoints=base.STEPS,steps=3000,sha256=hashes,script_sha256=base.sha(Path(__file__)),base_script_sha256=EXPECTED_BASE,prior_protocol_sha256=base.sha(PRIOR/'H6_multi_inicio_protocolo.json'),versions=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__),reader='final',balanced=True,batch=32,ntrain=300,n_steps=70,n_per_amplitude=60,lr_initial=.003,lr_min=.0003,loss_weights=dict(class_=1.,value=.5,self_=1.),selection='solo paso 3000; cumplir, recall minimo sup, balance sup, exactitud global, menor NLL, menor init_seed',development_offset=900000,holdout_offset=1900000,criteria=dict(accuracy_global=.8,balanced_accuracy_sup=.9,recall_min_sup=.8),gate='5/5 por arquitectura: seleccionado cumple en desarrollo y holdout; sin excluir casos',notes=['No test final, C, ablacion ni poda.','Tres inicios completos en cada caso, sin excepciones.','Holdout no interviene en seleccion.'])
    base.save_json(OUT/(PREFIX+'protocolo.json'),protocol)
    results=[]; amps=[]; preds=[]; curves=[]; selections=[]
    for case_i,(arch,seed) in enumerate(CASES):
        candidates=[]; models={}
        for j,offset in enumerate(base.OFFSETS):
            init=seed+offset
            print(f'Entrenamiento {case_i*3+j+1}/30: {arch} datos={seed} inicio={init}',flush=True)
            model,r,a,p,c=base.train(arch,seed,init,3000,base.STEPS)
            models[init]=model; candidates.append(r[-1]); results.extend(r); amps.extend(a); preds.extend(p); curves.extend(c)
            run=OUT/f'{arch}_{seed}_{init}'; run.mkdir()
            for name,rows in [('resultados',r),('amplitud',a),('predicciones',p),('curvas',c)]: base.save(run/f'{name}.csv',rows)
            torch.save(model.state_dict(),run/'pesos.pt')
        chosen=max(candidates,key=base.rank); init=chosen['init_seed']
        xh,yh=base.conjunto_evaluacion(base.preparar_patrones(8,seed),seed+1900000,base.NAMP,70)
        hr=[]; ha=[]; hp=[]
        hold=base.evaluate(models[init],xh,yh,dict(arquitectura=arch,seed=seed,init_seed=init,step=3000,conjunto='holdout_desarrollo'),hr,ha,hp)
        results.extend(hr); amps.extend(ha); preds.extend(hp)
        sel=dict(arquitectura=arch,seed=seed,init_seed=init,n_inicios=3,n_inicios_cumplen=sum(r['cumple'] for r in candidates),desarrollo_accuracy=chosen['accuracy_global'],desarrollo_balanced_sup=chosen['balanced_accuracy_supraliminal'],desarrollo_recall_min=chosen['recall_min_supraliminal'],desarrollo_cumple=chosen['cumple'],holdout_accuracy=hold['accuracy_global'],holdout_balanced_sup=hold['balanced_accuracy_supraliminal'],holdout_recall_min=hold['recall_min_supraliminal'],holdout_cumple=hold['cumple'],cumple_ambos=int(chosen['cumple'] and hold['cumple']))
        selections.append(sel)
        case=OUT/f'seleccion_{arch}_{seed}'; case.mkdir()
        for name,rows in [('resultados',hr),('amplitud',ha),('predicciones',hp),('seleccion',[sel])]: base.save(case/f'{name}.csv',rows)
        print('Seleccion y holdout:',sel,flush=True)
    assert [len(v) for v in (results,amps,preds,curves,selections)]==[130,1300,78000,3630,10]
    for name,rows in [('resultados',results),('amplitud',amps),('predicciones',preds),('curvas',curves),('seleccion',selections)]: base.save(OUT/(PREFIX+name+'.csv'),rows)
    counts={arch:sum(r['cumple_ambos'] for r in selections if r['arquitectura']==arch) for arch in ('rnn','rnn_refinada')}
    unchanged=all(base.sha(HERE/n)==h for n,h in hashes.items()) and base.sha(Path(base.__file__))==EXPECTED_BASE
    base.save_json(OUT/(PREFIX+'metadata.json'),dict(completed=True,n_runs=30,n_cases=10,development_pass=sum(r['desarrollo_cumple'] for r in selections),holdout_pass=sum(r['holdout_cumple'] for r in selections),both_pass_by_arch=counts,gate_pass=unchanged and all(v==5 for v in counts.values()),source_hashes_unchanged=unchanged,protocol_sha256=base.sha(OUT/(PREFIX+'protocolo.json'))))
    print('Resultados guardados en:',OUT,'Criterio por arquitectura:',counts,flush=True)

if __name__=='__main__': main()
