#!/usr/bin/env python3
"""H9: reproduccion computacional aislada, sin modificar H1-H8.

Uso (desde Proyecto_IEEE/01_Python):
 python3 H9_ejecutar_reproduccion.py --mode preflight --run-id prueba_h9_01
 python3 H9_ejecutar_reproduccion.py --mode full --run-id reproduccion_h9_01

La modalidad full exige 20 semillas (100-119), 300 entrenamientos, 60
ensayos/amplitud, 10 condiciones, 40 repeticiones PCI. No calcula p-valores.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import sys
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import scipy
import sklearn
from cmodel import ModelConfig, initialize_weights, make_patterns, effective_intermodule_weights
from experiments import EVAL_AMPLITUDES, train_reader, evaluate

EXPECTED_SHA = {
    'cmodel.py': '46df398e2424b118fab10948752ddda3b6098f1041bba81c9f00a8388a331042',
    'pci.py': '6a24d99c86df88fadb8b566b110235fde005c958bd7244ac00cc053db94562f3',
    'experiments.py': 'df5d684c01412d00db4939966834a9c987cfccab8d880667ef39ba466b335591',
}
CONDITIONS = (
    ('baseline', 1., 1., 1.),
    ('gi_1.5', 1., 1.5, 1.),
    ('gi_2', 1., 2., 1.),
    ('gi_3', 1., 3., 1.),
    ('gi_4', 1., 4., 1.),
    ('ge_0.8_gi_2', .8, 2., 1.),
    ('ge_0.6_gi_3', .6, 3., 1.),
    ('coupling_0.7', 1., 1., .7),
    ('coupling_0.5', 1., 1., .5),
    ('coupling_0.3', 1., 1., .3),
)
COLUMNS = ['seed','condition','d','ntrain','n_per_amplitude','g_e','g_i','coupling',
           'phi','c1','c1_ratio','c2','c3','c4','c5','C','Cg','pci','accuracy','ignition']
AMP_COLUMNS = ['seed','condition','d','amplitude','accuracy','ignition']


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def check_sources(source_dir: Path):
    for name, expected in EXPECTED_SHA.items():
        path=source_dir/name
        if not path.is_file():
            raise RuntimeError(f'Falta el modulo: {path}')
        actual=sha256(path)
        if actual!=expected:
            raise RuntimeError(f'HUELLA DISTINTA: {name}; esperado {expected}; obtenido {actual}')


def check_coupling(W, d, factor):
    original=W.copy()
    effective=effective_intermodule_weights(W,d,factor)
    if not np.array_equal(W,original):
        raise AssertionError('La transformacion modifico la matriz original')
    for i in range(6):
        for j in range(6):
            sl=(slice(i*d,(i+1)*d),slice(j*d,(j+1)*d))
            target=original[sl] * (factor if i!=j else 1.)
            if not np.allclose(effective[sl],target,rtol=0,atol=1e-14):
                raise AssertionError(f'Escalado incorrecto bloque {i},{j}')
    return sha256_array(original),sha256_array(effective)


def sha256_array(arr):
    a=np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def write_rows_exclusive(path, columns, rows):
    # x impide sobrescribir archivos preexistentes
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='raise')
        w.writeheader()
        for row in rows:
            w.writerow(row)
        f.flush();os.fsync(f.fileno())


def finite_metrics(row):
    for name in ['phi','c1','c1_ratio','c2','c3','c4','c5','C','Cg','pci','accuracy','ignition']:
        if not math.isfinite(float(row[name])):
            raise ValueError(f'Valor no finito: seed={row["seed"]}, {row["condition"]}, {name}')
    expected=sum(float(row[f'c{i}']) for i in range(1,6))/5.
    if not math.isclose(float(row['C']),expected,rel_tol=1e-10,abs_tol=1e-10):
        raise AssertionError('C no coincide con el promedio de los cinco componentes')


def run(args):
    source=Path(__file__).resolve().parent
    check_sources(source)
    project=source.parent
    if source.name!='01_Python' or project.name!='Proyecto_IEEE':
        raise RuntimeError('Coloca este script en Proyecto_IEEE/01_Python y ejecútalo allí.')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,70}',args.run_id):
        raise ValueError('--run-id solo admite letras, números, _ y -, máximo 71 caracteres')
    root=(project/'02_Data'/'H9'/'Resultados_Python').resolve()
    if not root.is_dir():
        raise RuntimeError(f'No existe la carpeta esperada: {root}')
    destination=root/('H9_Preflight_'+args.run_id if args.mode=='preflight' else 'H9_Reproduccion_'+args.run_id)
    # mkdir exclusiva: si existe, no sobrescribe ni reutiliza
    destination.mkdir(mode=0o700,exist_ok=False)
    status='INCOMPLETA'
    cfg=ModelConfig(d=8)
    seeds=[100] if args.mode=='preflight' else list(range(100,120))
    ntrain=12 if args.mode=='preflight' else 300
    nper=3 if args.mode=='preflight' else 60
    conditions=CONDITIONS if args.mode=='full' or not args.quick else (CONDITIONS[0],CONDITIONS[5],CONDITIONS[8])
    manifest={
        'status':status,'purpose':'technical_preflight' if args.mode=='preflight' else 'historical_protocol_computational_reproduction',
        'historical_raw_data_available':False,'historical_table_reconstructed':False,
        'not_an_independent_confirmation':True,
        'started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'seeds':seeds,'conditions':[{'name':name,'g_e':ge,'g_i':gi,'coupling':cp} for name,ge,gi,cp in conditions],
        'ntrain':ntrain,'n_per_amplitude':nper,'n_amplitudes':len(EVAL_AMPLITUDES),
        'pci_repeats':40,'pci_threshold_z':2.,'pci_amplitude':1.,
        'reader_training':'retrained_per_condition (experiments.train_reader)',
        'c3_decoder':'condition_specific Ridge in cmodel.index_components',
        'model_config':asdict(cfg),'python':platform.python_version(),
        'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,
        'source_sha256':{n:sha256(source/n) for n in EXPECTED_SHA},
        'runner_sha256':sha256(Path(__file__).resolve()),
    }
    def save_manifest():
        tmp=destination/'run_metadata.json.tmp'
        tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        os.replace(tmp,destination/'run_metadata.json')
    save_manifest()
    main_rows=[];amp_rows=[];matrices=[]
    try:
        for seed in seeds:
            W=initialize_weights(cfg,seed)
            original_hash=sha256_array(W)
            patterns=make_patterns(cfg.d,seed+500)
            for name,ge,gi,coupling in conditions:
                if sha256_array(W)!=original_hash:
                    raise AssertionError(f'La matriz basal fue alterada: seed={seed}')
                base_hash,effective_hash=check_coupling(W,cfg.d,coupling)
                condition_cfg=replace(cfg,g_e=ge,g_i=gi)
                reader=train_reader(condition_cfg,W,patterns,seed,ntrain=ntrain,coupling=coupling)
                ev=evaluate(condition_cfg,W,patterns,seed,reader,n_per_amp=nper,
                            coupling=coupling,compute_pci=True)
                row={'seed':seed,'condition':name,'d':cfg.d,'ntrain':ntrain,
                     'n_per_amplitude':nper,'g_e':ge,'g_i':gi,'coupling':coupling}
                for key in COLUMNS:
                    if key not in row:
                        row[key]=ev[key]
                finite_metrics(row)
                if sha256_array(W)!=original_hash:
                    raise AssertionError(f'La evaluacion modifico W: seed={seed}, {name}')
                main_rows.append(row)
                matrices.append({'seed':seed,'condition':name,'W_original_sha256':base_hash,
                                 'W_efectiva_sha256':effective_hash})
                for amp,acc,ign in zip(EVAL_AMPLITUDES,ev['acc_by_amplitude'],ev['ign_by_amplitude']):
                    amp_rows.append({'seed':seed,'condition':name,'d':cfg.d,'amplitude':float(amp),
                                     'accuracy':float(acc),'ignition':float(ign)})
                print(f'OK seed={seed} {name}: C={row["C"]:.6f} PCI={row["pci"]:.6f}',flush=True)
        keys={(r['seed'],r['condition']) for r in main_rows}
        expected=len(seeds)*len(conditions)
        if len(keys)!=expected or len(main_rows)!=expected:
            raise AssertionError('Faltan condiciones o hay duplicados')
        if len(amp_rows)!=expected*len(EVAL_AMPLITUDES):
            raise AssertionError('Numero de filas por amplitud incorrecto')
        write_rows_exclusive(destination/'experiment_results.csv',COLUMNS,main_rows)
        write_rows_exclusive(destination/'amplitude_results.csv',AMP_COLUMNS,amp_rows)
        write_rows_exclusive(destination/'matrix_hashes.csv',list(matrices[0]),matrices)
        manifest.update(status='COMPLETA',completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        n_rows_main=len(main_rows),n_rows_amplitude=len(amp_rows),
                        output_sha256={name:sha256(destination/name) for name in
                                       ('experiment_results.csv','amplitude_results.csv','matrix_hashes.csv')})
        save_manifest()
        print('COMPLETA:',destination,flush=True)
    except BaseException as e:
        manifest.update(status='INCOMPLETA',error_type=type(e).__name__,error=str(e),
                        traceback=traceback.format_exc())
        save_manifest()
        print('ERROR. No usar como resultados: ',destination,file=sys.stderr)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('preflight','full'),required=True)
    p.add_argument('--run-id',required=True,help='Identificador nuevo, no reutilizable')
    p.add_argument('--quick',action='store_true',help='Solo preflight: basal, combinada y desconexion')
    a=p.parse_args()
    if a.quick and a.mode!='preflight':p.error('--quick solo se permite en preflight')
    run(a)

if __name__=='__main__':main()
