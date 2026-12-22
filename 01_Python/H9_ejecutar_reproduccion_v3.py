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
import importlib.metadata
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


def atomic_csv(path, columns, rows):
    """Escribe CSV temporal completo y lo publica con os.replace dentro de una carpeta privada."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='raise')
        w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def read_csv_rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))



def environment_signature():
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__}


def check_statistical_plan(plan):
    """Fail closed: no free-text approval or incomplete primary family."""
    if not isinstance(plan, dict):
        raise RuntimeError('statistical_plan debe ser objeto estructurado')
    expected = {
        'analysis_unit': 'network_seed', 'paired_baseline': 'baseline',
        'metrics': ['C','pci'], 'test': 'paired_wilcoxon_signed_rank',
        'alternative': 'two.sided', 'family': 'joint_18',
        'multiplicity': 'holm', 'alpha': 0.05,
        'zero_method': 'wilcox_drop_exact_zeros',
        'ties': 'average_ranks', 'p_method': 'exact_sign_enumeration',
        'all_zero': 'p_1_no_support',
        'decision': 'both_holm_p_lt_alpha_and_both_mean_deltas_negative',
        'missing': 'abort_no_imputation',
    }
    for k,v in expected.items():
        if plan.get(k)!=v:
            raise RuntimeError(f'Plan inferencial incorrecto o ausente: {k}')
    if plan.get('contrasts') != [f'{m}:{c[0]}:baseline' for m in ('C','pci') for c in CONDITIONS[1:]]:
        raise RuntimeError('Los 18 contrastes no coinciden exactamente')


def validate_instrumental_report(report):
    if report.get('status') != 'PASS' or report.get('sources_sha256') != EXPECTED_SHA:
        raise RuntimeError('Informe instrumental sin PASS o fuentes distintas')
    checks=report.get('checks')
    if not isinstance(checks,list) or len(checks)!=len(CONDITIONS):
        raise RuntimeError('Cantidad incorrecta de condiciones instrumentales')
    if [c.get('condition') for c in checks] != [c[0] for c in CONDITIONS]:
        raise RuntimeError('Orden, identidad o duplicados en condiciones instrumentales')
    routes=['entrenamiento','evaluacion_C','PCI_control','PCI_perturbacion']
    for check,(name,ge,gi,cp) in zip(checks,CONDITIONS):
        if check.get('status')!='PASS': raise RuntimeError(f'Auditoría fallida: {name}')
        if any(not math.isclose(float(check.get(k,float('nan'))),v,rel_tol=0,abs_tol=1e-14)
               for k,v in [('g_e',ge),('g_i',gi),('coupling',cp)]):
            raise RuntimeError(f'Ganancias/acoplamiento incorrectos en {name}')
        records=check.get('routes',[])
        if [r.get('route') for r in records]!=routes:
            raise RuntimeError(f'Rutas incompletas: {name}')
        h=check.get('effective_sha256')
        if not isinstance(h,str) or len(h)!=64: raise RuntimeError('Hash efectivo inválido')
        for r in records:
            if r.get('effective_hash')!=h or r.get('steps')!=70:
                raise RuntimeError(f'Matriz o pasos incompatibles: {name}')
            for k,v in [('g_e',ge),('g_i',gi),('coupling',cp)]:
                if not math.isclose(float(r.get(k,float('nan'))),v,rel_tol=0,abs_tol=1e-14):
                    raise RuntimeError(f'Parámetro instrumental incorrecto {name}/{k}')
        for k in ('accuracy','ignition'):
            if not math.isclose(float(check[k]),float(check[k+'_reconstructed']),rel_tol=0,abs_tol=1e-12):
                raise RuntimeError(f'Agregación incorrecta: {name}/{k}')


def write_json_atomic(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def checkpoint_manifest_path(directory):
    return directory/'checkpoint_sha256.json'


def load_checkpoint_manifest(directory):
    p=checkpoint_manifest_path(directory)
    if not p.exists(): return {}
    data=json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(data,dict): raise RuntimeError('Manifiesto checkpoint inválido')
    return data


def save_checkpoint_manifest(directory, data):
    p=checkpoint_manifest_path(directory)
    tmp=p.with_suffix('.json.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,sort_keys=True)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def validate_protocol(path, expected_conditions):
    if path is None: raise RuntimeError('FULL requiere --protocol-file congelado')
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if obj.get('status') != 'FROZEN' or obj.get('purpose') != 'H9_computational_reproduction':
        raise RuntimeError('Protocolo no congelado o propósito incorrecto')
    if obj.get('seeds') != list(range(100,120)) or obj.get('conditions') != [c[0] for c in expected_conditions]:
        raise RuntimeError('Semillas o condiciones del protocolo incompatibles')
    if obj.get('ntrain') != 300 or obj.get('n_per_amplitude') != 60 or obj.get('pci_repeats') != 40:
        raise RuntimeError('Parámetros de protocolo incompatibles')
    if obj.get('statistical_plan_frozen') is not True:
        raise RuntimeError('Plan inferencial no congelado')
    check_statistical_plan(obj.get('statistical_plan'))
    return obj, sha256(Path(path))


def validate_seed(rows, amps, matrices, seed, conditions):
    names={c[0] for c in conditions}
    if len(rows)!=len(names) or {r['condition'] for r in rows}!=names or any(int(r['seed'])!=seed for r in rows):
        raise AssertionError('Filas principales incompletas o duplicadas')
    if len(amps)!=len(names)*len(EVAL_AMPLITUDES): raise AssertionError('Filas de amplitud incompletas')
    keys={(a['condition'],round(float(a['amplitude']),12)) for a in amps}
    if len(keys)!=len(amps) or {a['condition'] for a in amps}!=names or any(int(a['seed'])!=seed for a in amps):
        raise AssertionError('Claves por amplitud duplicadas o inválidas')
    if len(matrices)!=len(names) or {m['condition'] for m in matrices}!=names:
        raise AssertionError('Matriz sin trazabilidad para alguna condición')
    if len({m['W_original_sha256'] for m in matrices})!=1: raise AssertionError('Matriz original no uniforme')
    for row in rows:
        finite_metrics(row)
        per=sorted((a for a in amps if a['condition']==row['condition']),key=lambda a:float(a['amplitude']))
        if len(per)!=len(EVAL_AMPLITUDES): raise AssertionError('Amplitudes faltantes')
        if any(not math.isclose(float(a['amplitude']),float(expected),rel_tol=0,abs_tol=1e-12)
               for a,expected in zip(per,EVAL_AMPLITUDES)):
            raise AssertionError('Valores de amplitud distintos del protocolo')
        acc=float(np.mean([float(a['accuracy']) for a in per[-3:]]))
        ign=float(np.mean([float(a['ignition']) for a in per]))
        if not math.isclose(float(row['accuracy']),acc,rel_tol=0,abs_tol=1e-12):
            raise AssertionError('Exactitud principal no reconstruible')
        if not math.isclose(float(row['ignition']),ign,rel_tol=0,abs_tol=1e-12):
            raise AssertionError('Ignición principal no reconstruible')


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
    if args.mode=='full':
        protocol, protocol_hash = validate_protocol(args.protocol_file, CONDITIONS)
        if not args.authorize_full: raise RuntimeError('FULL exige --authorize-full explícito')
        if not args.audit_report: raise RuntimeError('FULL exige --audit-report PASS')
        report=json.loads(Path(args.audit_report).read_text(encoding='utf-8'))
        validate_instrumental_report(report)
        audit_hash=sha256(Path(args.audit_report))
    else:
        protocol=None;protocol_hash=None;audit_hash=None
    # En reanudación se usa únicamente una carpeta INCOMPLETA del mismo ejecutor.
    if args.resume:
        if not destination.is_dir(): raise RuntimeError('No existe carpeta para reanudar')
        old=json.loads((destination/'run_metadata.json').read_text(encoding='utf-8'))
        if old.get('status')=='COMPLETA': raise RuntimeError('No se reanuda una corrida completa')
        if old.get('runner_sha256')!=sha256(Path(__file__).resolve()): raise RuntimeError('Ejecutor cambió')
        if old.get('source_sha256')!={n:sha256(source/n) for n in EXPECTED_SHA}: raise RuntimeError('Fuentes cambiaron')
        if old.get('protocol_sha256')!=protocol_hash: raise RuntimeError('Protocolo cambió')
        if old.get('mode')!=args.mode: raise RuntimeError('Modo diferente')
        if any(old.get(k)!=v for k,v in environment_signature().items()):
            raise RuntimeError('Entorno científico distinto: no mezclar checkpoints')
        if old.get('audit_report_sha256')!=audit_hash:
            raise RuntimeError('Informe instrumental cambiado')
        if old.get('conditions') != [{'name':n,'g_e':e,'g_i':i,'coupling':c} for n,e,i,c in (CONDITIONS if args.mode=='full' or not args.quick else (CONDITIONS[0],CONDITIONS[5],CONDITIONS[8]))]:
            raise RuntimeError('Condiciones de reanudación diferentes')
    else:
        destination.mkdir(mode=0o700,exist_ok=False)
    checkpoint_dir=destination/'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    status='INCOMPLETA'
    cfg=ModelConfig(d=8)
    seeds=[100] if args.mode=='preflight' else list(range(100,120))
    ntrain=12 if args.mode=='preflight' else 300
    nper=3 if args.mode=='preflight' else 60
    conditions=CONDITIONS if args.mode=='full' or not args.quick else (CONDITIONS[0],CONDITIONS[5],CONDITIONS[8])
    manifest={
        'status':status,'mode':args.mode,'protocol_sha256':protocol_hash,'purpose':'technical_preflight' if args.mode=='preflight' else 'historical_protocol_computational_reproduction',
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
        'audit_report_sha256':audit_hash,
    }
    def save_manifest():
        tmp=destination/'run_metadata.json.tmp'
        tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        os.replace(tmp,destination/'run_metadata.json')
    if not args.resume: save_manifest()
    checkpoint_hashes=load_checkpoint_manifest(checkpoint_dir)
    main_rows=[];amp_rows=[];matrices=[]
    try:
        for seed in seeds:
            checkpoint=checkpoint_dir/f'seed_{seed}.json'
            if checkpoint.exists():
                expected_checkpoint_hash=checkpoint_hashes.get(checkpoint.name)
                if expected_checkpoint_hash is None or sha256(checkpoint)!=expected_checkpoint_hash:
                    raise RuntimeError(f'Checkpoint no registrado o alterado: {checkpoint.name}')
                pack=json.loads(checkpoint.read_text(encoding='utf-8'))
                if pack.get('seed')!=seed or pack.get('source_sha256')!=manifest['source_sha256']:
                    raise RuntimeError(f'Checkpoint inválido seed={seed}')
                original_expected=sha256_array(initialize_weights(cfg,seed))
                if any(m['W_original_sha256']!=original_expected for m in pack['matrices']):
                    raise RuntimeError(f'Checkpoint contiene matriz original incorrecta seed={seed}')
                for m in pack['matrices']:
                    cp=next(c[3] for c in conditions if c[0]==m['condition'])
                    effective=effective_intermodule_weights(initialize_weights(cfg,seed),cfg.d,cp)
                    if m['W_efectiva_sha256']!=sha256_array(effective):
                        raise RuntimeError(f'Checkpoint contiene matriz efectiva incorrecta seed={seed}')
                for r in pack['main']:
                    cond=next(c for c in conditions if c[0]==r['condition'])
                    if any(not math.isclose(float(r[k]),v,abs_tol=1e-14,rel_tol=0)
                           for k,v in zip(('g_e','g_i','coupling'),cond[1:])):
                        raise RuntimeError(f'Checkpoint contiene parámetros incorrectos seed={seed}')
                validate_seed(pack['main'],pack['amplitude'],pack['matrices'],seed,conditions)
                main_rows.extend(pack['main']);amp_rows.extend(pack['amplitude']);matrices.extend(pack['matrices'])
                print(f'REANUDADO seed={seed} desde checkpoint verificado',flush=True)
                continue
            seed_main=[];seed_amp=[];seed_matrices=[]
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
                seed_main.append(row)
                seed_matrices.append({'seed':seed,'condition':name,'W_original_sha256':base_hash,
                                 'W_efectiva_sha256':effective_hash})
                for amp,acc,ign in zip(EVAL_AMPLITUDES,ev['acc_by_amplitude'],ev['ign_by_amplitude']):
                    seed_amp.append({'seed':seed,'condition':name,'d':cfg.d,'amplitude':float(amp),
                                     'accuracy':float(acc),'ignition':float(ign)})
                print(f'OK seed={seed} {name}: C={row["C"]:.6f} PCI={row["pci"]:.6f}',flush=True)
            validate_seed(seed_main,seed_amp,seed_matrices,seed,conditions)
            pack={'seed':seed,'source_sha256':manifest['source_sha256'],
                  'main':seed_main,'amplitude':seed_amp,'matrices':seed_matrices}
            tmp=checkpoint.with_suffix('.json.tmp')
            with tmp.open('x',encoding='utf-8') as f:
                json.dump(pack,f,ensure_ascii=False,allow_nan=False)
                f.flush();os.fsync(f.fileno())
            os.replace(tmp,checkpoint)
            checkpoint_hashes[checkpoint.name]=sha256(checkpoint)
            save_checkpoint_manifest(checkpoint_dir,checkpoint_hashes)
            main_rows.extend(seed_main);amp_rows.extend(seed_amp);matrices.extend(seed_matrices)
            manifest['completed_seeds']=len({int(r['seed']) for r in main_rows})
            save_manifest()
        keys={(r['seed'],r['condition']) for r in main_rows}
        expected=len(seeds)*len(conditions)
        if len(keys)!=expected or len(main_rows)!=expected:
            raise AssertionError('Faltan condiciones o hay duplicados')
        if len(amp_rows)!=expected*len(EVAL_AMPLITUDES):
            raise AssertionError('Numero de filas por amplitud incorrecto')
        for seed in seeds:
            validate_seed([r for r in main_rows if int(r['seed'])==seed],
                          [r for r in amp_rows if int(r['seed'])==seed],
                          [r for r in matrices if int(r['seed'])==seed],seed,conditions)
        # Solo publica CSV definitivos cuando todas las semillas están verificadas.
        for name, cols, rows in (
            ('experiment_results.csv',COLUMNS,main_rows),
            ('amplitude_results.csv',AMP_COLUMNS,amp_rows),
            ('matrix_hashes.csv',list(matrices[0]),matrices)):
            target=destination/name
            if target.exists():
                if not args.resume: raise FileExistsError(target)
                pass  # os.replace publica el CSV reconstruido de manera atómica
            atomic_csv(target,cols,rows)
        if set(checkpoint_hashes)!={f'seed_{seed}.json' for seed in seeds}:
            raise RuntimeError('Manifiesto de checkpoints incompleto')
        if any(sha256(checkpoint_dir/name)!=digest for name,digest in checkpoint_hashes.items()):
            raise RuntimeError('Checkpoint modificado tras el guardado')
        manifest['checkpoint_manifest_sha256']=sha256(checkpoint_manifest_path(checkpoint_dir))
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
    p.add_argument('--resume',action='store_true',help='Reanudar carpeta incompleta con checkpoints verificados')
    p.add_argument('--protocol-file',help='JSON del protocolo congelado, obligatorio en full')
    p.add_argument('--audit-report',help='JSON PASS de auditoría instrumental, obligatorio en full')
    p.add_argument('--authorize-full',action='store_true',help='Autorización explícita para corrida extensa')
    p.add_argument('--quick',action='store_true',help='Solo preflight: basal, combinada y desconexion')
    a=p.parse_args()
    if a.quick and a.mode!='preflight':p.error('--quick solo se permite en preflight')
    run(a)

if __name__=='__main__':main()
