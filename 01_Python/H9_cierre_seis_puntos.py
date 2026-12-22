#!/usr/bin/env python3
"""H9: cierre verificable en tres etapas; no modifica módulos H1-H8.
Uso: python3 H9_cierre_seis_puntos.py preparar|autorizar|ejecutar|finalizar [--run-id ID]
"""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, math, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
RESULTS=PROJECT/'02_Data'/'H9'/'Resultados_Python'
RUNNER=HERE/'H9_ejecutar_reproduccion_v3.py'
DRAFT=HERE/'PROTOCOLO_H9_ESTRUCTURADO_BORRADOR.json'
FROZEN=HERE/'PROTOCOLO_H9_CONGELADO.json'
REPORT=RESULTS/'auditoria_instrumental_h9_01.json'
INVENTORY=RESULTS/'H9_INVENTARIO_H1_H8_PREVIO.json'
PREP=RESULTS/'H9_PREPARACION_SEIS_PUNTOS.json'
APPROVAL=RESULTS/'H9_AUTORIZACION_CIENTIFICA.json'
RUNNER_SHA='a9d0594bb9d5c1297d5e435eb2c79d1119e2793734e82e3de5193f8f192fb1c6'
DRAFT_SHA='40f5f99b52b298853b0ae503fa3cfe6b5d3c8db8ac434ee91530f659493adce0'
REPORT_SHA='c54ad364735adf4b8eadaf3da719ff5a01e9a298cf7ac49068a44387828d212e'
SOURCES={'cmodel.py':'46df398e2424b118fab10948752ddda3b6098f1041bba81c9f00a8388a331042','pci.py':'6a24d99c86df88fadb8b566b110235fde005c958bd7244ac00cc053db94562f3','experiments.py':'df5d684c01412d00db4939966834a9c987cfccab8d880667ef39ba466b335591'}
AUX={'H9_analisis_inferencial.R':'170a9278770f1cb14371dc4592eee99807688d8c16e16a4d95aafd6e1b35fcd3','H9_verificar_corrida.py':'06cb35a3153b347c727cf4c11b931023454e7442ab038861f740651119cb50b2','H9_integridad_hipotesis_previas.py':'006d49075692b31a6d7c306726036b9179e39037fee9c57194606919925a797c'}
CONDITIONS=['baseline','gi_1.5','gi_2','gi_3','gi_4','ge_0.8_gi_2','ge_0.6_gi_3','coupling_0.7','coupling_0.5','coupling_0.3']
EXPECTED_PLAN={'analysis_unit':'network_seed','paired_baseline':'baseline','metrics':['C','pci'],'test':'paired_wilcoxon_signed_rank','alternative':'two.sided','family':'joint_18','multiplicity':'holm','alpha':0.05,'zero_method':'wilcox_drop_exact_zeros','ties':'average_ranks','p_method':'exact_sign_enumeration','all_zero':'p_1_no_support','decision':'both_holm_p_lt_alpha_and_both_mean_deltas_negative','missing':'abort_no_imputation'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def require(ok,message):
    if not ok:raise RuntimeError(message)
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write_new(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def files_ok():
    require(HERE.name=='01_Python' and PROJECT.name=='Proyecto_IEEE','Instalar en Proyecto_IEEE/01_Python')
    require(RESULTS.is_dir(),'No existe directorio de resultados H9')
    for p,h in [(RUNNER,RUNNER_SHA),(DRAFT,DRAFT_SHA),(REPORT,REPORT_SHA)]+[(HERE/n,v) for n,v in {**SOURCES,**AUX}.items()]:
        require(p.is_file(),f'Falta {p}')
        require(sha(p)==h,f'IDENTIDAD DIFERENTE: {p.name}; obtenido {sha(p)}')
    obj=load(DRAFT)
    require(obj.get('status')=='DRAFT_NOT_AUTHORIZED' and obj.get('statistical_plan_frozen') is False,'Borrador original alterado')
    require(obj.get('seeds')==list(range(100,120)) and obj.get('conditions')==CONDITIONS,'Semillas o condiciones incorrectas')
    require((obj.get('ntrain'),obj.get('n_per_amplitude'),obj.get('pci_repeats'))==(300,60,40),'Parámetros incorrectos')
    plan=obj.get('statistical_plan')
    require(isinstance(plan,dict) and all(plan.get(k)==v for k,v in EXPECTED_PLAN.items()),'Plan estadístico incorrecto')
    require(plan['contrasts']==[f'{m}:{c}:baseline' for m in ('C','pci') for c in CONDITIONS[1:]],'Contrastes incorrectos')
    require(load(REPORT).get('status')=='PASS','Informe instrumental no PASS')
    return obj

def snapshot():
    """Inventario excluye exclusivamente archivos bajo 02_Data/H9 y nombres H9_ en 01_Python."""
    result={}
    for p in sorted(PROJECT.rglob('*')):
        if p.is_symlink() or not p.is_file():continue
        rel=p.relative_to(PROJECT).as_posix()
        if rel.startswith(('02_Data/H9/','01_Python/H9_','01_Python/PROTOCOLO_H9_')) or '/__pycache__/' in rel or '/.venv' in rel or rel.endswith('/.DS_Store'):continue
        result[rel]={'bytes':p.stat().st_size,'sha256':sha(p)}
    return result

def historical():
    current=snapshot()
    if INVENTORY.exists():
        old=load(INVENTORY)
        added=sorted(current.keys()-old.keys());removed=sorted(old.keys()-current.keys())
        changed=sorted(k for k in current.keys()&old.keys() if current[k]!=old[k])
        require(not (added or removed or changed),f'CAMBIOS fuera de H9: nuevos={added[:8]}, eliminados={removed[:8]}, modificados={changed[:8]}')
        print('PASS: inventario protegido idéntico:',len(current),'archivos')
        return 'compared_to_prior_inventory',len(current)
    write_new(INVENTORY,{'_metadata':'NO es prueba de integridad histórica anterior a este inventario','files':current})
    print('AVISO: inventario inicial creado:',len(current),'archivos. No certifica estado histórico previo.')
    return 'baseline_created_no_historical_proof',len(current)

def compare_historical():
    require(INVENTORY.exists(),'Primero ejecutar preparar')
    old=load(INVENTORY)['files'];now=snapshot()
    added=sorted(now.keys()-old.keys());removed=sorted(old.keys()-now.keys())
    changed=sorted(k for k in now.keys()&old.keys() if now[k]!=old[k])
    require(not (added or removed or changed),f'Inventario no coincide: nuevos={added[:8]}, eliminados={removed[:8]}, modificados={changed[:8]}')
    print('PASS: inventario protegido no cambió desde la preparación:',len(now))

def p_exact(d):
    nz=[x for x in d if x!=0]
    if not nz:return 1.0
    vals=sorted((abs(x),i) for i,x in enumerate(nz));ranks=[0.0]*len(nz)
    i=0
    while i<len(vals):
        j=i+1
        while j<len(vals) and vals[j][0]==vals[i][0]:j+=1
        rank=(i+1+j)/2
        for _,k in vals[i:j]:ranks[k]=rank
        i=j
    tw=[int(round(2*x)) for x in ranks];counts=[1]
    for r in tw:
        new=[0]*(len(counts)+r)
        for k,v in enumerate(counts):new[k]+=v;new[k+r]+=v
        counts=new
    t=sum(r for r,x in zip(tw,nz) if x>0)
    return min(1.0,2*min(sum(counts[:t+1]),sum(counts[t:]))/sum(counts))

def holm(p):
    order=sorted(range(len(p)),key=lambda i:p[i]);result=[0.0]*len(p);prev=0.0
    for k,i in enumerate(order):
        prev=max(prev,(len(p)-k)*p[i]);result[i]=min(1.0,prev)
    return result

def test_R():
    rscript=shutil.which('Rscript')
    require(rscript is not None,'Rscript no disponible en PATH. Instalar/configurar R antes de autorizar FULL')
    with tempfile.TemporaryDirectory(prefix='h9_test_inferencia_') as temp:
        temp=Path(temp);src=temp/'entrada';src.mkdir();dest=temp/'salida'
        (src/'run_metadata.json').write_text('{"status":"TEST_ONLY"}',encoding='utf-8')
        main=[];amp=[];deltas={}
        # Casos reproducibles con ceros, empates, signos mixtos y todos cero.
        for cidx,cond in enumerate(CONDITIONS):
            for seed in range(100,120):
                i=seed-100
                if cidx==0: dc=dp=0.0
                elif cidx==1:dc=-(i+1)/1000;dp=-(i+1)/500
                elif cidx==2:dc=0.0;dp=0.0
                elif cidx==3:dc=([-0.01,0.01,0.0,0.02,-0.02][i%5]);dp=([-0.03,0.03,0.0][i%3])
                elif cidx==4:dc=-(i//2+1)/1000;dp=(i//2+1)/1000
                else:dc=((i+cidx)%7-3)/1000;dp=((2*i+cidx)%9-4)/1000
                main.append({'seed':seed,'condition':cond,'C':0.5+dc,'pci':0.4+dp,'c1':0.5+dc,'c2':0.5+dc,'c3':0.5+dc,'c4':0.5+dc,'c5':0.5+dc,'accuracy':0.7,'ignition':0.2})
                for a in range(10):amp.append({'seed':seed,'condition':cond,'amplitude':a/9,'accuracy':0.7,'ignition':0.2})
        for name,rows in [('experiment_results.csv',main),('amplitude_results.csv',amp)]:
            with (src/name).open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        result=subprocess.run([rscript,str(HERE/'H9_analisis_inferencial.R'),str(src),str(dest)],capture_output=True,text=True,timeout=180)
        require(result.returncode==0,'Prueba R falló: '+result.stdout+'\n'+result.stderr)
        with (dest/'H9_18_contrastes.csv').open(newline='',encoding='utf-8') as f:out=list(csv.DictReader(f))
        require(len(out)==18,'R no produjo 18 contrastes')
        raw=[]
        for metric in ('C','pci'):
            for cond in CONDITIONS[1:]:
                byseed={int(r['seed']):float(r[metric]) for r in main if r['condition']==cond}
                base={int(r['seed']):float(r[metric]) for r in main if r['condition']=='baseline'}
                raw.append(p_exact([byseed[s]-base[s] for s in range(100,120)]))
        adjusted=holm(raw)
        for i,r in enumerate(out):
            require(r['metric']==('C' if i<9 else 'pci') and r['condition']==CONDITIONS[1+i%9],'Orden de contrastes R incorrecto')
            require(abs(float(r['p_raw'])-raw[i])<1e-11,f'p exacta difiere: {i} R={r["p_raw"]} Python={raw[i]}')
            require(abs(float(r['p_holm_18'])-adjusted[i])<1e-11,f'Holm difiere: {i}')
        with (dest/'H9_decision_conjunta.csv').open(newline='',encoding='utf-8') as f:joint=list(csv.DictReader(f))
        require(len(joint)==9,'R no produjo nueve decisiones conjuntas')
        for i,r in enumerate(joint):
            cond=CONDITIONS[i+1];require(r['condition']==cond,'Orden conjunto incorrecto')
            a=[x for x in out if x['condition']==cond]
            supported=all(float(x['p_holm_18'])<.05 and float(x['mean_delta'])<0 for x in a)
            require((r['joint_supported'].upper()=='TRUE')==supported,'Decisión conjunta R incorrecta')
    print('PASS: R contrastado contra implementación Python independiente (ceros, empates, signos, Holm, decisiones).')
    return True

def operational():
    require(shutil.which('Rscript'),'Rscript no instalado')
    usage=shutil.disk_usage(RESULTS)
    print('Espacio libre:',round(usage.free/1024**3,2),'GiB')
    require(usage.free>=5*1024**3,'Menos de 5 GiB libres: verificar capacidad antes de FULL')
    import importlib.metadata as md
    expected={'numpy':'1.26.4','scipy':'1.12.0','scikit-learn':'1.4.2'}
    for name,version in expected.items():require(md.version(name)==version,f'Entorno diferente: {name}={md.version(name)} esperado={version}')
    require(platform.python_version()=='3.11.7','Versión Python distinta a 3.11.7')
    print('PASS: Python y dependencias coinciden con el entorno auditado; R disponible.')

def preparar():
    files_ok();print('PASS: ejecutor, fuentes, protocolo, informe y auxiliares con SHA256 esperados')
    compare_historical() if INVENTORY.exists() else None
    if not INVENTORY.exists():
        files=snapshot();write_new(INVENTORY,{'_metadata':'Primera observación, NO certifica H1-H8 antes de esta fecha','files':files})
        print('AVISO: primera línea base H1-H8 creada, NO demuestra ausencia de cambios anteriores')
    test_R();operational()
    if PREP.exists():
        previous=load(PREP);require(previous.get('runner_sha256')==RUNNER_SHA,'Preparación anterior incompatible')
        print('Preparación previa registrada:',PREP)
    else:
        write_new(PREP,{'timestamp_utc':utc(),'status':'TECHNICAL_PREPARATION_PASS','runner_sha256':RUNNER_SHA,'draft_sha256':DRAFT_SHA,'audit_report_sha256':REPORT_SHA,'aux_sha256':AUX,'historical_inventory_sha256':sha(INVENTORY),'r_independent_test':'PASS','operational_check':'PASS','historical_limit':'La primera línea base NO prueba integridad histórica anterior','global_decision':'nine_per_intervention_primary; descriptive_family_synthesis; no posthoc binary global claim'})
    print('PREPARACIÓN SUPERADA. No se ha congelado ni ejecutado FULL.')

def autorizar():
    require(PREP.exists(),'Primero ejecutar preparar')
    files_ok();compare_historical();test_R();operational()
    require(load(PREP)['runner_sha256']==RUNNER_SHA,'Preparación inconsistente')
    require(not FROZEN.exists() and not APPROVAL.exists(),'Protocolo o aprobación ya existen; no sobrescribir')
    print('\nDECISIÓN CIENTÍFICA: 9 decisiones por intervención; síntesis descriptiva por familias; sin umbral global inventado.')
    print('H1-H8: la primera línea base no demuestra estado histórico anterior. FULL no reproduce datos clínicos históricos.')
    answer=input('Para APROBAR el protocolo y congelarlo, escribe exactamente AUTORIZO CONGELAR H9: ')
    require(answer=='AUTORIZO CONGELAR H9','Autorización no concedida')
    obj=load(DRAFT);obj['status']='FROZEN';obj['statistical_plan_frozen']=True
    obj['notes']='Congelado antes de FULL. Nueve decisiones primarias por intervención; síntesis descriptiva por familias, sin decisión binaria global post hoc. Reproducción computacional, no validación clínica de PCI.'
    write_new(FROZEN,obj)
    # Validador real, sin ejecutar simulaciones: importa el ejecutor en proceso aislado.
    code='import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);import H9_ejecutar_reproduccion_v3 as h;h.validate_protocol(sys.argv[2],h.CONDITIONS);print("VALIDADOR V3: PASS")'
    proc=subprocess.run([sys.executable,'-c',code,str(HERE),str(FROZEN)],capture_output=True,text=True)
    require(proc.returncode==0,'Protocolo congelado creado, pero validador falló: '+proc.stderr)
    write_new(APPROVAL,{'approved_utc':utc(),'approved_by':'confirmación interactiva del responsable','confirmation':'AUTORIZO CONGELAR H9','frozen_sha256':sha(FROZEN),'runner_sha256':RUNNER_SHA,'historical_inventory_sha256':sha(INVENTORY),'global_interpretation':'nueve decisiones confirmatorias por intervención, síntesis por familias; no decisión global binaria no especificada','limitations':['PCI proxy LZ76 no equivale al PCI clínico TMS-EEG','la línea base inicial no certifica el pasado de H1-H8']})
    print('PROTOCOLO CONGELADO:',FROZEN,'SHA256',sha(FROZEN));print('AUTORIZACIÓN REGISTRADA:',APPROVAL)

def ejecutar(run_id):
    require(run_id is not None,'Especificar --run-id único')
    require(APPROVAL.exists() and FROZEN.exists(),'Falta autorización o protocolo congelado')
    files_ok();compare_historical();operational()
    require(sha(FROZEN)==load(APPROVAL)['frozen_sha256'],'Protocolo congelado modificado')
    dest=RESULTS/('H9_Reproduccion_'+run_id)
    require(not dest.exists(),'Identificador de corrida ya utilizado; no sobrescribir')
    print('Se ejecutará FULL: 20 semillas, 10 condiciones, 300 entrenamiento, 60/amplitud, 40 PCI. Puede tardar mucho.')
    answer=input('Escribe exactamente EJECUTAR H9 FULL para iniciar la simulación real: ')
    require(answer=='EJECUTAR H9 FULL','Ejecución cancelada')
    cmd=[sys.executable,str(RUNNER),'--mode','full','--run-id',run_id,'--authorize-full','--protocol-file',str(FROZEN),'--audit-report',str(REPORT)]
    print('Ejecutando:', ' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=HERE,check=True)
    print('FULL terminó; ejecutar finalizar --run-id',run_id)

def finalizar(run_id):
    require(run_id is not None,'Especificar --run-id')
    require(APPROVAL.exists() and FROZEN.exists(),'Falta autorización')
    compare_historical()
    dest=RESULTS/('H9_Reproduccion_'+run_id)
    require(dest.is_dir(),'Corrida FULL no encontrada')
    require(load(dest/'run_metadata.json').get('status')=='COMPLETA','Corrida incompleta')
    subprocess.run([sys.executable,str(HERE/'H9_verificar_corrida.py'),str(dest)],cwd=HERE,check=True)
    require(load(dest/'run_metadata.json').get('protocol_sha256')==sha(FROZEN),'Protocolo de corrida no coincide')
    require(load(dest/'run_metadata.json').get('runner_sha256')==RUNNER_SHA,'Ejecutor de corrida no coincide')
    test_R()
    out=RESULTS/('H9_Analisis_'+run_id)
    require(not out.exists(),'Análisis ya existe; no sobrescribir')
    subprocess.run(['Rscript',str(HERE/'H9_analisis_inferencial.R'),str(dest),str(out)],cwd=HERE,check=True)
    with (out/'H9_decision_conjunta.csv').open(newline='',encoding='utf-8') as f:joint=list(csv.DictReader(f))
    require(len(joint)==9,'No se generaron nueve decisiones')
    print('\nRESULTADOS CONFIRMATORIOS POR INTERVENCIÓN (sin conclusión global inventada):')
    for r in joint:print(r['condition'],r['joint_supported'])
    print('CSV de inferencia:',out)
    print('AVISO: no equiparar PCI computacional LZ76 a PCI clínico TMS-EEG.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('fase',choices=['preparar','autorizar','ejecutar','finalizar','todo']);p.add_argument('--run-id');a=p.parse_args()
    try:
        {'preparar':lambda:preparar(),'autorizar':lambda:autorizar(),'ejecutar':lambda:ejecutar(a.run_id),'finalizar':lambda:finalizar(a.run_id),'todo':lambda:(preparar(),autorizar(),ejecutar(a.run_id),finalizar(a.run_id))}[a.fase]()
    except Exception as e:
        print('NO COMPLETADO:',type(e).__name__,str(e),file=sys.stderr);sys.exit(1)
if __name__=='__main__':main()
