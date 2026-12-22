"""Auditor H6 de solo lectura. Python 3.11; NumPy, PyTorch (modo completo).
No entrena, no modifica resultados, no contrasta hipótesis.
--documental: archivos agregados; --prueba: un caso por arquitectura;
sin opción: 120 archivos de pesos, 120 evaluaciones finales de desarrollo,
480 evaluaciones de desarrollo archivadas y 320 intervenciones reproducidas.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform, traceback
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / '02_Data' / 'H6'
PREFIX = 'H6_confirmatorio_'
COUNTS = dict(resultados=320, amplitud=3200, predicciones=192000,
              curvas=14520, seleccion=40, umbrales=80, desarrollo=480, patrones=20)
ARCHS = ('rnn','rnn_refinada'); SEEDS = range(700,720)
OFFSETS = (10000,20000,30000); STEPS = (1000,1500,2000,3000)
LEVELS = (.3,.5,.7,.8,.9,.95)
CONDS = ('baseline','ablate_3') + tuple(f'prune_{v}' for v in LEVELS)
PCOLS = [f'p{i}' for i in range(4)]
# Mismo entorno: diferencias de punto flotante, no tolerancia de etiquetas.
ATOL = 1e-7; RTOL = 1e-6; NLL_ATOL = 3e-6


def require(ok, msg):
    if not ok: raise RuntimeError(msg)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def readj(p): return json.loads(p.read_text(encoding='utf-8'))
def readc(p):
    with p.open(encoding='utf-8',newline='') as f:
        rd=csv.DictReader(f)
        require(rd.fieldnames and len(set(rd.fieldnames))==len(rd.fieldnames),f'Cabecera inválida {p}')
        rows=list(rd)
        require(all(None not in r and all(v is not None for v in r.values()) for r in rows),f'Fila irregular {p}')
        return rows


def writej(p,obj):
    with p.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def writec(p,rows,fields):
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def num(x): return None if x is None or x=='' else float(x)
def equal(a,b,atol=ATOL,rtol=RTOL):
    a,b=num(a),num(b)
    return a is None and b is None if a is None or b is None else bool(np.isfinite(a) and np.isfinite(b) and np.isclose(a,b,atol=atol,rtol=rtol))


def compare(actual,stored,context,atol=ATOL,rtol=RTOL):
    for k,v in actual.items():
        require(k in stored,f'{context}: falta {k}')
        tol=NLL_ATOL if 'nll' in k else atol
        require(equal(v,stored[k],tol,rtol),f'{context}: {k}: {v} != {stored[k]}')


def case(r): return r['arquitectura'],int(r['seed'])
def run(r): return (*case(r),int(r['init_seed']))
def cond(r): return (*case(r),r['condition'])
def dev(r): return (*run(r),int(r['step']))
def index(rows,key,expected,label):
    d={key(r):r for r in rows}
    require(len(d)==len(rows) and set(d)==set(expected),f'Claves incompletas/duplicadas: {label}')
    return d


def group(rows,key):
    d=defaultdict(list)
    for r in rows: d[key(r)].append(r)
    return d


def metrics(y,p):
    pred=p.argmax(1); cm=np.bincount(4*y+pred,minlength=16).reshape(4,4)
    recalls=[float(cm[i,i]/cm[i].sum()) if cm[i].sum() else None for i in range(4)]
    valid=all(r is not None for r in recalls)
    return dict(n=len(y),accuracy=float(np.mean(pred==y)),balanced_accuracy=float(np.mean(recalls)) if valid else None,
                recall_min=min(recalls) if valid else None,nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean()),
                **{f'recall_{i}':r for i,r in enumerate(recalls)},**{f'cm_{i}_{j}':int(cm[i,j]) for i in range(4) for j in range(4)})


def summary(y,p):
    g=metrics(y,p); s=metrics(y[-180:],p[-180:]); ok=g['accuracy']>=.8 and s['balanced_accuracy'] is not None and s['balanced_accuracy']>=.9 and s['recall_min']>=.8
    return dict(accuracy_global=g['accuracy'],balanced_accuracy_global=g['balanced_accuracy'],nll_global=g['nll'],accuracy_supraliminal=s['accuracy'],balanced_accuracy_supraliminal=s['balanced_accuracy'],recall_min_supraliminal=s['recall_min'],cumple=int(ok),**{f'recall_supraliminal_{i}':s[f'recall_{i}'] for i in range(4)},**{f'cm_sup_{i}_{j}':s[f'cm_{i}_{j}'] for i in range(4) for j in range(4)})


def decode(rows,amplitudes,context):
    rows=sorted(rows,key=lambda r:int(r['sample']))
    require([int(r['sample']) for r in rows]==list(range(600)),f'{context}: muestras')
    y=np.array([int(r['y_true']) for r in rows]); pred=np.array([int(r['y_pred']) for r in rows]); p=np.array([[float(r[k]) for k in PCOLS] for r in rows],dtype=np.float32)
    require(np.all((y>=0)&(y<4)) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and np.allclose(p.sum(1),1,atol=1e-6,rtol=0),f'{context}: probabilidades/etiquetas')
    require(np.array_equal(pred,p.argmax(1)),f'{context}: argmax')
    require(np.allclose([float(r['amplitude']) for r in rows],np.repeat(amplitudes,60),atol=1e-12,rtol=0),f'{context}: amplitudes')
    return y,p


def rank(r):
    def v(k): return -1 if num(r[k]) is None else float(r[k])
    return (int(r['cumple']),v('recall_min_supraliminal'),v('balanced_accuracy_supraliminal'),v('accuracy_global'),-float(r['nll_global']),-int(r['init_seed']))


def first(rows,metric,threshold):
    b=float(rows['baseline'][metric]); return next((f for f in LEVELS if float(rows[f'prune_{f}'][metric])/b<=threshold),None) if b>0 else None


def crossing(rows,t):
    c,a=first(rows,'C',t),first(rows,'accuracy',t)
    if min(float(rows['baseline'][k]) for k in ('C','accuracy'))<=0: order='baseline_invalido'
    elif c is None and a is None: order='sin_cruce'
    elif c is None: order='accuracy_primero'
    elif a is None: order='C_primero'
    elif c==a: order='simultaneo'
    else: order='C_primero' if c<a else 'accuracy_primero'
    return c,a,order


def manifest(directory,log,expected):
    p=directory/'manifest.json'; m=readj(p)
    require(set(m)==set(expected),f'Manifiesto inesperado {directory}')
    require({x.name for x in directory.iterdir() if x.is_file()}==set(m)|{'manifest.json'},f'Archivos inesperados {directory}')
    for n,h in m.items():
        q=directory/n; require(sha(q)==h,f'Hash distinto {q}')
    log.append(dict(archivo=str(directory),sha256=sha(p),tipo='manifest',ok=1))


def documentary(folder,log):
    path=lambda n:folder/(PREFIX+n)
    m=readj(path('metadata.json')); p=readj(path('protocolo.json')); a=readj(path('auditoria.json'))
    require(m['completed'] is True and m['audit_pass'] is True and a['passed'] is True and m['excluded_cases']==0 and m['source_hashes_unchanged'] is True,'Ejecución incompleta')
    require(m['hypothesis_confirmed'] is None and m['statistical_inference_pending'] is True,'Metadatos de inferencia inesperados')
    for k in ('prediction_metrics_reconstructed','labels_reproduced','selection_reconstructed','C_and_Cg_reconstructed','crossings_reconstructed','weights_counts_checked'):
        require(a[k] is True,f'Auditoría original: {k}')
    require(a['duplicates']==0 and a['n_cases']==40,'Auditoría original: casos/duplicados')
    for k,n in {'n_results':'resultados','n_amplitude_records':'amplitud','n_predictions':'predicciones','n_selections':'seleccion','n_thresholds':'umbrales','n_development_records':'desarrollo','n_curve_records':'curvas'}.items():
        require(a[k]==COUNTS[n],f'Auditoría original: {k}')
    require(m['counts']==COUNTS and (m['n_training_runs'],m['n_selected_models'],m['n_training_steps'])==(120,40,360000),'Metadatos incompatibles')
    require(p['architectures']==list(ARCHS) and p['seeds']==list(SEEDS) and p['initialization_offsets']==list(OFFSETS) and p['checkpoints']==list(STEPS) and p['training_steps']==3000 and p['pruning_levels']==[0.,*LEVELS] and p['n_per_amplitude']==60 and p['n_steps']==70 and p['d']==8 and p['reader']=='final' and p['test_offset']==2900000 and p['development_offset']==900000,'Protocolo incompatible')
    hashes={k+'.csv':v for k,v in m['output_sha256'].items()}; hashes.update({'protocolo.json':m['protocol_sha256'],'auditoria.json':m['audit_sha256']})
    require(set(hashes)=={k+'.csv' for k in COUNTS}|{'protocolo.json','auditoria.json'},'Lista de hashes incompleta')
    require(a['protocol_sha256']==m['protocol_sha256'],'Hash protocolo auditoría')
    for n,h in hashes.items():
        q=path(n); require(sha(q)==h,f'Hash distinto {q}'); log.append(dict(archivo=q.name,sha256=h,tipo='agregado',ok=1))
    log.append(dict(archivo=path('metadata.json').name,sha256=sha(path('metadata.json')),tipo='agregado',ok=1))
    T={k:readc(path(k+'.csv')) for k in COUNTS}
    for k,v in COUNTS.items(): require(len(T[k])==v,f'Recuento {k}')
    cases=[(a,s) for a in ARCHS for s in SEEDS]; runs=[(*k,k[1]+o) for k in cases for o in OFFSETS]; dk=[(*r,t) for r in runs for t in STEPS]; ck=[(*k,c) for k in cases for c in CONDS]
    R=index(T['resultados'],cond,ck,'resultados'); S=index(T['seleccion'],case,cases,'seleccion'); D=index(T['desarrollo'],dev,dk,'desarrollo'); U=index(T['umbrales'],lambda r:(*case(r),float(r['umbral_retencion'])),[(*k,t) for k in cases for t in (.9,.95)],'umbrales')
    G=group(T['predicciones'],cond); A=group(T['amplitud'],cond); V=group(T['curvas'],run)
    require(set(G)==set(A)==set(ck) and set(V)==set(runs),'Grupos incompletos')
    amplitudes=sorted({float(r['amplitude']) for r in T['amplitud']}); require(len(amplitudes)==10,'Amplitudes')
    labels={}; dev_pass=test_pass=0
    for k in cases:
        choices=[D[(*k,k[1]+o,3000)] for o in OFFSETS]; best=max(choices,key=rank); s=S[k]; init=int(best['init_seed'])
        compare(dict(init_seed=init,n_inicios=3,n_inicios_cumplen=sum(int(r['cumple']) for r in choices),desarrollo_cumple=int(best['cumple']),desarrollo_accuracy=best['accuracy_global'],desarrollo_balanced_sup=best['balanced_accuracy_supraliminal'],desarrollo_recall_min=best['recall_min_supraliminal']),s,str(k))
        compare(dict(test_cumple=R[(*k,'baseline')]['cumple'],test_accuracy_global=R[(*k,'baseline')]['accuracy_global']),s,str(k))
        dev_pass+=int(s['desarrollo_cumple']); test_pass+=int(s['test_cumple'])
        baseline_weights=int(R[(*k,'baseline')]['n_weights_baseline_active']); prev=baseline_weights
        for c in CONDS:
            key=(*k,c); row=R[key]; ar=sorted(A[key],key=lambda r:float(r['amplitude'])); require(len(ar)==10 and [float(r['amplitude']) for r in ar]==amplitudes,str(key)+' amplitudes')
            require(all(int(r['init_seed'])==init for r in [row,*ar,*G[key]]),str(key)+' inicio')
            fraction=float(c.split('_')[1]) if c.startswith('prune_') else 0.
            require(all(float(r['fraction_requested'])==fraction for r in [row,*ar,*G[key]]),str(key)+' fracción')
            y,prob=decode(G[key],amplitudes,key)
            require(np.array_equal(labels.setdefault(k[1],y),y),str(key)+' etiquetas comunes')
            compare(summary(y,prob),row,key); compare({'accuracy':summary(y,prob)['accuracy_supraliminal']},row,key)
            for i,r in enumerate(ar): compare(metrics(y[i*60:(i+1)*60],prob[i*60:(i+1)*60]),r,(key,i))
            comp=np.array([float(row[f'c{i}']) for i in range(1,6)]); require(np.isfinite(comp).all() and np.all((comp>=0)&(comp<=1)),str(key)+' componentes')
            compare(dict(C=comp.mean(),Cg=np.prod(comp)**.2),row,key,1e-12,1e-12)
            require(np.isfinite(float(row['phi'])) and float(row['phi'])>=0 and 0<=float(row['c1_ratio'])<=1,str(key)+' integración')
            remaining=int(row['n_weights_remaining']); require(0<=remaining<=baseline_weights<=int(row['n_weights_allowed']),str(key)+' pesos')
            compare(dict(n_weights_baseline_active=baseline_weights,n_weights_removed=baseline_weights-remaining,fraction_realized=(baseline_weights-remaining)/baseline_weights),row,key)
            if c=='baseline': require(remaining==baseline_weights,str(key)+' basal')
            if c.startswith('prune_'): require(remaining<=prev,str(key)+' monotonía pesos'); prev=remaining
        rows={c:R[(*k,c)] for c in CONDS}
        for t in (.9,.95):
            c,b,o=crossing(rows,t); r=U[(*k,t)]; compare(dict(primer_cruce_C=c,primer_cruce_accuracy=b),r,k); require(r['orden']==o,str(k)+' orden')
    require((dev_pass,test_pass)==(m['development_pass'],m['test_pass']),'Recuento aprendizaje')
    for key,rows in V.items():
        index(rows,lambda r:int(r['step']),[1,*range(25,3001,25)],key)
        for r in rows:
            step=int(r['step']); lr=.003 if step<=1000 else .0003+.5*(.003-.0003)*(1+math.cos(math.pi*(step-1000)/2000))
            compare(dict(lr=lr,loss_total=float(r['loss_class'])+.5*float(r['loss_value'])+float(r['loss_self'])),r,key)
            require(all(np.isfinite(float(r[n])) and float(r[n])>=0 for n in ('loss_class','loss_value','loss_self','grad_norm_before_clip')),str(key)+' curva')
    patterns=index(T['patrones'],lambda r:int(r['seed']),SEEDS,'patrones')
    for seed,r in patterns.items():
        pat=np.asarray(json.loads(r['patterns'])); require(pat.shape==(4,8) and np.isfinite(pat).all(),f'Patrones {seed}')
        distances=[]
        for i,j in combinations(range(4),2):
            dist=float(np.linalg.norm(pat[i]-pat[j])); distances.append(dist); compare({f'euclidean_{i}_{j}':dist,f'hamming_{i}_{j}':np.count_nonzero(pat[i]!=pat[j])},r,seed)
        compare(dict(n_classes=4,dimension=8,unique_patterns=len(np.unique(pat,axis=0)),minimum_pairwise_distance=min(distances),all_patterns_distinguishable=int(min(distances)>0)),r,seed)
    print('AUDITORÍA DOCUMENTAL SATISFACTORIA',flush=True)
    return p,T,R,S,D,G,A,V,patterns,amplitudes


def certificate(path,protocol,log):
    obj=readj(path)
    for k in ('passed','prior_audit_pass','recovery_test_pass','idempotence_test_pass','technical_pipeline_test_pass'):
        require(obj[k] is True,f'Certificado: {k}')
    require(obj['confirmatory_test_executed'] is False and obj['protocol']==protocol,'Certificado y protocolo final distintos')
    log.append(dict(archivo=str(path),sha256=sha(path),tipo='certificado_previo',ok=1))


def sources(protocol,folder,log):
    # Validar antes de importar módulos del experimento.
    expected=dict(protocol['source_hashes']); expected['h6_experimento_confirmatorio.py']=protocol['script_sha256']
    for n,h in expected.items():
        q=HERE/n; require(sha(q)==h,f'Fuente alterada: {q}')
        log.append(dict(archivo=str(q),sha256=h,tipo='fuente',ok=1))
    prior=folder.parent/'Validacion_Multi_Inicio_Independiente'
    for n,h in protocol['prior_hashes'].items():
        q=prior/n; require(sha(q)==h,f'Archivo de validación previa alterado: {q}')
        log.append(dict(archivo=str(q),sha256=h,tipo='validacion_previa',ok=1))


def compare_rows(actual,expected,context,key):
    # Las tablas agregadas se construyeron por concatenación de los CSV por caso.
    a={key(r):r for r in actual}; b={key(r):r for r in expected}
    require(len(a)==len(actual) and len(b)==len(expected) and a==b,f'{context}: copia agregada distinta')


def archived_eval(rows,amps,stored,amplitudes,y_expected,context):
    y,p=decode(rows,amplitudes,context)
    require(np.array_equal(y,y_expected),f'{context}: etiquetas regeneradas')
    compare(summary(y,p),stored,context)
    a=sorted(amps,key=lambda r:float(r['amplitude']))
    require(len(a)==10 and [float(r['amplitude']) for r in a]==list(amplitudes),f'{context}: amplitud')
    for i,r in enumerate(a):
        sl=slice(60*i,60*(i+1)); compare(metrics(y[sl],p[sl]),r,(context,i))
    return p


def restore(torch,construir,fijar_semilla,directory,arch,init):
    fijar_semilla(init)
    model=construir(arch,d=8,lectura='final')
    expected_buffers={k:v.clone() for k,v in model.named_buffers()}
    state=torch.load(directory/'pesos.pt',map_location='cpu',weights_only=True)
    require(isinstance(state,dict) and set(state)==set(model.state_dict()),f'{directory}: claves de pesos')
    for n,v in state.items():
        ref=model.state_dict()[n]
        require(torch.is_tensor(v) and v.shape==ref.shape and v.dtype==ref.dtype and torch.isfinite(v).all().item(),f'{directory}: tensor {n}')
    model.load_state_dict(state,strict=True)
    for n,v in model.named_buffers(): require(torch.equal(v,expected_buffers[n]),f'{directory}: buffer alterado {n}')
    model.eval()
    return model


def forward(torch,model,x,ablate=False,states=False):
    p=[]; z=[]; model.eval()
    with torch.no_grad():
        for i in range(0,len(x),120):
            out=model(torch.from_numpy(x[i:i+120]),ablate_gw=ablate)
            logits=out['logits']; require(torch.isfinite(logits).all().item(),'Logits no finitos')
            p.append(torch.softmax(logits,dim=-1).cpu().numpy())
            if states: z.append(out['states'].cpu().numpy())
    p=np.concatenate(p)
    require(p.shape==(600,4) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6,rtol=0),'Probabilidades reproducidas inválidas')
    if not states: return p,None
    z=np.concatenate(z); require(z.shape==(600,70,6,8) and np.isfinite(z).all(),'Estados reproducidos inválidos')
    if ablate: require(np.count_nonzero(z[:,:,2,:])==0,'M3 no anulado en toda la trayectoria')
    return p,z


def replay_prob(p,stored,context):
    delta=float(np.max(np.abs(p.astype(float)-stored.astype(float))))
    disagreements=int(np.count_nonzero(p.argmax(1)!=stored.argmax(1)))
    require(disagreements==0,f'{context}: {disagreements} clases distintas')
    require(np.allclose(p,stored,atol=ATOL,rtol=RTOL),f'{context}: probabilidades distintas, error máximo {delta}')
    return delta


def intervention(torch,model,condition):
    # Reconstrucción independiente de la intervención; no se invoca el experimento.
    import copy
    candidate=copy.deepcopy(model)
    mask=model.mask.detach().cpu().numpy().astype(bool)
    original=(model.W*model.mask).detach().cpu().numpy().copy()
    w=original.copy(); active=int(np.count_nonzero(original)); require(active>0,'W vacía')
    ablate=condition=='ablate_3'
    if condition.startswith('prune_'):
        fraction=float(condition.split('_')[1]); nz=np.abs(w[w!=0]); q=np.quantile(nz,fraction)
        w[(w!=0)&(np.abs(w)<q)]=0
    elif ablate:
        d=model.d; w[2*d:3*d,:]=0; w[:,2*d:3*d]=0
    require(np.count_nonzero(w[~mask])==0,'Conexiones fuera de máscara')
    if ablate: require(np.count_nonzero(w[16:24,:])+np.count_nonzero(w[:,16:24])==0,'M3 conectado')
    with torch.no_grad(): candidate.W.copy_(torch.as_tensor(w,dtype=candidate.W.dtype))
    n=int(np.count_nonzero(w))
    return candidate,w,ablate,dict(n_weights_allowed=int(mask.sum()),n_weights_baseline_active=active,n_weights_remaining=n,n_weights_removed=active-n,fraction_realized=(active-n)/active)


def replay(folder,data,mode,log,models,reproductions,progress):
    import torch, scipy, sklearn
    from h6_arquitecturas import construir
    from h6_experimento import fijar_semilla, preparar_patrones, conjunto_evaluacion, DATA_AMPLITUDES
    from cmodel import ModelConfig,index_components,prune_weights
    protocol,T,R,S,D,G,A,V,patterns,amplitudes=data
    env=protocol['environment']; actual=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,platform=platform.platform(),machine=platform.machine())
    for k,v in actual.items(): require(v==env[k],f'Entorno distinto: {k}: {v} != {env[k]}')
    fijar_semilla(0); require(torch.get_num_threads()==1,'Número de hilos distinto')
    require(np.array_equal(amplitudes,DATA_AMPLITUDES),'Amplitudes distintas de la fuente')
    keys=[(a,s) for a in ARCHS for s in (SEEDS if mode=='completo' else (700,))]
    if mode=='completo':
        for root in ('Checkpoints','Casos'):
            require({q.name for q in (folder/root).iterdir() if q.is_dir() and not q.name.startswith('.incomplete_')}=={f'{a}_{s}' for a,s in keys},f'Directorios inesperados {root}')
    for arch,seed in keys:
        k=(arch,seed); name=f'{arch}_{seed}'; case_dir=folder/'Casos'/name; checkpoint_root=folder/'Checkpoints'/name
        print(f'Auditando {name}',flush=True)
        require({q.name for q in checkpoint_root.iterdir() if q.is_dir() and not q.name.startswith('.incomplete_')}=={str(seed+o) for o in OFFSETS},f'{name}: inicializaciones archivadas')
        pat=preparar_patrones(8,seed)
        require(np.array_equal(pat,np.asarray(json.loads(patterns[seed]['patterns']))),f'{name}: patrones regenerados')
        xv,yv=conjunto_evaluacion(pat,seed+protocol['development_offset'],60,70)
        xt,yt=conjunto_evaluacion(pat,seed+protocol['test_offset'],60,70)
        init_chosen=int(S[k]['init_seed']); selected=None
        for off in OFFSETS:
            init=seed+off; rkey=(*k,init); directory=checkpoint_root/str(init)
            manifest(directory,log,('resultados.csv','amplitud.csv','predicciones.csv','curvas.csv','pesos.pt'))
            dr=readc(directory/'resultados.csv'); da=readc(directory/'amplitud.csv'); dp=readc(directory/'predicciones.csv'); cv=readc(directory/'curvas.csv')
            require((len(dr),len(da),len(dp),len(cv))==(4,40,2400,121),f'{rkey}: tamaños de desarrollo')
            compare_rows(dr,[D[(*rkey,t)] for t in STEPS],rkey,dev)
            compare_rows(cv,V[rkey],rkey,lambda r:(*run(r),int(r['step'])))
            require(all(run(r)==rkey and r['conjunto']=='desarrollo' for r in [*dr,*da,*dp]),f'{rkey}: identidad de desarrollo')
            pa=group(da,lambda r:int(r['step'])); pp=group(dp,lambda r:int(r['step'])); require(set(pa)==set(pp)==set(STEPS),f'{rkey}: pasos')
            for step in STEPS:
                old=archived_eval(pp[step],pa[step],D[(*rkey,step)],amplitudes,yv,(*rkey,step)); progress['development_predictions_checked']+=600
                if step==3000: final_prob=old
            model=restore(torch,construir,fijar_semilla,directory,arch,init)
            p,_=forward(torch,model,xv); delta=replay_prob(p,final_prob,(*rkey,'desarrollo_3000'))
            compare(summary(yv,p),D[(*rkey,3000)],rkey)
            models.append(dict(arquitectura=arch,seed=seed,init_seed=init,seleccionado=int(init==init_chosen),sha256_pesos=sha(directory/'pesos.pt'),max_error_prob_desarrollo=delta,predicciones_desarrollo_archivadas=2400,predicciones_desarrollo_reproducidas=600,ok=1))
            progress['models_checked']+=1; progress['development_predictions_replayed']+=600
            if init==init_chosen: selected=model
        require(selected is not None,f'{name}: selección no recuperada')
        manifest(case_dir,log,('seleccion.json','resultados.csv','amplitud.csv','predicciones.csv','umbrales.csv'))
        sel=readj(case_dir/'seleccion.json'); agg=S[k]
        require(case(sel)==k and set(sel)==set(agg)-{'test_cumple','test_accuracy_global'},f'{name}: selección de caso')
        compare({n:v for n,v in sel.items() if n!='arquitectura'},agg,name)
        compare_rows(readc(case_dir/'resultados.csv'),[R[(*k,c)] for c in CONDS],name,cond)
        compare_rows(readc(case_dir/'amplitud.csv'),[r for c in CONDS for r in A[(*k,c)]],name,lambda r:(*cond(r),float(r['amplitude'])))
        compare_rows(readc(case_dir/'predicciones.csv'),[r for c in CONDS for r in G[(*k,c)]],name,lambda r:(*cond(r),int(r['sample'])))
        compare_rows(readc(case_dir/'umbrales.csv'),[r for r in T['umbrales'] if case(r)==k],name,lambda r:(*case(r),float(r['umbral_retencion'])))
        pristine={n:v.clone() for n,v in selected.state_dict().items()}
        original=(selected.W*selected.mask).detach().cpu().numpy()
        for c in CONDS:
            key=(*k,c); row=R[key]
            candidate,w,ablate,counts=intervention(torch,selected,c)
            if c.startswith('prune_'): require(np.array_equal(w,prune_weights(original,float(c.split('_')[1]))),f'{key}: operador original de poda')
            compare(counts,row,key)
            y,old=decode(G[key],amplitudes,key); require(np.array_equal(y,yt),f'{key}: etiquetas test regeneradas')
            p,z=forward(torch,candidate,xt,ablate,True); delta=replay_prob(p,old,key)
            # Funciones matemáticas originales, no reimplementadas ni reajustadas.
            metric=index_components(z,w,ModelConfig(d=8,n_steps=70),seed=seed+protocol['test_offset']+700000)
            require(set(metric)=={'phi','c1','c1_ratio','c2','c3','c4','c5','C','Cg'},f'{key}: componentes esperados')
            compare(metric,row,key); s=summary(yt,p); compare(s,row,key); compare(dict(accuracy=s['accuracy_supraliminal']),row,key)
            for i,r in enumerate(sorted(A[key],key=lambda r:float(r['amplitude']))):
                sl=slice(i*60,(i+1)*60); compare(metrics(yt[sl],p[sl]),r,(key,i))
            for n,v in pristine.items(): require(torch.equal(selected.state_dict()[n],v),f'{key}: modelo original modificado')
            errors={f'error_{n}':abs(float(v)-float(row[n])) for n,v in metric.items()}
            reproductions.append(dict(arquitectura=arch,seed=seed,init_seed=init_chosen,condition=c,max_error_prob=delta,**errors,ok=1))
            progress['conditions_replayed']+=1; progress['test_predictions_replayed']+=600
            print(f'  {c}: C={metric["C"]:.9f}, error máximo p={delta:.3g}',flush=True)
        progress['cases_replayed']+=1
    return actual


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(); modes.add_argument('--documental',action='store_true'); modes.add_argument('--prueba','--verificar',dest='prueba',action='store_true')
    parser.add_argument('--entrada',type=Path,default=ROOT/'Confirmatorio'); parser.add_argument('--salida',type=Path,default=ROOT/'Auditoria_Confirmatoria')
    parser.add_argument('--certificado',type=Path,help='Ruta opcional al certificado previo (requerido en modo computacional)')
    args=parser.parse_args(); folder=args.entrada.resolve(); out=args.salida.resolve()
    require(folder.is_dir(),f'No existe la entrada: {folder}')
    require(out!=folder and not out.is_relative_to(folder) and not HERE.is_relative_to(out),'La salida debe estar separada de los originales y del código')
    mode='documental' if args.documental else 'prueba' if args.prueba else 'completo'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); dest=out/f'{mode}_{stamp}'; dest.mkdir(parents=True,exist_ok=False)
    log=[]; models=[]; reproductions=[]; incidents=[]
    progress=dict(models_checked=0,development_predictions_checked=0,development_predictions_replayed=0,conditions_replayed=0,test_predictions_replayed=0,cases_replayed=0)
    report=dict(mode=mode,passed=False,documental_pass=False,computational_pass=None,full_reproducibility_pass=False,started_utc=stamp,source=str(folder),output=str(dest),auditor_sha256=sha(Path(__file__).resolve()),tolerances=dict(atol=ATOL,rtol=RTOL,nll_atol=NLL_ATOL,label_disagreements_allowed=0),counts_documental={},progress=progress,hypothesis_confirmed=None,statistical_inference_pending=True,environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),machine=platform.machine()),limitations=['No se repite el entrenamiento.','Solo pesos finales disponibles; los pasos 1000, 1500 y 2000 se auditan desde las predicciones archivadas, no desde pesos históricos.','Se reutilizan las ecuaciones originales de cmodel.py; no constituye validación independiente de la teoría.','Una auditoría no establece respaldo estadístico de H6.'])
    status=1
    try:
        data=documentary(folder,log); protocol=data[0]; report['counts_documental']=COUNTS; report['protocol_sha256']=sha(folder/(PREFIX+'protocolo.json')); report['documental_pass']=True
        cert=args.certificado or folder.parent/'Control_Confirmatorio'/'H6_verificacion_previa.json'
        if cert.exists(): certificate(cert,protocol,log); report['certificate_match']=True
        elif mode!='documental' or args.certificado: raise FileNotFoundError(cert)
        else: report['certificate_match']=None
        if mode!='documental':
            sources(protocol,folder,log)
            report['computational_pass']=False
            report['environment']=replay(folder,data,mode,log,models,reproductions,progress)
            n=40 if mode=='completo' else 2
            expected=dict(models_checked=n*3,development_predictions_checked=n*3*2400,development_predictions_replayed=n*3*600,conditions_replayed=n*8,test_predictions_replayed=n*4800,cases_replayed=n)
            require(progress==expected,f'Cobertura computacional incompleta {progress}')
            report['computational_pass']=True; report['full_reproducibility_pass']=mode=='completo'
        # Revalidar todos los agregados y las fuentes después de la lectura.
        for r in log:
            q=folder/r['archivo'] if r['tipo']=='agregado' else Path(r['archivo'])
            if r['tipo']=='manifest':
                man=q/'manifest.json'; require(sha(man)==r['sha256'],f'Manifiesto cambió: {man}')
                for n,h in readj(man).items(): require(sha(q/n)==h,f'Archivo cambió: {q/n}')
            else: require(sha(q)==r['sha256'],f'Archivo cambió: {q}')
        report['passed']=True; status=0
    except (Exception,KeyboardInterrupt) as exc:
        report['full_reproducibility_pass']=False
        if report['computational_pass'] is not None: report['computational_pass']=False
        incidents.append(dict(tipo=type(exc).__name__,mensaje=str(exc) or 'Interrupción manual',detalle=traceback.format_exc()))
        print(incidents[-1]['detalle'],flush=True)
    finally:
        report['finished_utc']=datetime.now(timezone.utc).isoformat(); report['n_incidents']=len(incidents)
        writec(dest/'H6_auditoria_archivos.csv',log,['archivo','sha256','tipo','ok'])
        writec(dest/'H6_auditoria_modelos.csv',models,['arquitectura','seed','init_seed','seleccionado','sha256_pesos','max_error_prob_desarrollo','predicciones_desarrollo_archivadas','predicciones_desarrollo_reproducidas','ok'])
        writec(dest/'H6_auditoria_reproducibilidad.csv',reproductions,['arquitectura','seed','init_seed','condition','max_error_prob',*[f'error_{n}' for n in ('phi','c1','c1_ratio','c2','c3','c4','c5','C','Cg')],'ok'])
        writec(dest/'H6_auditoria_incidencias.csv',incidents,['tipo','mensaje','detalle'])
        report['output_sha256']={q.name:sha(q) for q in sorted(dest.glob('*.csv'))}
        writej(dest/'H6_auditoria_integral.json',report)
        print('AUDITORÍA '+('SATISFACTORIA' if report['passed'] else 'NO SATISFACTORIA')+' — '+mode.upper(),flush=True)
        print(f'Informe: {dest}',flush=True)
    return status

if __name__=='__main__':
    raise SystemExit(main())
