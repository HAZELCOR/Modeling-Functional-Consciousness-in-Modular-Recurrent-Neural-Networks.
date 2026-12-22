"""H6: diagnostico dirigido multi-inicio. Solo desarrollo, no confirmacion.
Guardar en 01_Python. No modifica fuentes, H1-H5, ecuaciones ni indice C.
python h6_diagnostico_multi_inicio.py --verificar
python h6_diagnostico_multi_inicio.py
"""
import argparse
import csv
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from h6_arquitecturas import construir
from h6_experimento import fijar_semilla, preparar_patrones, secuencias, conjunto_evaluacion, DATA_AMPLITUDES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT / '02_Data/H6/Diagnostico_Robustez_Convergencia'
OUT = ROOT / '02_Data/H6/Diagnostico_Multi_Inicio'
CASES = (('rnn',610), ('rnn',612), ('rnn_refinada',610))
OFFSETS = (10000,20000,30000)
STEPS = (1000,1500,2000,3000)
SOURCES = ('cmodel.py','deeprnn.py','h6_arquitecturas.py','h6_metricas.py','h6_experimento.py')
NAMP = 60

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
def save(p, rows):
    if not rows: raise ValueError('Sin filas: '+str(p))
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def save_json(p, data):
    with p.open('x',encoding='utf-8') as f: json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)

def data(seed):
    pat=preparar_patrones(8,seed)
    rng=np.random.default_rng(seed+400000)
    y=rng.integers(0,4,size=300); a=rng.uniform(0.,1.5,size=300)
    x=secuencias(y,a,pat,seed+400001,70)
    xv,yv=conjunto_evaluacion(pat,seed+900000,NAMP,70)
    return pat,rng,x,y,xv,yv

def verify():
    mp=PRIOR/'H6_robustez_metadata.json'
    meta=json.loads(mp.read_text(encoding='utf-8'))
    hashes={n:sha(HERE/n) for n in SOURCES}
    if hashes!=meta['sha256']: raise RuntimeError('Fuentes distintas del experimento anterior; no modificar los originales')
    expected={'reader':'final','balanced':True,'batch':32,'ntrain':300,'n_steps':70,'n_per_amplitude':60,'lr_initial':.003,'lr_min_decreasing':.0003,'training_steps_max':3000,'loss_weights':{'class':1.,'value':.5,'self':1.},'criteria':{'accuracy_global_min':.8,'balanced_accuracy_sup_min':.9,'recall_min_sup':.8}}
    for k,v in expected.items():
        if meta.get(k)!=v: raise RuntimeError('Protocolo historico incompatible: '+k)
    if not meta.get('historical_aggregate_match'): raise RuntimeError('Control historico no reproducido')
    rp=PRIOR/'H6_robustez_resultados.csv'; pp=PRIOR/'H6_robustez_predicciones.csv'
    rows=read(rp); preds=read(pp)
    selected=[r for r in rows if r['brazo']=='decreciente' and int(r['step'])==3000]
    if len(selected)!=10 or {(r['arquitectura'],int(r['seed'])) for r in selected if int(r['cumple'])==0}!=set(CASES): raise RuntimeError('Casos historicos no coinciden')
    baseline={}
    for arch,seed in CASES:
        _,_,_,_,_,yv=data(seed)
        old=sorted([r for r in preds if r['arquitectura']==arch and int(r['seed'])==seed and r['brazo']=='decreciente' and int(r['step'])==3000],key=lambda r:int(r['sample']))
        if len(old)!=600 or [int(r['sample']) for r in old]!=list(range(600)) or not np.array_equal(yv,[int(r['y_true']) for r in old]) or not np.allclose([float(r['amplitude']) for r in old],np.repeat(DATA_AMPLITUDES,NAMP),atol=1e-12,rtol=0): raise RuntimeError('Validacion historica distinta')
        p=np.array([[float(r[f'p{k}']) for k in range(4)] for r in old]); m=summary(yv,p)
        oldrow=next(r for r in selected if r['arquitectura']==arch and int(r['seed'])==seed)
        for k in ('accuracy_global','balanced_accuracy_supraliminal','recall_min_supraliminal','cumple'):
            if not np.isclose(m[k],float(oldrow[k]),atol=1e-10,rtol=0): raise RuntimeError('Resultado historico inconsistente: '+k)
        baseline[(arch,seed)]=m
    return hashes,baseline,{p.name:sha(p) for p in (mp,rp,pp)}

def predict(model,x):
    model.eval(); ps=[]
    with torch.no_grad():
        for i in range(0,len(x),120):
            logits=model(torch.from_numpy(x[i:i+120]))['logits']
            if not torch.isfinite(logits).all(): raise RuntimeError('Logits no finitos')
            ps.append(torch.softmax(logits,dim=-1).cpu().numpy())
    p=np.concatenate(ps)
    if not np.allclose(p.sum(1),1.,atol=1e-6,rtol=0): raise RuntimeError('Probabilidades invalidas')
    return p

def metrics(y,p):
    pred=p.argmax(1); cm=np.zeros((4,4),dtype=int); np.add.at(cm,(y,pred),1)
    n=cm.sum(1); recalls=[float(cm[k,k]/n[k]) if n[k] else None for k in range(4)]
    return dict(n=len(y),accuracy=float(np.mean(pred==y)),balanced_accuracy=float(np.mean(recalls)) if all(v is not None for v in recalls) else None,recall_min=min(recalls) if all(v is not None for v in recalls) else None,nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean()),**{f'recall_{k}':v for k,v in enumerate(recalls)},**{f'cm_{i}_{j}':int(cm[i,j]) for i in range(4) for j in range(4)})

def summary(y,p):
    a=metrics(y,p); s=metrics(y[-180:],p[-180:]); ok=a['accuracy']>=.8 and s['balanced_accuracy'] is not None and s['balanced_accuracy']>=.9 and s['recall_min']>=.8
    return dict(accuracy_global=a['accuracy'],balanced_accuracy_global=a['balanced_accuracy'],nll_global=a['nll'],accuracy_supraliminal=s['accuracy'],balanced_accuracy_supraliminal=s['balanced_accuracy'],recall_min_supraliminal=s['recall_min'],cumple=int(ok),**{f'recall_supraliminal_{k}':s[f'recall_{k}'] for k in range(4)},**{f'cm_sup_{i}_{j}':s[f'cm_{i}_{j}'] for i in range(4) for j in range(4)})

def evaluate(model,x,y,tag,results,amps,preds):
    p=predict(model,x); row=dict(**tag,**summary(y,p)); results.append(row)
    for i,a in enumerate(DATA_AMPLITUDES):
        sl=slice(i*NAMP,(i+1)*NAMP); amps.append(dict(**tag,amplitude=a,**metrics(y[sl],p[sl])))
    for i in range(len(y)):
        preds.append(dict(**tag,sample=i,amplitude=DATA_AMPLITUDES[i//NAMP],y_true=int(y[i]),y_pred=int(p[i].argmax()),**{f'p{k}':float(p[i,k]) for k in range(4)}))
    return row

def lr_at(k): return .003 if k<=1000 else .0003+.5*(.003-.0003)*(1+math.cos(math.pi*(k-1000)/2000))

def train(arch,seed,init,stop,checkpoints):
    # Solo cambia la inicializacion. RNG de datos y minilotes permanece identico.
    fijar_semilla(init); model=construir(arch,d=8,lectura='final')
    _,rng,x,y,xv,yv=data(seed); xx=torch.from_numpy(x); yy=torch.from_numpy(y)
    partitions=[np.flatnonzero(y==c) for c in range(4)]
    if any(not len(p) for p in partitions): raise RuntimeError('Falta clase de entrenamiento')
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    tag=dict(arquitectura=arch,seed=seed,init_seed=init)
    results=[]; amps=[]; preds=[]; curves=[]
    for k in range(1,stop+1):
        model.train(); lr=lr_at(k)
        for g in opt.param_groups: g['lr']=lr
        ix=np.concatenate([rng.choice(p,size=8,replace=True) for p in partitions]); rng.shuffle(ix)
        out=model(xx[ix]); ce=F.cross_entropy(out['logits'],yy[ix]); val=F.mse_loss(out['value'],yy[ix].float()/3.); sl=F.mse_loss(out['self_pred'],out['self_target']); loss=ce+.5*val+sl
        if not torch.isfinite(loss): raise RuntimeError('Perdida no finita')
        opt.zero_grad(set_to_none=True); loss.backward(); norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.).detach().item())
        if not np.isfinite(norm): raise RuntimeError('Gradiente no finito')
        opt.step()
        if k==1 or k%25==0 or k==stop: curves.append(dict(**tag,step=k,lr=lr,loss_total=float(loss.detach()),loss_class=float(ce.detach()),loss_value=float(val.detach()),loss_self=float(sl.detach()),grad_norm_before_clip=norm))
        if k in checkpoints:
            r=evaluate(model,xv,yv,dict(**tag,step=k,conjunto='desarrollo'),results,amps,preds)
            print(f'  paso={k} acc={r["accuracy_global"]:.4f} balanced_sup={r["balanced_accuracy_supraliminal"]} recall_min={r["recall_min_supraliminal"]} cumple={r["cumple"]}',flush=True)
        elif k%250==0: print(f'  paso={k}/{stop}',flush=True)
    return model,results,amps,preds,curves

def rank(row):
    # Regla fija: cumplir primero, luego sensibilidad minima, balance, exactitud, NLL, semilla menor.
    return (row['cumple'],row['recall_min_supraliminal'] if row['recall_min_supraliminal'] is not None else -1,row['balanced_accuracy_supraliminal'] if row['balanced_accuracy_supraliminal'] is not None else -1,row['accuracy_global'],-row['nll_global'],-row['init_seed'])

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--verificar',action='store_true',help='Prueba corta sin escribir resultados ni ejecutar el experimento'); args=parser.parse_args()
    hashes,baseline,prior_hashes=verify()
    if args.verificar:
        for arch,seed in (CASES[0],CASES[-1]):
            m,r,a,p,c=train(arch,seed,seed+OFFSETS[0],2,(2,))
            assert (len(r),len(a),len(p),len(c))==(1,10,600,2)
        print('Verificacion reducida correcta. No se han escrito resultados.',flush=True); return
    if OUT.exists() and any(OUT.iterdir()): raise FileExistsError(f'No se sobrescriben resultados: {OUT}. Archivar carpeta antes de repetir.')
    OUT.mkdir(parents=True,exist_ok=True)
    save_json(OUT/'H6_multi_inicio_protocolo.json',dict(hypothesis='H6',etapa='desarrollo_dirigido',created_utc=datetime.now(timezone.utc).isoformat(),cases=CASES,init_offsets=OFFSETS,checkpoints=STEPS,sha256=hashes,script_sha256=sha(Path(__file__)),prior_sha256=prior_hashes,versions=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__),selection='solo paso 3000; cumplir, recall minimo sup, balance sup, exactitud global, menor NLL, menor init_seed',development_offset=900000,holdout_offset=1900000,criteria=dict(accuracy_global=.8,balanced_accuracy_sup=.9,recall_min_sup=.8),notes=['No test final ni C; no ablacion ni poda.','Mismos patrones, entrenamiento y lotes; solo cambia inicializacion.','Nueve entrenamientos completos, sin descartar fracasos.','Holdout de desarrollo nuevo solo para el seleccionado por caso; no confirmatorio.']))
    results=[]; amps=[]; preds=[]; curves=[]; selections=[]
    for arch,seed in CASES:
        candidates=[]; models={}
        for offset in OFFSETS:
            init=seed+offset; print(f'Entrenando {arch} datos={seed} inicio={init}',flush=True)
            model,r,a,p,c=train(arch,seed,init,3000,STEPS)
            models[init]=model; candidates.append(r[-1]); results.extend(r); amps.extend(a); preds.extend(p); curves.extend(c)
            # Persistencia incremental: no perder un entrenamiento terminado si otro falla.
            run=OUT/f'{arch}_{seed}_{init}'; run.mkdir()
            for name,rows in [('resultados',r),('amplitud',a),('predicciones',p),('curvas',c)]: save(run/f'{name}.csv',rows)
            torch.save(model.state_dict(),run/'pesos.pt')
        chosen=max(candidates,key=rank); init=chosen['init_seed']; pat=preparar_patrones(8,seed)
        xh,yh=conjunto_evaluacion(pat,seed+1900000,NAMP,70)
        hold=evaluate(models[init],xh,yh,dict(arquitectura=arch,seed=seed,init_seed=init,step=3000,conjunto='holdout_desarrollo'),results,amps,preds)
        selections.append(dict(arquitectura=arch,seed=seed,init_seed=init,n_inicios=3,baseline_accuracy=baseline[(arch,seed)]['accuracy_global'],baseline_cumple=baseline[(arch,seed)]['cumple'],desarrollo_accuracy=chosen['accuracy_global'],desarrollo_balanced_sup=chosen['balanced_accuracy_supraliminal'],desarrollo_recall_min=chosen['recall_min_supraliminal'],desarrollo_cumple=chosen['cumple'],holdout_accuracy=hold['accuracy_global'],holdout_balanced_sup=hold['balanced_accuracy_supraliminal'],holdout_recall_min=hold['recall_min_supraliminal'],holdout_cumple=hold['cumple']))
        print('Seleccion y holdout:',selections[-1],flush=True)
    assert [len(v) for v in (results,amps,preds,curves,selections)]==[39,390,23400,1089,3]
    for name,rows in [('resultados',results),('amplitud',amps),('predicciones',preds),('curvas',curves),('seleccion',selections)]: save(OUT/f'H6_multi_inicio_{name}.csv',rows)
    save_json(OUT/'H6_multi_inicio_metadata.json',dict(completed=True,n_runs=9,n_cases=3,holdout_pass=sum(r['holdout_cumple'] for r in selections),development_pass=sum(r['desarrollo_cumple'] for r in selections),protocol_sha256=sha(OUT/'H6_multi_inicio_protocolo.json'),source_hashes_unchanged=all(sha(HERE/n)==h for n,h in hashes.items())))
    print(f'Resultados guardados en: {OUT}',flush=True)

if __name__=='__main__': main()
