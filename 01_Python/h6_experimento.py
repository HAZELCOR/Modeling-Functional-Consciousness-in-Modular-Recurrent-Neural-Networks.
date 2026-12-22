"""H6 - experimento reproducible de entrenamiento por gradiente, ablación y poda.

Códigos .py: 01_Python/. CSV/JSON: 02_Data/H6/<etapa>/.
NO genera imágenes. La inferencia confirmatoria exige congelar primero el protocolo.
Ejemplos desde la raíz Proyecto_IEEE:
    python 01_Python/h6_experimento.py --etapa piloto --semillas 1 --pasos 3
    python 01_Python/h6_experimento.py --etapa confirmacion --semillas 20 --pasos 500
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import platform
import random
import collections
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from h6_arquitecturas import construir, ARQUITECTURAS
from h6_metricas import evaluar_c
from cmodel import make_patterns

PODE = (0., .30, .50, .70, .80, .90, .95)
DATA_AMPLITUDES = tuple(float(v) for v in np.linspace(0., 1., 10))
CSV_FIELDS = ('etapa','arquitectura','seed','condition','fraction_requested','fraction_realized',
              'brazo','lectura','ntrain','n_per_amplitude','steps_train','n_steps','loss_final',
              'accuracy','phi','c1','c2','c3','c4','c5','C','Cg')


def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def preparar_patrones(d, seed):
    return make_patterns(d, seed+500).astype(np.float32)


def secuencias(labels, amplitudes, patterns, seed, n_steps=70, noise_sd=.02):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    amplitudes = np.asarray(amplitudes, dtype=np.float32)
    d=patterns.shape[1]
    seq=rng.normal(0.,noise_sd,size=(len(labels),n_steps,d)).astype(np.float32)
    seq[:,10:15,:]+=amplitudes[:,None,None]*patterns[labels,None,:]
    return seq


def conjunto_evaluacion(patterns, seed, n_per_amp, n_steps):
    rng=np.random.default_rng(seed+600000)
    labels=[];amplitudes=[]
    for amp in DATA_AMPLITUDES:
        labels.extend(rng.integers(0,4,size=n_per_amp).tolist())
        amplitudes.extend([amp]*n_per_amp)
    labels=np.asarray(labels,dtype=np.int64)
    return secuencias(labels,amplitudes,patterns,seed+600001,n_steps),labels


def diagnostico_predicciones(model, x, y, *, n_per_amplitud=None):
    """Diagnóstico sin intervenir el modelo; no sirve como contraste H6."""
    model.eval()
    probs=[];preds=[]
    with torch.no_grad():
        for i in range(0,len(y),120):
            logits=model(torch.from_numpy(x[i:i+120]))['logits']
            if not torch.isfinite(logits).all():
                raise RuntimeError('Logits no finitos en validación')
            probs.append(torch.softmax(logits,dim=-1).cpu().numpy())
            preds.append(logits.argmax(dim=-1).cpu().numpy())
    probs=np.concatenate(probs)
    pred=np.concatenate(preds)
    mat=np.zeros((4,4),dtype=int)
    for real, predicted in zip(y,pred): mat[int(real),int(predicted)]+=1
    counts=np.bincount(pred,minlength=4)
    accuracy=float(np.mean(pred==y))
    classes=np.bincount(y,minlength=4)
    by_amp={}
    if n_per_amplitud is not None:
        for i,a in enumerate(DATA_AMPLITUDES):
            ys=y[i*n_per_amplitud:(i+1)*n_per_amplitud]
            pp=pred[i*n_per_amplitud:(i+1)*n_per_amplitud]
            by_amp[str(a)]= {'accuracy':float(np.mean(pp==ys)), 'n':len(ys),
                            'class_counts':np.bincount(ys,minlength=4).tolist()}
    probs_true=probs[np.arange(len(y)), y]
    per_class=[]
    for cls in range(4):
        ix=(y==cls)
        per_class.append({'class':cls,'n':int(ix.sum()),
                          'recall':float((pred[ix]==cls).mean()) if ix.any() else None,
                          'mean_probability_true':float(probs[ix,cls].mean()) if ix.any() else None,
                          'mean_nll':float(-np.log(np.maximum(probs[ix,cls],1e-12)).mean()) if ix.any() else None,
                          'mean_probabilities':[float(v) for v in probs[ix].mean(axis=0)] if ix.any() else None})
    return {'accuracy':accuracy,'n':len(y),'real_counts':classes.tolist(),
            'per_class':per_class,'mean_negative_log_likelihood':float(-np.log(np.maximum(probs_true,1e-12)).mean()),
            'pred_counts':counts.tolist(),'confusion':mat.tolist(),
            'mean_max_probability':float(probs.max(axis=1).mean()),
            'logit_variation_proxy':float(np.std(probs,axis=0).mean()),
            'by_amplitude':by_amp}


def auditar_patrones(patterns):
    """Verifica distinguibilidad sin alterar patrones, etiquetas o ecuaciones."""
    a=np.asarray(patterns,dtype=np.float64)
    distances=np.linalg.norm(a[:,None,:]-a[None,:,:],axis=-1)
    hamming=(a[:,None,:]!=a[None,:,:]).sum(axis=-1)
    off=distances[np.triu_indices(4,1)]
    return {'n_classes':len(a),'dimension':a.shape[1],
            'unique_patterns':len(np.unique(a,axis=0)),
            'minimum_pairwise_distance':float(off.min()),
            'euclidean_distances':distances.tolist(),
            'hamming_distances':hamming.astype(int).tolist(),
            'zero_amplitude_has_no_label_signal':True}


def diagnosticar_gradientes(model, x, y):
    """Gradientes de cada pérdida por separado sobre los mismos ejemplos.

    No realiza optimización ni modifica parámetros; cada magnitud NO es
    una prueba causal del efecto del término sobre la clasificación.
    """
    import torch.nn.functional as F
    xx=torch.from_numpy(x[:min(32,len(x))]); yy=torch.from_numpy(y[:len(xx)])
    model.eval()
    out=model(xx)
    losses={'class':F.cross_entropy(out['logits'],yy),
            'value':F.mse_loss(out['value'],yy.float()/3.),
            'self':F.mse_loss(out['self_pred'],out['self_target'])}
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    results={}
    for name,loss in losses.items():
        grads=torch.autograd.grad(loss,[p for _,p in params],retain_graph=True,allow_unused=True)
        total=sum(float(torch.sum(g.detach()**2)) for g in grads if g is not None)
        recurrence=sum(float(torch.sum(g.detach()**2)) for (n,_),g in zip(params,grads) if g is not None and (n=='W' or n.endswith('.W')))
        results[name]={'loss':float(loss.detach()),'total_grad_norm':total**.5,
                       'recurrent_W_grad_norm':recurrence**.5}
    return results


def estimar_refinamiento(model, x):
    """Proxy diagnóstica de contribución local, NO es un c4 corregido."""
    base=model.base if hasattr(model,'base') else model
    if not hasattr(base,'local2'):
        return None
    with torch.no_grad():
        states=base(torch.from_numpy(x[:min(len(x),32)]))['states']
        delta=base.refine_scale*torch.tanh(base.local2(torch.tanh(base.local1(states))))
        return {'ratio_norm_delta_states':float(delta.norm()/(states.norm()+1e-12)),
                'mean_abs_delta':float(delta.abs().mean()),
                'c4_original_excludes_local':True,
                'notice':'proxy de activación local, no flujo E/I ni corrección de c4'}


def entrenar(model,patterns,seed,pasos=500,batch=32,ntrain=300,n_steps=70,lr=.003,
            *,log=None, intervalo=25, lambda_v=.5, lambda_s=1., retornar_dataset=False, lotes_equilibrados=False):
    """Entrena y registra señales de diagnóstico sin acceder al conjunto de test."""
    import torch.nn.functional as F
    rng=np.random.default_rng(seed+400000)
    labels=rng.integers(0,4,size=ntrain)
    amps=rng.uniform(0.,1.5,size=ntrain)
    x=secuencias(labels,amps,patterns,seed+400001,n_steps)
    xx=torch.from_numpy(x); yy=torch.from_numpy(labels)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    model.train()
    ultimo=float('nan')
    if log is not None: log.clear()
    for k in range(pasos):
        if lotes_equilibrados:
            size=min(batch,ntrain)
            if size<4: raise ValueError('Lotes equilibrados requieren batch>=4')
            counts=np.full(4,size//4,dtype=int)
            counts[:size%4]+=1
            partitions=[np.flatnonzero(labels==c) for c in range(4)]
            if any(not len(part) for part in partitions):
                raise ValueError('No hay ejemplos de las cuatro clases en entrenamiento')
            indices=np.concatenate([rng.choice(partitions[c],size=int(counts[c]),replace=True) for c in range(4)])
            rng.shuffle(indices)
        else:
            indices=rng.integers(0,ntrain,size=min(batch,ntrain))
        result=model(xx[indices])
        ce=F.cross_entropy(result['logits'],yy[indices])
        value_target=yy[indices].float()/3.
        val=F.mse_loss(result['value'],value_target)
        self_loss=F.mse_loss(result['self_pred'],result['self_target'])
        loss=ce+lambda_v*val+lambda_s*self_loss
        if not torch.isfinite(loss):raise RuntimeError(f'Pérdida no finita en el paso {k+1}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.).detach().item())
        if not np.isfinite(norm):raise RuntimeError(f'Gradiente no finito en paso {k+1}')
        if log is not None and (k==0 or (k+1)%intervalo==0 or k==pasos-1):
            pred=result['logits'].argmax(dim=-1)
            log.append({'step':k+1,'loss_total':float(loss.detach()),
                        'loss_class':float(ce.detach()),'loss_value':float(val.detach()),
                        'loss_self':float(self_loss.detach()),'grad_norm_before_clip':norm,
                        'accuracy_batch':float((pred==yy[indices]).float().mean().item()),
                        'refine_weight_norm':float(model.local2.weight.detach().norm()) if getattr(model,'local2',None) is not None else 0.})
        opt.step()
        ultimo=float(loss.detach().item())
    model.eval()
    return (ultimo, x, labels) if retornar_dataset else ultimo

def poda_w_global(model, fraction):
    """Poda NO acumulativa de W, por magnitud, entre los pesos permitidos por máscara.

    No toca capas de lectura ni refinamiento: correspondencia con poda de W en H5.
    Escoge exactamente round(fraction*n_activos) pesos; desempate estable.
    """
    if not 0. <= fraction < 1.:
        raise ValueError('Fracción fuera de [0,1)')
    with torch.no_grad():
        m=model.mask.bool()
        flat_allowed=torch.nonzero(m.reshape(-1),as_tuple=False).reshape(-1)
        fw=model.W.reshape(-1)
        # Evitar que posibles ceros preexistentes inflen el conteo.
        active=flat_allowed[fw[flat_allowed]!=0]
        k=int(round(float(fraction)*active.numel()))
        order=np.argsort(np.abs(fw[active].detach().cpu().numpy()),kind='stable')
        to_remove=active[torch.as_tensor(order[:k],dtype=torch.long)]
        fw[to_remove]=0.
        remaining=int((fw[flat_allowed]!=0).sum().item())
        realized=1.-remaining/len(flat_allowed)
    return realized


def evaluar(model,x,y,seed,ablate=False,batch_size=120):
    s=[];correct=0
    model.eval()
    with torch.no_grad():
        for start in range(0,len(y),batch_size):
            end=min(len(y),start+batch_size)
            out=model(torch.from_numpy(x[start:end]),ablate_gw=ablate)
            correct+=int((out['logits'].argmax(dim=-1).cpu().numpy()==y[start:end]).sum())
            s.append(out['states'].cpu().numpy())
    states=np.concatenate(s,axis=0)
    ret=evaluar_c(states,model,seed=seed+700000,ablate_gw=ablate)
    ret['accuracy']=correct/len(y)
    return ret


def sha256(p):
    if not p.exists():
        return None
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def parsear():
    p=argparse.ArgumentParser(description='H6: entrenamiento temporal, ablación y poda')
    p.add_argument('--etapa',choices=['piloto','confirmacion'],default='piloto')
    p.add_argument('--semillas',type=int,default=None)
    p.add_argument('--semilla-inicial',type=int,default=None)
    p.add_argument('--pasos',type=int,default=None)
    p.add_argument('--ntrain',type=int,default=300)
    p.add_argument('--n-per-amplitud',type=int,default=60)
    p.add_argument('--n-steps',type=int,default=70)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--arquitecturas',nargs='+',choices=ARQUITECTURAS,default=list(ARQUITECTURAS))
    p.add_argument('--salida',type=Path,default=None)
    p.add_argument('--solo-diagnostico',action='store_true',help='Solo aprendizaje basal: sin ablación ni poda')
    p.add_argument('--intervalo-log',type=int,default=25)
    p.add_argument('--lambda-v',type=float,default=.5)
    p.add_argument('--lambda-s',type=float,default=1.)
    p.add_argument('--lectura',choices=['final','ventana'],default='final',
                   help='final: original; ventana: lector temporal alternativo exploratorio')
    p.add_argument('--lotes-equilibrados',action='store_true',
                   help='Minilotes estratificados por las cuatro clases; opción exploratoria')
    p.add_argument('--comparar-perdidas',action='store_true',
                   help='Comparar entrenamiento original con solo clasificación, desde idéntica inicialización')
    return p.parse_args()


def main():
    args=parsear()
    if args.etapa=='confirmacion' and (args.comparar_perdidas or args.lectura!='final' or args.lotes_equilibrados):
        raise ValueError('Diseño alternativo requiere preregistro; usar --etapa piloto')
    n=args.semillas if args.semillas is not None else (2 if args.etapa=='piloto' else 20)
    first=args.semilla_inicial if args.semilla_inicial is not None else (600 if args.etapa=='piloto' else 700)
    pasos=args.pasos if args.pasos is not None else (10 if args.etapa=='piloto' else 500)
    if n<1 or pasos<1 or args.ntrain<4 or args.n_per_amplitud<2 or args.n_steps<16 or args.intervalo_log<1 or args.lambda_v<0 or args.lambda_s<0:
        raise ValueError('Número de semillas, entrenamiento o pasos inválido')
    raiz=Path(__file__).resolve().parent.parent
    salida=args.salida or raiz/'02_Data'/'H6'/('Prueba_Base' if args.etapa=='piloto' else 'H6_Confirmacion_Independiente')
    csv_path=salida/'H6_resultados.csv'; meta_path=salida/'H6_metadata.json'
    diag_path=salida/'H6_diagnostico_aprendizaje.json'
    curve_path=salida/'H6_curvas_entrenamiento.csv'
    if any(p.exists() for p in (csv_path,meta_path,diag_path,curve_path)):
        raise FileExistsError(f'No se sobrescriben resultados: {salida}. Cambia --salida o archiva la ejecución previa.')
    salida.mkdir(parents=True,exist_ok=True)
    semillas=list(range(first,first+n))
    rows=[]
    diagnostics=[]
    curves=[]
    # La comparación de pérdida es un brazo exploratorio, no inferencia H6.
    arms=[('original',args.lambda_v,args.lambda_s)]
    if args.comparar_perdidas:
        if not args.solo_diagnostico:
            raise ValueError('--comparar-perdidas requiere --solo-diagnostico')
        arms.append(('solo_clasificacion',0.,0.))
    for arch in args.arquitecturas:
      for arm,weight_v,weight_s in arms:
        for seed in semillas:
            fijar_semilla(seed)
            model=construir(arch,d=8,lectura=args.lectura)
            patterns=preparar_patrones(8,seed)
            print(f'Entrenando {arch}, brazo={arm}, semilla={seed}, pasos={pasos}',flush=True)
            trace=[]
            loss,train_x,train_y=entrenar(model,patterns,seed,pasos,args.batch,args.ntrain,args.n_steps,args.lr,
                         log=trace,intervalo=args.intervalo_log,lambda_v=weight_v,lambda_s=weight_s,
                         retornar_dataset=True,lotes_equilibrados=args.lotes_equilibrados)
            curves.extend(dict(arquitectura=arch,brazo=arm,seed=seed,**v) for v in trace)
            x,y=conjunto_evaluacion(patterns,seed,args.n_per_amplitud,args.n_steps)
            # Entrenamiento: datos exactos con que se ajustó el modelo.
            train_diag=diagnostico_predicciones(model,train_x,train_y)
            # Validación: distinto ruido, nuevas clases y amplitudes.
            valid_x,valid_y=conjunto_evaluacion(patterns,seed+900000,args.n_per_amplitud,args.n_steps)
            valid_diag=diagnostico_predicciones(model,valid_x,valid_y,n_per_amplitud=args.n_per_amplitud)
            test_diag=diagnostico_predicciones(model,x,y,n_per_amplitud=args.n_per_amplitud)
            diagnostics.append({'arquitectura':arch,'brazo':arm,'seed':seed,'lectura':args.lectura,
                                'train':train_diag,'validation':valid_diag,'test':test_diag,
                                **test_diag,
                                'patterns':auditar_patrones(patterns),
                                'loss_gradients': diagnosticar_gradientes(model,train_x,train_y),
                                'c4_status': 'incompleto para pesos locales refinados' if arch=='rnn_refinada' else 'W recurrente',
                                'local_relative_activity_proxy': estimar_refinamiento(model,train_x)})
            print(f'  Train={train_diag["accuracy"]:.4f} Valid={valid_diag["accuracy"]:.4f} Test={test_diag["accuracy"]:.4f} pred={test_diag["pred_counts"]}',flush=True)
            casos=[('baseline',0.,False)]
            if not args.solo_diagnostico:
                casos += [(f'prune_{f}',f,False) for f in PODE[1:]] + [('ablate_3',0.,True)]
            for condition,fraction,ablate in casos:
                candidate=copy.deepcopy(model)
                realized=poda_w_global(candidate,fraction) if fraction else 0.
                metrics=evaluar(candidate,x,y,seed,ablate=ablate)
                row=dict(etapa=args.etapa,arquitectura=arch,brazo=arm,lectura=args.lectura,seed=seed,condition=condition,
                         fraction_requested=fraction,fraction_realized=realized,
                         ntrain=args.ntrain,n_per_amplitude=args.n_per_amplitud,
                         steps_train=pasos,n_steps=args.n_steps,loss_final=loss,**metrics)
                rows.append({k:row.get(k,float('nan')) for k in CSV_FIELDS})
                print(f'  {condition:<12s} C={metrics["C"]:.4f} acc={metrics["accuracy"]:.4f}',flush=True)
    with csv_path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=CSV_FIELDS);writer.writeheader();writer.writerows(rows)
    base=Path(__file__).resolve().parent
    meta={'hypothesis':'H6','etapa':args.etapa,'experimental':True,'confirmatory_label_is_not_proof':True,
          'created_utc':datetime.now(timezone.utc).isoformat(),
          'semillas':semillas,'architectures':args.arquitecturas,'training_steps':pasos,
          'ntrain':args.ntrain,'n_per_amplitude':args.n_per_amplitud,'n_steps':args.n_steps,
          'batch':args.batch,'lr':args.lr,'amplitudes':DATA_AMPLITUDES,
          'poda':[float(f) for f in PODE],
          'solo_diagnostico':bool(args.solo_diagnostico),'lectura':args.lectura,
          'comparar_perdidas':bool(args.comparar_perdidas),'lotes_equilibrados':bool(args.lotes_equilibrados),
          'experimental_arms':[a[0] for a in arms],
          'loss_weights':{'class':1.,'value':args.lambda_v,'self':args.lambda_s},
          'correction':'Refinamiento residual sin sesgos, escala fija 0.05; auditoría de patrones, probabilidades, particiones y pérdidas',
          'ablacion':'cero del estado M3 en cada paso, equivalente a anular entrada y salida funcional',
          'pruning':'W recurrente en máscara original, global por magnitud, no acumulativa, sin ajuste fino',
          'measurement':'cmodel.index_components estados temporales [B,T,6,d] y W efectivo',
          'limitations':['Entrenamiento por gradiente y lector profundo, distinto de Ridge H1/H5',
                         'Lector ventana es solo una alternativa exploratoria, no el lector original',
                         'La comparación de pérdidas es exploratoria; no seleccionar confirmación con el conjunto de test',
                         'La arquitectura refinada añade pesos locales omitidos de c4 original',
                         'Los umbrales inferenciales y reglas H6 deben fijarse antes de la confirmación',
                         'Una reducción de exactitud sin aprendizaje basal requiere diagnóstico previo'],
          'versions':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__},
          'sha256':{name:sha256(base/name) for name in ['cmodel.py','deeprnn.py','h6_arquitecturas.py','h6_metricas.py','h6_experimento.py']}}
    with meta_path.open('x',encoding='utf-8') as f:json.dump(meta,f,ensure_ascii=False,indent=2)
    with diag_path.open('x',encoding='utf-8') as f:json.dump(diagnostics,f,ensure_ascii=False,indent=2)
    with curve_path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
    print(f'CSV: {csv_path}\nJSON: {meta_path}\nDiagnóstico: {diag_path}\nCurvas: {curve_path}\nFilas: {len(rows)}')

if __name__=='__main__':
    main()
