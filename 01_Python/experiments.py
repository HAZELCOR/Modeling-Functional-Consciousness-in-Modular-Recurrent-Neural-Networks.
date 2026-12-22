                                                                                                                                                                                                                                                                                          
from __future__ import annotations
import argparse,csv,json,sys,datetime,platform
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from cmodel import (ModelConfig,make_patterns,initialize_weights,run_trials,index_components,
                    prune_weights,quantize_weights,partition_weights,effective_intermodule_weights)

EVAL_AMPLITUDES=np.linspace(0,1,10)

def train_reader(cfg,W,patterns,seed,*,ntrain=300,ablate=None,coupling=1.0):
    rng=np.random.default_rng(seed+100000)
    labels=rng.integers(0,4,size=ntrain)
    amps=rng.uniform(1,2,size=ntrain)
    states=run_trials(cfg,W,labels,amps,patterns,seed+300000,ablate=ablate,coupling=coupling)
    r=Ridge(alpha=.01).fit(states[:,-1,5,:],labels) if False else Ridge(alpha=.01)
                                                                                   
    onehot=np.eye(4)[labels]
    r.fit(states[:,-1,5,:],onehot)
    return r


def evaluate(cfg,W,patterns,seed,reader,*,n_per_amp=60,ablate=None,coupling=1.,mask_soa=None,
             amplitudes=EVAL_AMPLITUDES,compute_pci=False):
    rng=np.random.default_rng(seed+200000)
    labels=np.tile(rng.integers(0,4,size=n_per_amp),len(amplitudes))
    amps=np.repeat(np.asarray(amplitudes,float),n_per_amp)
    states=run_trials(cfg,W,labels,amps,patterns,seed+400000,ablate=ablate,coupling=coupling,mask_soa=mask_soa)
    pred=reader.predict(states[:,-1,5,:]).argmax(axis=1)
    hit=(pred==labels).astype(float)
    acc_by_amp=[float(np.mean(hit[i*n_per_amp:(i+1)*n_per_amp])) for i in range(len(amplitudes))]
    suprathreshold_acc=float(np.mean(acc_by_amp[-3:]))
    act=np.linalg.norm(states[:,-1,2,:],axis=-1)/np.sqrt(cfg.d)
    ignited=(act>.30)
    ignition_by_amp=[float(np.mean(ignited[i*n_per_amp:(i+1)*n_per_amp])) for i in range(len(amplitudes))]
    W_metric=effective_intermodule_weights(W,cfg.d,coupling)
    if ablate is not None:
        W_metric[ablate*cfg.d:(ablate+1)*cfg.d,:]=0.
        W_metric[:,ablate*cfg.d:(ablate+1)*cfg.d]=0.
    ind=index_components(states,W_metric,cfg,seed=seed+10)
    ind.update(accuracy=suprathreshold_acc,ignition=float(np.mean(ignition_by_amp)),
               acc_by_amplitude=acc_by_amp,ign_by_amplitude=ignition_by_amp,
               pci=float('nan'))
    if compute_pci:
        from pci import perturbational_complexity
        ind['pci']=perturbational_complexity(cfg,W,patterns,seed+800000,
                                               coupling=coupling,ablate=ablate)
    return ind


def with_condition(cfg,W,condition):
                                                                        
    ablate=None;coupling=1.0
    if condition.startswith('ablate_'):
        ablate=int(condition.split('_')[1])-1
    elif condition=='split_A':
        W=partition_weights(W,cfg.d,(0,1,2))
    elif condition=='split_B':
        W=partition_weights(W,cfg.d,(0,3,5))
    elif condition.startswith('ge_'):
        cfg=replace(cfg,g_e=float(condition[3:]))
    elif condition.startswith('gi_'):
        cfg=replace(cfg,g_i=float(condition[3:]))
    elif condition.startswith('coupling_'):
        coupling=float(condition[9:])
    elif condition=='prune_0.90_quant_4':
        W=quantize_weights(prune_weights(W,0.90),4)
    elif condition.startswith('prune_'):
        W=prune_weights(W,float(condition[6:]))
    elif condition.startswith('quant_'):
        W=quantize_weights(W,int(condition[6:]))
    elif condition!='baseline':
        raise ValueError(f'Unknown condition: {condition}')
    return cfg,W,ablate,coupling


def run_suite(seed,cfg,conditions,ntrain=300,n_per_amp=60,compute_pci=False):
    origW=initialize_weights(cfg,seed)
    patterns=make_patterns(cfg.d,seed+500)
    rows=[];amplitude_rows=[]
    for condition in conditions:
        c,w,ablate,coupling=with_condition(cfg,origW,condition)
        reader=train_reader(c,w,patterns,seed,ntrain=ntrain,ablate=ablate,coupling=coupling)
        ev=evaluate(c,w,patterns,seed,reader,n_per_amp=n_per_amp,
                    ablate=ablate,coupling=coupling,compute_pci=compute_pci)
        row={'seed':seed,'condition':condition,'d':cfg.d,'ntrain':ntrain,'n_per_amplitude':n_per_amp,
             **{k:v for k,v in ev.items() if not isinstance(v,list)}}
        rows.append(row)
        for amp,acc,ign in zip(EVAL_AMPLITUDES,ev['acc_by_amplitude'],ev['ign_by_amplitude']):
            amplitude_rows.append({'seed':seed,'d':cfg.d,'condition':condition,'amplitude':float(amp),
                                   'accuracy':acc,'ignition':ign})
        print(f"seed={seed}, d={cfg.d}, {condition:20s}, C={row['C']:.4f}, acc={row['accuracy']:.4f}",flush=True)
    return rows,amplitude_rows


def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    fields=list(rows[0]);
    with path.open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def conditions_for(profile):
    if profile=='smoke':return ['baseline','ablate_3']
    if profile=='confirm':
        return ['baseline','ablate_2','ablate_3','ablate_4','split_A','split_B',
                *[f'ge_{x}' for x in (0.4,0.6,0.8,1.0,1.2,1.5,2.)],
                *[f'gi_{x}' for x in (1.5,2.,3.,4.)],
                'coupling_0.7','coupling_0.5','coupling_0.3',
                *[f'prune_{x}' for x in (.5,.7,.8,.9,.95)],
                *[f'quant_{x}' for x in (4,3,2)],'prune_0.90_quant_4']
    raise ValueError(profile)


def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=('smoke','confirm'),default='smoke')
    p.add_argument('--out',default='02_Data/Recurrente');p.add_argument('--seeds',type=int,nargs='*')
    p.add_argument('--d',type=int,default=8);p.add_argument('--with-pci',action='store_true')
    p.add_argument('--ntrain',type=int);p.add_argument('--n-per-amp',type=int)
    p.add_argument('--conditions',nargs='*')
    args=p.parse_args()
    if args.profile=='smoke':
        seeds=args.seeds or [100,101]
        ntrain=args.ntrain or 40;nper=args.n_per_amp or 12
    else:
        seeds=args.seeds or list(range(100,120))
        ntrain=args.ntrain or 300;nper=args.n_per_amp or 60
    cfg=ModelConfig(d=args.d)
    conditions=args.conditions or conditions_for(args.profile)
    all_rows=[];all_amplitudes=[]
    for seed in seeds:
        r,a=run_suite(seed,cfg,conditions,ntrain,nper,args.with_pci)
        all_rows.extend(r);all_amplitudes.extend(a)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'experiment_results.csv',all_rows)
    write_csv(out/'amplitude_results.csv',all_amplitudes)
    meta=dict(profile=args.profile,stage='computational evaluation',
              protocol_matches_article=(args.profile=='confirm' and ntrain==300 and nper==60 and args.d==8),
              seeds=seeds,ntrain=ntrain,n_per_amp=nper,conditions=conditions,
              python=platform.python_version(),config=asdict(cfg),
              generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf8')
    print('Wrote',out/'experiment_results.csv',out/'amplitude_results.csv')

if __name__=='__main__':main()
