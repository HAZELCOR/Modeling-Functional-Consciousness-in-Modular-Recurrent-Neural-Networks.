                                                                           
from __future__ import annotations
import argparse,csv,copy,random
from pathlib import Path
import numpy as np,torch
from deepgw import DeepGWNet,prepare_task,train_static,eval_static,prune_model,quantize_model_weights

def main():
 p=argparse.ArgumentParser();p.add_argument('--task',choices=['patterns','digits'],default='patterns')
 p.add_argument('--seed',type=int,default=100);p.add_argument('--steps',type=int)
 p.add_argument('--out',default='02_Data/deep_results.csv');p.add_argument('--with-compression',action='store_true')
 a=p.parse_args();random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 X,y,Xtest,ytest,width,classes=prepare_task(a.task,a.seed)
 model=DeepGWNet(input_size=X.shape[1],width=width,classes=classes)
 steps=a.steps if a.steps is not None else (1500 if a.task=='patterns' else 2500)
 train_static(model,X,y,steps=steps,seed=a.seed)
 rows=[]
 for condition,net,abl in [('baseline',model,False),('ablate_3',model,True)]:
  metrics=eval_static(net,Xtest,ytest,seed=a.seed,noise_sd=.5 if a.task=='digits' else .05,ablate_gw=abl)
  rows.append({'seed':a.seed,'task':a.task,'condition':condition,'steps':steps,**metrics})
 if a.with_compression:
  for frac in (.7,.8,.9):
   modified=prune_model(copy.deepcopy(model),frac)
   m=eval_static(modified,Xtest,ytest,seed=a.seed,noise_sd=.5 if a.task=='digits' else .05)
   rows.append({'seed':a.seed,'task':a.task,'condition':f'prune_{frac}','steps':steps,**m})
  for bits in (4,3,2):
   modified=quantize_model_weights(copy.deepcopy(model),bits)
   m=eval_static(modified,Xtest,ytest,seed=a.seed,noise_sd=.5 if a.task=='digits' else .05)
   rows.append({'seed':a.seed,'task':a.task,'condition':f'quant_{bits}','steps':steps,**m})
 path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 for r in rows:print(r['condition'],'accuracy:',round(r['accuracy'],4),'C:',round(r['C'],4))
if __name__=='__main__':main()
