                                                                          
from __future__ import annotations
import argparse
from pathlib import Path
from cmodel import ModelConfig,initialize_weights
from levels import cognitive_indicators
from experiments import write_csv,with_condition

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',default='02_Data/levels_results.csv')
 p.add_argument('--seeds',nargs='*',type=int,default=[100,101]);p.add_argument('--conditions',nargs='*',default=['baseline','ablate_3'])
 p.add_argument('--ntrain',type=int,default=200);p.add_argument('--ntest',type=int,default=200)
 args=p.parse_args();cfg=ModelConfig();rows=[]
 for seed in args.seeds:
  W=initialize_weights(cfg,seed)
  for condition in args.conditions:
   c,w,ablate,coupling=with_condition(cfg,W,condition)
   if ablate is not None or coupling!=1:
                                                                                 
    w=w.copy()
    if ablate is not None:w[ablate*c.d:(ablate+1)*c.d,:]=0.;w[:,ablate*c.d:(ablate+1)*c.d]=0.
    
   vals=cognitive_indicators(c,w,seed,ntrain=args.ntrain,ntest=args.ntest,ablate=ablate,coupling=coupling)
   rows.append({'seed':seed,'condition':condition,**vals})
   print('level seed',seed,condition,vals['L'])
 write_csv(Path(args.out),rows)
if __name__=='__main__':main()
