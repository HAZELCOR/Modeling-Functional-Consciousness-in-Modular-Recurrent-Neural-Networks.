                                                                                 
import csv,argparse,time
import numpy as np
from pathlib import Path
from cmodel import ModelConfig,initialize_weights,make_patterns,run_trials,gaussian_integration,linear_phi_proxy

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',default='02_Data/phi_scaling.csv');p.add_argument('--d',type=int,default=4);a=p.parse_args()
 rows=[]
                                                                                      
 for seed in (100,101,102):
  cfg=ModelConfig(d=a.d);w=initialize_weights(cfg,seed);pt=make_patterns(a.d,seed+500)
  rng=np.random.default_rng(seed);lab=rng.integers(0,4,size=100);amp=rng.uniform(0,1,size=100)
  states=run_trials(cfg,w,lab,amp,pt,seed+400000)
  start=time.perf_counter();full=gaussian_integration(states,cfg)['phi'];exact_sec=time.perf_counter()-start
  start=time.perf_counter();approx=linear_phi_proxy(states,cfg);approx_sec=time.perf_counter()-start
  rows.append(dict(seed=seed,n=6,d=a.d,exact_proxy=full,approx_proxy=approx,
                   relative_error=abs(approx-full)/max(full,1e-9),
                   full_seconds=exact_sec,approx_seconds=approx_sec))
 path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf8') as fp:
  wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
