                                                                                
import argparse
from pathlib import Path
import numpy as np
from cmodel import ModelConfig,initialize_weights,make_patterns
from experiments import train_reader,evaluate,write_csv

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='02_Data');p.add_argument('--seed',type=int,default=100)
    p.add_argument('--ntrain',type=int,default=300);p.add_argument('--n-per-soa',type=int,default=60)
    a=p.parse_args();cfg=ModelConfig();W=initialize_weights(cfg,a.seed);patterns=make_patterns(cfg.d,a.seed+500)
    reader=train_reader(cfg,W,patterns,a.seed,ntrain=a.ntrain)
    rows=[]
    for soa in (0,4,8,12,16,20,24):
        ev=evaluate(cfg,W,patterns,a.seed+soa,reader,n_per_amp=a.n_per_soa,
                    amplitudes=np.array([.6]),mask_soa=soa)
        rows.append(dict(seed=a.seed,soa=soa,accuracy=ev['acc_by_amplitude'][0],C=ev['C'],Cg=ev['Cg']))
    path=Path(a.out);write_csv(path/'masking_results.csv',rows)
if __name__=='__main__':main()
