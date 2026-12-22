                                                                                                                                                  
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',default='02_Data/Recurrente/experiment_results.csv')
 p.add_argument('--out',default='02_Data/Recurrente/python_statistical_checks.csv');a=p.parse_args()
 with open(a.input,newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
 lookup={(int(r['seed']),str(r['condition']),int(r['d'])):r for r in rows}
 conditions=sorted({r['condition'] for r in rows if r['condition']!='baseline'})
 metrics=['C','Cg','accuracy','phi','c1','c2','c3','c4','c5','pci']
 reports=[]
 for d in sorted({int(r['d']) for r in rows}):
  seeds=sorted({seed for seed,c,size in lookup if c=='baseline' and size==d})
  for metric in metrics:
   tests=[]
   for condition in conditions:
    common=[seed for seed in seeds if (seed,condition,d) in lookup]
    if len(common)<2:continue
    b=np.array([float(lookup[(seed,'baseline',d)][metric]) for seed in common])
    x=np.array([float(lookup[(seed,condition,d)][metric]) for seed in common])
    if not (np.isfinite(b).all() and np.isfinite(x).all()):continue
    stat=wilcoxon(b,x,alternative='two-sided',zero_method='wilcox',method='auto')
    tests.append((condition,len(common),float(b.mean()),float(x.mean()),float(stat.pvalue)))
   if not tests:continue
   corrected=multipletests([e[4] for e in tests],method='holm')[1]
   for t,pc in zip(tests,corrected):
    reports.append({'d':d,'metric':metric,'condition':t[0],'n_pairs':t[1],
                    'baseline_mean':t[2],'condition_mean':t[3],'p_raw':t[4],'p_holm':float(pc)})
 if not reports:print('No pairs to analyze');return
 Path(a.out).parent.mkdir(parents=True,exist_ok=True)
 with open(a.out,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(reports[0]));w.writeheader();w.writerows(reports)
 print('Wrote',a.out,'n rows',len(reports))
if __name__=='__main__':main()
