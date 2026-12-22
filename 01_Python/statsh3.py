                                                                             
import csv,sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
f1=sys.argv[1] if len(sys.argv)>1 else '02_Data/experiment_results.csv'
f2=sys.argv[2] if len(sys.argv)>2 else '02_Data/levels_results.csv'
with open(f1,newline='',encoding='utf8') as f:a=list(csv.DictReader(f))
with open(f2,newline='',encoding='utf8') as f:b=list(csv.DictReader(f))
x={(r['seed'],r['condition']):r for r in a};y={(r['seed'],r['condition']):r for r in b}
shared=set(x)&set(y)
if len(shared)<3:raise SystemExit('Need at least three common seed-condition pairs')
for score in ('C','Cg'):
 for cog in ('k_mean','k_mean_without_3_7','L'):
  sums=defaultdict(lambda:[[],[]])
  for seed,condition in shared:
   sums[condition][0].append(float(x[(seed,condition)][score]))
   sums[condition][1].append(float(y[(seed,condition)][cog]))
  XX=[np.mean(v[0]) for v in sums.values()];YY=[np.mean(v[1]) for v in sums.values()]
  print(score,cog,'rho=',spearmanr(XX,YY).statistic,'n_conditions=',len(sums))
