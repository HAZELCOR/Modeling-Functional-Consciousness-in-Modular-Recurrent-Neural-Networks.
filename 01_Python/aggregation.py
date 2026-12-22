                                                                              
import csv,argparse
import numpy as np
from cmodel import aggregate,pca_score
METHODS=('arithmetic','quadratic','geometric','harmonic','min','penalized','hierarchical')

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',default='02_Data/experiment_results.csv');p.add_argument('--out',default='02_Data/aggregation_results.csv');a=p.parse_args()
 with open(a.input,newline='',encoding='utf8') as f: rows=list(csv.DictReader(f))
 ck=np.array([[float(r['c'+str(i)]) for i in range(1,6)] for r in rows])
 for r,c,pc in zip(rows,ck,pca_score(ck)):
  for method in METHODS:r['agg_'+method]=aggregate(c,method)
  r['agg_pca']=float(pc)
 with open(a.out,'w',newline='',encoding='utf8') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
