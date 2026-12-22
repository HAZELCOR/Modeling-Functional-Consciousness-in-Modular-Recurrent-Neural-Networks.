                                                                         
import csv,sys
from collections import defaultdict
import numpy as np
fn=sys.argv[1] if len(sys.argv)>1 else '02_Data/deep_results.csv'
with open(fn,newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
for task in sorted({r['task'] for r in rows}):
 for cond in sorted({r['condition'] for r in rows if r['task']==task}):
  samples=[r for r in rows if r['task']==task and r['condition']==cond]
  print(task,cond,'n=',len(samples),
        'accuracy mean=',np.mean([float(r['accuracy']) for r in samples]),
        'C mean=',np.mean([float(r['C']) for r in samples]))
