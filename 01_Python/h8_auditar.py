#!/usr/bin/env python3
"""H8 structural/data audit, no inferential conclusion."""
import sys,csv,json,math,collections,hashlib
from pathlib import Path
p=Path(sys.argv[1])
rows=list(csv.DictReader(p.open(encoding='utf-8')))
assert rows, 'empty results'
keys=[(r['hypothesis'],r['d'],r['seed'],r['condition']) for r in rows]
assert len(set(keys))==len(keys),'duplicate experimental unit'
for r in rows:
    for k in ('C','c1','c2','c3','c4','c5','accuracy'):
        v=float(r[k]);assert math.isfinite(v),(r,k)
        assert -1e-8<=v<=1+1e-8,(r,k,v)
    calc=sum(float(r[k]) for k in ('c1','c2','c3','c4','c5'))/5
    assert abs(float(r['C'])-calc)<1e-10,(r,calc)
print(json.dumps({'passed':True,'rows':len(rows),'distinct_seeds':len(set(r['seed'] for r in rows)),
                  'dimensions':sorted(set(int(r['d']) for r in rows)),
                  'conditions':dict(collections.Counter(r['hypothesis'] for r in rows)),
                  'sha256':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2))
