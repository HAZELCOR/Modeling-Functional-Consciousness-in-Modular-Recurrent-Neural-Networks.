#!/usr/bin/env python3
"""Inventario de solo lectura. Los manifiestos se guardan FUERA del proyecto."""
import argparse,hashlib,json
from pathlib import Path
EXCLUDED=('02_Data/H9/','01_Python/H9_')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def snapshot(root):
 result={}
 for p in sorted(root.rglob('*')):
  if p.is_symlink():continue
  if not p.is_file():continue
  rel=p.relative_to(root).as_posix()
  if rel.startswith(EXCLUDED):continue
  result[rel]={'bytes':p.stat().st_size,'sha256':digest(p)}
 return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('project');a.add_argument('--save');a.add_argument('--compare');z=a.parse_args()
 root=Path(z.project).resolve()
 if root.name!='Proyecto_IEEE':raise SystemExit('Se requiere directorio Proyecto_IEEE')
 if bool(z.save)==bool(z.compare):raise SystemExit('Indicar --save o --compare')
 current=snapshot(root)
 if z.save:
  dest=Path(z.save).resolve()
  if dest.is_relative_to(root):raise SystemExit('Manifiesto debe estar FUERA del proyecto')
  with dest.open('x',encoding='utf-8') as f:json.dump(current,f,ensure_ascii=False,indent=2)
  print('INVENTARIO CREADO:',len(current),'archivos')
 else:
  before=json.loads(Path(z.compare).read_text())
  added=sorted(set(current)-set(before));deleted=sorted(set(before)-set(current))
  changed=sorted(k for k in current.keys()&before.keys() if current[k]!=before[k])
  print('NUEVOS',added[:30],'ELIMINADOS',deleted[:30],'MODIFICADOS',changed[:30])
  if added or deleted or changed:raise SystemExit('FAIL: diferencias en el proyecto fuera de H9')
  print('PASS: inventario protegido idéntico')
