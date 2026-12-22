#!/usr/bin/env python3
"""Audita COBERTURA del inventario existente sin modificar proyecto ni inventarios.
No certifica rutas externas desconocidas ni contenido de destinos de symlinks.
"""
import argparse, json, os, hashlib
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('project',type=Path)
    ap.add_argument('inventory',type=Path)
    args=ap.parse_args()
    root=args.project.resolve(strict=True)
    inv=json.loads(args.inventory.read_text(encoding='utf-8'))
    if not isinstance(inv,dict): raise SystemExit('ERROR: inventario no es objeto JSON')
    included=set(inv)
    excluded=[]; links=[]; unreadable=[]; unrecorded=[]; present=0
    # os.walk no sigue enlaces a directorios; los registra para revisión.
    for base,dirs,files in os.walk(root,topdown=True,followlinks=False):
        base=Path(base)
        for d in list(dirs):
            p=base/d
            if p.is_symlink():
                links.append((p.relative_to(root).as_posix(),str(p.readlink()),'directory'))
                dirs.remove(d)
        for name in files:
            p=base/name
            rel=p.relative_to(root).as_posix()
            if p.is_symlink():
                links.append((rel,str(p.readlink()),'file'))
                continue
            if not p.is_file(): continue
            present+=1
            if rel.startswith(('02_Data/H9/','01_Python/H9_')):
                excluded.append(rel)
            elif rel not in included:
                unrecorded.append(rel)
    absent=sorted(included - {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and not p.is_symlink()})
    critical=['01_Python/cmodel.py','01_Python/pci.py','01_Python/experiments.py']
    print('RAIZ:',root)
    print('ENTRADAS_INVENTARIO:',len(included),'ARCHIVOS_ACTUALES:',present)
    print('EXCLUIDOS_POR_REGLA:',len(excluded),'ENLACES_SIMBOLICOS:',len(links))
    print('ARCHIVOS_NO_INVENTARIADOS_NO_EXCLUIDOS:',len(unrecorded))
    print('RUTAS_INVENTARIADAS_AUSENTES:',len(absent))
    for rel in critical:
        print('MODULO:',rel,'INCLUIDO' if rel in included else 'NO_INCLUIDO')
    for title,seq in [('EXCLUIDOS',excluded),('ENLACES',links),('NO_INVENTARIADOS',unrecorded),('AUSENTES',absent)]:
        print('\n'+title+' (hasta 30):')
        for item in seq[:30]:print(' ',item)
    print('\nNOTA: las rutas externas referenciadas en documentos y scripts no se pueden descubrir de forma exhaustiva con un recorrido del directorio.')
    if unrecorded or absent or any(rel not in included for rel in critical):
        raise SystemExit('REVISAR: cobertura incompleta respecto de los archivos locales esperados')
    print('PASS LIMITADO: cobertura local coherente con reglas; revisar enlaces y exclusiones')
if __name__=='__main__':main()
