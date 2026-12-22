#!/usr/bin/env python3
"""H8 experiment runner; independent output, source files unchanged."""
import argparse,csv,json,hashlib,sys,platform,datetime
from pathlib import Path
from dataclasses import asdict
sys.path.insert(0,str(Path(__file__).resolve().parent/'fuentes_originales'))
from cmodel import ModelConfig
from experiments import run_suite

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['pilot','confirm'],required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--dimensions',type=int,nargs='+')
    p.add_argument('--hypotheses',nargs='+',choices=['H1','H4','H5'],default=['H1','H4','H5'])
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    prot=json.loads((root/'H8_protocolo_congelado.json').read_text())
    expected=prot['dimensions']
    dimensions=args.dimensions or ([8] if args.stage=='pilot' else expected)
    if args.stage=='confirm' and dimensions!=expected:raise ValueError('Confirmatory dimensions must match frozen protocol')
    if args.stage=='confirm' and args.hypotheses!=['H1','H4','H5']:raise ValueError('Confirmatory run must include all three hypotheses')
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refusing overwrite: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    rows=[];amps=[]
    for h in args.hypotheses:
        seeds=prot['seeds'][h] if args.stage=='confirm' else prot['seeds'][h][:1]
        conditions=prot['conditions'][h] if args.stage=='confirm' else prot['conditions'][h][:2]
        for d in dimensions:
            for seed in seeds:
                r,a=run_suite(seed,ModelConfig(d=d),conditions,
                              ntrain=prot['ntrain'] if args.stage=='confirm' else 24,
                              n_per_amp=prot['n_per_amplitude'] if args.stage=='confirm' else 4,
                              compute_pci=False)
                for item in r:item.update(hypothesis=h,stage=args.stage)
                for item in a:item.update(hypothesis=h,stage=args.stage)
                rows+=r;amps+=a
    write_csv(out/'H8_resultados.csv',rows)
    write_csv(out/'H8_amplitudes.csv',amps)
    meta={'stage':args.stage,'dimensions':dimensions,'hypotheses':args.hypotheses,
          'source_sha256':prot['source_sha256'],'python':platform.python_version(),
          'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'n_rows':len(rows),'n_amplitudes':len(amps)}
    (out/'H8_metadatos.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
