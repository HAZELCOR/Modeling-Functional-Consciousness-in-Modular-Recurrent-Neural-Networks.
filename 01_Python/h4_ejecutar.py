"""H4: barrido de ganancia excitatoria. Uso independiente de H1-H3.

Protocolo prospectivo de investigación, NO resultados confirmatorios.
Uso: python h4_ejecutar.py --stage pilot
     python h4_ejecutar.py --stage confirm
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from cmodel import ModelConfig
from experiments import run_suite

GRID = (0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00)
CENTRAL=(1.00,1.25,1.50)
LOW=(0.50,0.75)
HIGH=(1.75,2.00)

def write_csv(path, rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['pilot','confirm'], required=True)
    p.add_argument('--out', default=None, help='Directorio de destino para esta fase')
    args=p.parse_args()
    stage=args.stage
    seeds=[900] if stage=='pilot' else list(range(100,120))
    ntrain,nper=(40,12) if stage=='pilot' else (300,60)
    gains=(.75,1.,1.25) if stage=='pilot' else GRID
    out=Path(args.out or f'H4_resultados_{stage}')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'La carpeta ya contiene archivos: {out}. Use una ruta nueva para no sobrescribir.')
    out.mkdir(parents=True,exist_ok=True)
    cfg=ModelConfig()
    rows, amplitude=[],[]
    for seed in seeds:
        new_rows,new_amps=run_suite(seed,cfg,[f'ge_{g}' for g in gains],ntrain=ntrain,n_per_amp=nper,compute_pci=False)
        for r in new_rows:
            r['g_e']=float(r['condition'][3:]);r['stage']=stage
        for a in new_amps:
            a['g_e']=float(a['condition'][3:]);a['stage']=stage
        rows.extend(new_rows);amplitude.extend(new_amps)
    write_csv(out/'H4_experiment_results.csv',rows)
    write_csv(out/'H4_amplitude_results.csv',amplitude)
    source_hash={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ['h4_ejecutar.py','cmodel.py','experiments.py']}
    metadata={'hypothesis':'H4 — forma de U invertida para C y exactitud', 'stage':stage,
        'is_confirmatory':stage=='confirm', 'seeds':seeds,'g_e_grid':gains,'g_i_fixed':cfg.g_i,
        'ntrain':ntrain,'n_per_amplitude':nper,'n_amplitudes':10,
        'independent_training_for_each_gain':True,
        'primary_outcomes':['C','accuracy'],
        'prespecified_central_region':CENTRAL,'prespecified_lower_flank':LOW,'prespecified_upper_flank':HIGH,
        'model_config':asdict(cfg),'sha256':source_hash,
        'python':platform.python_version(),'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'notes':'El piloto se utiliza exclusivamente para comprobar el funcionamiento; no se utiliza para inferencia ni para ajustar el criterio de confirmación.'}
    (out/'H4_metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('H4 finalizado:',len(rows),'registros de semilla-ganancia;',len(amplitude),'registros por amplitud. Destino:',out)

if __name__=='__main__':main()
