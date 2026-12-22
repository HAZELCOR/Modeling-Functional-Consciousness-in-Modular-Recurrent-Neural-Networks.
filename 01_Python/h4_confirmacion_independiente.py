"""H4: confirmación INDEPENDIENTE (semillas 200-219), con regla congelada.
Conservar cmodel.py y experiments.py originales sin reemplazar. Ejecutar:
python h4_confirmacion_independiente.py --out ../02_Data/H4/Resultados_Python/H4_Confirmacion_Independiente
"""
from pathlib import Path
from dataclasses import asdict
import argparse,csv,hashlib,json,platform,datetime
from cmodel import ModelConfig
from experiments import run_suite
GAINS=(0.50,0.75,1.00,1.25,1.50,3.00,3.50,4.00)
SEEDS=tuple(range(200,220))
def save(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    out=Path(args.out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'No se sobrescriben resultados existentes: {out}')
    out.mkdir(parents=True,exist_ok=True)
    rows=[];amps=[];cfg=ModelConfig()
    for seed in SEEDS:
        r,a=run_suite(seed,cfg,[f'ge_{x}' for x in GAINS],ntrain=300,n_per_amp=60,compute_pci=False)
        for x in r: x.update(g_e=float(x['condition'][3:]),stage='independent_confirmatory')
        for x in a: x.update(g_e=float(x['condition'][3:]),stage='independent_confirmatory')
        rows.extend(r);amps.extend(a)
    save(out/'H4_confirmacion_experiment_results.csv',rows)
    save(out/'H4_confirmacion_amplitude_results.csv',amps)
    hashes={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in ('cmodel.py','experiments.py')}
    meta={'stage':'confirmatory_independent','seeds':SEEDS,'gains':GAINS,'regions':{'low':[0.5,0.75],'central':[1.0,1.25,1.5],'high':[3.0,3.5,4.0]},'ntrain':300,'n_per_amp':60,'config':asdict(cfg),'source_hashes':hashes,'python':platform.python_version(),'executed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (out/'H4_confirmacion_metadatos.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'FINAL: {len(rows)} principales, {len(amps)} amplitudes')
if __name__=='__main__': main()
