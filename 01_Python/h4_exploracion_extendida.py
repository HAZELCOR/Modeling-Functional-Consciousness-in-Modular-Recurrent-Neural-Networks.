"""H4: exploración adicional del flanco alto gE, separada del contraste confirmatorio.
Ejecutar desde 01_Python: python h4_exploracion_extendida.py --out ../02_Data/H4/Resultados_Python/H4_Exploracion_Ampliada
Requiere cmodel.py y experiments.py originales en el mismo directorio.
No modifica modelos existentes. Rechaza sobrescrituras.
"""
import argparse,csv,hashlib,json,platform
from pathlib import Path
from dataclasses import asdict
from datetime import datetime,timezone
from cmodel import ModelConfig
from experiments import run_suite
GAINS=(2.25,2.50,2.75,3.00,3.50,4.00)
SEEDS=tuple(range(100,120))
def save(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'La carpeta contiene archivos: {out}')
    out.mkdir(parents=True,exist_ok=True)
    rows=[];amplitudes=[];cfg=ModelConfig()
    for seed in SEEDS:
        r,a=run_suite(seed,cfg,[f'ge_{g}' for g in GAINS],ntrain=300,n_per_amp=60,compute_pci=False)
        for x in r:x.update(g_e=float(x['condition'][3:]),stage='exploratory_extended')
        for x in a:x.update(g_e=float(x['condition'][3:]),stage='exploratory_extended')
        rows+=r;amplitudes+=a
    save(out/'H4_exploracion_experiment_results.csv',rows)
    save(out/'H4_exploracion_amplitude_results.csv',amplitudes)
    checksums={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in ('cmodel.py','experiments.py')}
    (out/'H4_exploracion_metadatos.json').write_text(json.dumps({'type':'exploratory_not_confirmatory','g_e_grid':GAINS,'seeds':SEEDS,'g_i':cfg.g_i,'ntrain':300,'n_per_amp':60,'config':asdict(cfg),'source_sha256':checksums,'python':platform.python_version(),'at_utc':datetime.now(timezone.utc).isoformat()},indent=2,ensure_ascii=False),encoding='utf8')
    print(len(rows),'registros principales',len(amplitudes),'registros por amplitud')
if __name__=='__main__':main()
