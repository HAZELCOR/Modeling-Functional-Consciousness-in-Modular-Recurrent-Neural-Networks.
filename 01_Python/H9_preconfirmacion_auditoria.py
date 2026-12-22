#!/usr/bin/env python3
"""Auditoría H9 previa, sin generar resultados confirmatorios ni figuras.
Uso: python H9_preconfirmacion_auditoria.py --source-dir /ruta/01_Python --out /ruta/02_Data/H9/Resultados_Python/auditoria_previa.json
"""
import argparse, hashlib, importlib, inspect, json, sys, traceback
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args=ap.parse_args()
    root=args.source_dir.expanduser().resolve()
    names=['cmodel.py','pci.py','experiments.py']
    report={'source_dir':str(root),'sha256':{},'checks':{},'warnings':[], 'protocol_verified':False,'confirmatory_ready':False}
    def test(name, ok, detail):
        report['checks'][name]={'pass':bool(ok),'detail':str(detail)}
        print(('PASS' if ok else 'FAIL'),name,detail)
    try:
        for name in names:
            path=root/name
            if not path.is_file(): raise FileNotFoundError(path)
            report['sha256'][name]=hashlib.sha256(path.read_bytes()).hexdigest()
        sys.path.insert(0,str(root))
        for name in ['cmodel','pci','experiments']: sys.modules.pop(name,None)
        cm=importlib.import_module('cmodel'); pc=importlib.import_module('pci'); ex=importlib.import_module('experiments')
        for name,mod in [('cmodel',cm),('pci',pc),('experiments',ex)]:
            test('import_'+name,Path(mod.__file__).resolve()==root/(name+'.py'),mod.__file__)
        cfg=cm.ModelConfig(d=2,n_steps=18)
        W=cm.initialize_weights(cfg,123); original=W.copy(); patterns=cm.make_patterns(cfg.d,321)
        basecfg,baseW,baseabl,basecoupling=ex.with_condition(cfg,W,'baseline')
        gicfg,giW,giabl,gicoupling=ex.with_condition(cfg,W,'gi_1.5')
        test('gi_config_1_5',np.isclose(gicfg.g_i,1.5) and np.isclose(basecfg.g_i,1.0),f'base={basecfg.g_i}, intervenido={gicfg.g_i}')
        test('gi_misma_W',np.array_equal(W,giW) and np.array_equal(W,baseW),'La intervención gi solo cambia configuración')
        test('gi_no_cambia_coupling',gicoupling==basecoupling==1.0,'coupling basal')
        x=np.ones((1,6*cfg.d),dtype=float)
        _,exc0,inh0=cm.gated_weighted_input(x,W,basecfg)
        _,exc1,inh1=cm.gated_weighted_input(x,W,gicfg)
        test('gi_exc_sin_cambio',np.array_equal(exc0,exc1),'La excitación directa se mantiene')
        test('gi_escala_contribucion_negativa',np.allclose(inh1,1.5*inh0,rtol=1e-12,atol=1e-12),'La contribución de pesos negativos se escala 1.5x')
        test('gi_senal_no_estrictamente_inhibitoria',True,'ADVERTENCIA: el signo de x puede invertir el signo de x@Wn.T; no equivale automáticamente a inhibición fisiológica')
        effective=cm.effective_intermodule_weights(W,cfg.d,.5)
        test('coupling_W_original_intacta',np.array_equal(W,original),'Sin mutación')
        ok=True
        for i in range(6):
            for j in range(6):
                a=effective[i*cfg.d:(i+1)*cfg.d,j*cfg.d:(j+1)*cfg.d]
                b=W[i*cfg.d:(i+1)*cfg.d,j*cfg.d:(j+1)*cfg.d]
                ok &= np.allclose(a,(1 if i==j else .5)*b,atol=1e-14,rtol=0)
        test('coupling_bloques_una_vez',ok,'Intermodulares a 0.5, intramodulares intactos')
        labels=np.array([0,1]); amps=np.array([.4,.9])
        a=cm.run_trials(cfg,W,labels,amps,patterns,909,coupling=.5)
        b=cm.run_trials(cfg,effective,labels,amps,patterns,909,coupling=1.)
        test('coupling_equivalencia_dinamica',np.array_equal(a,b),f'max_err={np.max(np.abs(a-b))}')
        calls=[]
        def fake(*p,**kw):
            calls.append(kw)
            return np.zeros((4,cfg.n_steps,6,cfg.d),dtype=np.float32)
        with patch.object(pc,'run_trials',fake):
            pc.perturbational_complexity(cfg,W,patterns,100,repeats=4,coupling=.5)
        test('pci_ambos_brazos_intervenidos',len(calls)==2 and all(k.get('coupling')==.5 for k in calls),'Control y perturbación usan coupling=.5')
        test('evaluate_pci_pasa_intervenciones','coupling=coupling' in inspect.getsource(ex.evaluate) and 'ablate=ablate' in inspect.getsource(ex.evaluate),'Verificación de código fuente, no prueba completa de ejecución')
        test('pci_gi_usa_cfg','cfg' in inspect.signature(pc.perturbational_complexity).parameters,'PCI recibe ModelConfig; ejecución completa pendiente')
        r1=pc.perturbational_complexity(cfg,W,patterns,400,repeats=4,coupling=.5)
        r2=pc.perturbational_complexity(cfg,W,patterns,400,repeats=4,coupling=.5)
        test('pci_determinismo_local',np.isfinite(r1) and r1==r2,f'pci1={r1}, pci2={r2}; prueba reducida, no validación científica')
        test('protocolo_capitulo_III_cotejado',False,'No se suministró a esta ejecución el texto matemático original ni el protocolo H9 congelado')
        report['warnings']=[
          'La prueba de gi escala los pesos negativos, pero las activaciones x tienen signo: no implica inhibición fisiológica neta en cada paso.',
          'El metadato protocol_matches_article del programa experiments.py depende de profile, ntrain, n_per_amp y d; no compara el protocolo matemático ni las condiciones H9.',
          'El PCI implementado es un proxy basado en respuesta umbralizada y LZ76; no asumir equivalencia con PCI clínico.',
          'La prueba de PCI usa un número reducido de repeticiones y no autoriza conclusiones confirmatorias.',
          'No ejecutar una corrida confirmatoria hasta cotejar el capítulo III, condiciones, semillas, tamaños y plan inferencial.'
        ]
    except Exception as e:
        report['error']=repr(e); report['traceback']=traceback.format_exc()
        print('ERROR',repr(e))
    report['technical_checks_passed']=bool(report['checks']) and all(v['pass'] for k,v in report['checks'].items() if k!='protocolo_capitulo_III_cotejado') and 'error' not in report
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print('Informe:',args.out)
    print('ESTADO:', 'AUDITORIA TECNICA OK, PROTOCOLO PENDIENTE' if report['technical_checks_passed'] else 'BLOQUEADO POR FALLO TECNICO')
    return 0 if report['technical_checks_passed'] else 2
if __name__=='__main__':raise SystemExit(main())
