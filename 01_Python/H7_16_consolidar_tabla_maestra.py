#!/usr/bin/env python3
"""H7_16: consolidacion auditable, sin modificar archivos fuente ni H1-H6.
Uso: python3 H7_16_consolidar_tabla_maestra.py RUTA_RESULTADOS_PYTHON RUTA_RESULTADOS_R
Los seis archivos H7_M16_* se escriben exclusivamente en RUTA_RESULTADOS_PYTHON.
No crea carpetas, no sobrescribe resultados, no produce figuras.
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {
 'c12':'H7_C12_integracion_H1_H5_3507.csv',
 'c21':'H7_C21_H1_H5_decisiones_49.csv',
 'c24':'H7_C24_H4_efectos_pareados_49.csv',
 'c30':'H7_C30_H4_mecanismos_inversiones.csv',
 'c32':'H7_C32_H4_196_contrastes_signflip.csv',
 'c33':'H7_C33_H4_49_decisiones_metodos.csv',
 'c35':'H7_C35_H4_7_inversiones_validacion.csv',
 'r01':'H7_R01_196_signflip_independiente.csv',
 'r02':'H7_R02_49_decisiones_independientes.csv'
}
OUTPUTS=['H7_M16_A_malla_pesos_3507.csv','H7_M16_B_malla_agregaciones_49.csv',
'H7_M16_C_contrastes_H4_196.csv','H7_M16_D_evidencia_conjunta.csv',
'H7_M16_E_inversiones_H4_7.csv','H7_M16_F_acta_auditoria.txt',
'H7_M16_MANIFIESTO.json']

def require(condition, message):
 if not condition: raise RuntimeError('AUDITORIA DETENIDA: '+message)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def flag(s):
 v=s.astype(str).str.strip().str.lower()
 require(v.isin(['true','false']).all(),f'booleanos no validos: {set(v)}')
 return v.eq('true')
def keys(df):
 require({'integration','aggregation','phi0'}.issubset(df.columns),'faltan columnas de clave')
 require(((df.integration=='ratio')==df.phi0.isna()).all(),'phi0 ausente fuera de ratio o presente en ratio')
 return df.integration.astype(str)+'|'+df.aggregation.astype(str)+'|'+df.phi0.map(lambda x:'NA' if pd.isna(x) else f'{x:.10g}')
def unique(df,col,name):
 require(not df[col].duplicated().any(),f'claves duplicadas en {name}')
def merge_one(a,b,name):
 before=len(a)
 z=a.merge(b,on='_key',how='left',validate='one_to_one',indicator=True)
 require(len(z)==before and z['_merge'].eq('both').all(),f'union incompleta: {name}')
 return z.drop(columns='_merge')

def main():
 require(len(sys.argv)==3,'Uso: python3 SCRIPT.py RUTA_RESULTADOS_PYTHON RUTA_RESULTADOS_R')
 py=Path(sys.argv[1]).expanduser().resolve(strict=True)
 r=Path(sys.argv[2]).expanduser().resolve(strict=True)
 require(py.is_dir() and r.is_dir(),'ambas carpetas deben existir')
 require(py.name=='Resultados_Python' and r.name=='Resultados_R' and py.parent==r.parent,
         'las carpetas deben ser hermanas H7/Resultados_Python y H7/Resultados_R')
 paths={k:(r if k.startswith('r') else py)/v for k,v in FILES.items()}
 for k,p in paths.items(): require(p.is_file(),f'archivo de entrada ausente: {p}')
 for name in OUTPUTS: require(not (py/name).exists(),f'archivo de salida ya existe, no se sobrescribe: {py/name}')
 d={k:pd.read_csv(p) for k,p in paths.items()}
 expected={'c12':3507,'c21':49,'c24':196,'c30':8,'c32':196,'c33':49,'c35':7,'r01':196,'r02':49}
 for k,n in expected.items():require(len(d[k])==n,f'{k}: se esperaban {n} filas, hay {len(d[k])}')

 # Malla A: mantener las definiciones originales de H7_09 sin reinterpretarlas.
 a=d['c12'].copy()
 require(a[['integration','phi0','weight_id']].duplicated().sum()==0,'duplicados en malla 3507')
 require(a['H7_cinco_criterios_respaldados_originalmente_EXPLORATORIO'].sum()==1050,'resultado conjunto H7_09 distinto de 1050')
 require(a['H3_kappa_positiva_significativa'].sum()==3378,'H3 kappa H7_09 distinto de 3378')
 require(a['H4_cuatro_contrastes_exploratorios'].sum()==1673,'H4 H7_09 distinto de 1673')
 a.insert(0,'diseno','H7_09_pesos_integracion_exploratorio')
 a.insert(1,'id_configuracion',np.arange(1,len(a)+1))

 # Malla B: cruzar decisiones de H7_11, H7_14 y H7_15 por claves.
 b=d['c21'].copy();b['_key']=keys(b);unique(b,'_key','C21')
 c33=d['c33'].copy();c33['_key']=keys(c33);unique(c33,'_key','C33')
 r02=d['r02'].copy();r02['_key']=keys(r02);unique(r02,'_key','R02')
 b=merge_one(b,c33[['_key','H4_wilcoxon_H7_12','H4_signflip_Holm4','H4_signflip_Holm196','H4_signflip_maxT_exploratory','n_inversiones_wilcoxon','n_inversiones_signflip_Holm4','n_inversiones_signflip_Holm196']], 'C33')
 rcols=['H4_signflip_Holm4_R','H4_signflip_Holm196_R','H4_signflip_Holm4_Python','H4_signflip_Holm196_Python']
 b=merge_one(b,r02[['_key']+rcols], 'R02')
 for x,y in [('H4','H4_wilcoxon_H7_12'),('H4_signflip_Holm4','H4_signflip_Holm4_R'),('H4_signflip_Holm196','H4_signflip_Holm196_R'),('H4_signflip_Holm4','H4_signflip_Holm4_Python'),('H4_signflip_Holm196','H4_signflip_Holm196_Python')]:
  require((flag(b[x])==flag(b[y])).all(),f'contradiccion entre decisiones {x} y {y}')
 require(int(b['cinco_criterios'].sum())==31,'criterio conjunto H7_11 distinto de 31')
 require(int(b['H4'].sum())==32 and int(b['H4_signflip_Holm4'].sum())==33 and int(b['H4_signflip_Holm196'].sum())==30,'totales H4 distintos')
 b['H7_conjunto_con_H4_signflip_Holm4_EXPLORATORIO']=(flag(b.H1)&flag(b.H2)&flag(b.H3_kappa)&flag(b.H4_signflip_Holm4)&flag(b.H5_precedencia_grupal))
 b['H7_conjunto_con_H4_signflip_Holm196_EXPLORATORIO']=(flag(b.H1)&flag(b.H2)&flag(b.H3_kappa)&flag(b.H4_signflip_Holm196)&flag(b.H5_precedencia_grupal))
 b.insert(0,'diseno','H7_11_a_15_agregacion_integracion_pesos_iguales')
 b['nota_inferencia']='H7 exploratoria; H4 con tres procedimientos; no reemplaza H1-H6 confirmatorias'
 b=b.drop(columns='_key')

 # Tabla C: todas las magnitudes H4 y validacion de R sin mezclar unidades.
 c=d['c32'].copy();c['_key']=keys(c)+'|'+c.measure.astype(str)+'|'+c.flank.astype(str)
 unique(c,'_key','C32')
 r01=d['r01'].copy();r01['_key']=keys(r01)+'|'+r01.measure.astype(str)+'|'+r01.flank.astype(str)
 unique(r01,'_key','R01')
 c24=d['c24'].copy();c24['_key']=keys(c24)+'|'+c24.measure.astype(str)+'|'+c24.flank.astype(str)
 unique(c24,'_key','C24')
 c=merge_one(c,r01[['_key','p2','p_Holm4','p_Holm196','count2','count_strict','empates_rangos_abs','p_Wilcoxon_R_aprox']], 'R01')
 c=merge_one(c,c24[['_key','bootstrap_mean_ci_low','bootstrap_mean_ci_high','dz','rank_biserial']], 'C24')
 for x,y in [('p_signflip_exact_two_sided','p2'),('p_signflip_Holm4','p_Holm4'),('p_signflip_Holm196','p_Holm196')]:
  require(np.allclose(c[x],c[y],atol=1e-12,rtol=0),f'valores p R-Python distintos {x}')
 require(np.allclose(c['mean'],d['c32']['mean'],atol=0,rtol=0),'magnitudes modificadas')
 require(int((c.count2!=c.count_strict).sum())==24,'sensibilidad a tolerancia distinta de 24')
 c=c.drop(columns='_key')

 # Inversiones de H7_12: exactamente siete, conservar el control no inversion de C30 fuera de E.
 inv=d['c35'].copy();inv['_key']=keys(inv);unique(inv,'_key','C35')
 mech=d['c30'].copy();mech['_key']=keys(mech);unique(mech,'_key','C30')
 inv=merge_one(inv,mech[['_key','inversion_H7_12','delta_C_media','n_delta_C_negativa','delta_c1_medio','delta_c2_medio','delta_c3_medio','delta_c4_medio','delta_c5_medio','shapley_c1_medio','shapley_c2_medio','shapley_c3_medio','shapley_c4_medio','shapley_c5_medio','cierre']], 'C30')
 require(flag(inv.inversion_H7_12).all(),'C35 incluye casos no clasificados como inversiones H7_12')
 require(np.allclose(inv['mean'],inv['delta_C_media'],atol=1e-12,rtol=0),'magnitud de inversiones inconsistente')
 inv=inv.drop(columns='_key')

 # Tabla D: filas con denominadores independientes, nunca promediar entre disenos.
 records=[]
 def add(design,source,label,col,df):
  n=len(df);yes=int(flag(df[col]).sum())
  records.append({'diseno':design,'fuente':source,'criterio':label,'n_configuraciones':n,'n_favorables':yes,'n_no_favorables':n-yes,'porcentaje_malla':round(100*yes/n,8),'naturaleza':'EXPLORATORIA','advertencia':'No inferir independencia entre configuraciones ni mezclar denominadores; no modifica H1-H6'})
 for label,col in [('H1','H1_tres_contrastes_exploratorios'),('H2','H2_cuatro_contrastes_exploratorios'),('H3_kappa','H3_kappa_positiva_significativa'),('H3_L_diagnostico_no_confirmatorio','H3_L_positiva_significativa_EXPLORATORIA'),('H4','H4_cuatro_contrastes_exploratorios'),('H5_precedencia_grupal','H5_precedencia_grupal_Holm_exploratoria'),('H7_cinco_criterios_conjuntos','H7_cinco_criterios_respaldados_originalmente_EXPLORATORIO')]:add('H7_09_pesos_integracion','H7_C12',label,col,a)
 for label,col,source in [('H1','H1','H7_C21'),('H2','H2','H7_C21'),('H3_kappa','H3_kappa','H7_C21'),('H3_L_diagnostico_no_confirmatorio','H3_L_positiva_significativa','H7_C21'),('H4_Wilcoxon_Holm4','H4','H7_C21'),('H4_signflip_Holm4','H4_signflip_Holm4','H7_C33+R02'),('H4_signflip_Holm196','H4_signflip_Holm196','H7_C33+R02'),('H4_signflip_maxT_exploratorio','H4_signflip_maxT_exploratory','H7_C33'),('H5_precedencia_grupal','H5_precedencia_grupal','H7_C21'),('H7_cinco_criterios_conjuntos_Wilcoxon','cinco_criterios','H7_C21'),('H7_cinco_criterios_conjuntos_signflip_Holm4','H7_conjunto_con_H4_signflip_Holm4_EXPLORATORIO','DERIVADO'),('H7_cinco_criterios_conjuntos_signflip_Holm196','H7_conjunto_con_H4_signflip_Holm196_EXPLORATORIO','DERIVADO')]:add('H7_11_a_15_agregaciones_integracion',''+source,label,col,b)
 evidence=pd.DataFrame(records)

 # Acta de error booleano original: no reescribir el informe historico.
 original_mismatch4=int((flag(r02.H4_signflip_Holm4_R)!=flag(r02.H4_signflip_Holm4_Python)).sum())
 original_mismatch196=int((flag(r02.H4_signflip_Holm196_R)!=flag(r02.H4_signflip_Holm196_Python)).sum())
 require(original_mismatch4==original_mismatch196==0,'discordancias R-Python reales')
 lines=[
 'H7_16 - ACTA DE CONSOLIDACION DE EVIDENCIA EXPLORATORIA',
 'No modifica H1-H6. No se crean carpetas ni se sobrescriben archivos.',
 f'Entrada Python: {py}',f'Entrada R: {r}',
 'H7_09: 3507 configuraciones, cinco criterios simultaneos 1050.',
 'H7_11: 49 configuraciones, cinco criterios simultaneos 31 (Wilcoxon-Holm4).',
 'H4 Wilcoxon-Holm4 32/49; signflip-Holm4 33/49; signflip-Holm196 30/49.',
 'H7_15: 196 valores p y Holm R-Python coincidentes dentro de 1e-12.',
 f'Discrepancias reales decisiones H4 R-Python: Holm4={original_mismatch4}; Holm196={original_mismatch196}.',
 'El informe historico H7_15 que indica 49 discordancias por familia contiene un error de comparacion booleana; conservarlo intacto.',
 '24/196 recuentos de signos dependen de tolerancia numerica; 49 contrastes con rangos absolutos empatados.',
 'Las 7 inversiones H7_12 estan en E; C30 incluye ademas un caso control no inversion.',
 'Los criterios conjuntos derivados con H4 signflip son ANALISIS EXPLORATORIOS DE SENSIBILIDAD, no nuevas confirmaciones.',
 'No equiparar 3507 y 49 configuraciones; no interpretar configuraciones dependientes como replicaciones independientes.',
 'H3_L no forma parte del criterio historico confirmado; conservar su no significacion historica.',
 'Signflip requiere supuestos de simetria/intercambiabilidad de signos; reproducibilidad computacional no los prueba.',
 'Holm4 y Holm196 representan familias diferentes; no seleccionar retrospectivamente la mas favorable.',
 'Los intervalos bootstrap no definen por si solos equivalencia sustantiva.',
 'PCA y variante causal-temporal no evaluadas en la malla actual.',
 'Salidas maestras destinadas a graficos Python y tablas R; no son figuras ni resultados confirmatorios nuevos.'
 ]
 outputs={OUTPUTS[0]:a,OUTPUTS[1]:b,OUTPUTS[2]:c,OUTPUTS[3]:evidence,OUTPUTS[4]:inv}
 for name,frame in outputs.items():frame.to_csv(py/name,index=False,float_format='%.17g')
 (py/OUTPUTS[5]).write_text('\n'.join(lines)+'\n',encoding='utf-8')
 manifest={'version':'H7_16_v1','input_sha256':{FILES[k]:sha(p) for k,p in paths.items()},'output_sha256':{name:sha(py/name) for name in OUTPUTS[:-1]},'rows':{name:len(frame) for name,frame in outputs.items()},'verified':{'p_R_Python_max_abs':float(np.max(np.abs(c.p2-c.p_signflip_exact_two_sided))),'holm4_R_Python_max_abs':float(np.max(np.abs(c.p_Holm4-c.p_signflip_Holm4))),'holm196_R_Python_max_abs':float(np.max(np.abs(c.p_Holm196-c.p_signflip_Holm196))),'H4_decision_discrepancies_holm4':original_mismatch4,'H4_decision_discrepancies_holm196':original_mismatch196,'n_tolerance_sensitive':int((c.count2!=c.count_strict).sum())},'warnings':['exploratory','different_grid_denominators','no_H1_H6_modification','inferential_assumptions_not_proven']}
 (py/OUTPUTS[6]).write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print(json.dumps({'salidas':{name:len(frame) for name,frame in outputs.items()},'evidencia':evidence[['diseno','criterio','n_favorables','n_configuraciones']].to_dict('records'),'verificacion':manifest['verified']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
