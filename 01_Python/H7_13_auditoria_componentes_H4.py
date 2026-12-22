#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_13: auditoria explicativa H4 por componentes, Shapley algebraico y sensibilidad.
Exploratoria, NO altera H1-H6 ni inferencia H7_11/H7_12. Sin figuras.
Situar en Proyecto_IEEE/01_Python; entradas en 02_Data/H7.
"""
from __future__ import annotations
import hashlib, json, itertools, math, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon, binomtest

SHA = {
 "H4_original.csv":"3c3e1ca18561687937e3245d83d093717655a0b8065008c9f4f6f82a3e84c502",
 "H7_C14_agregaciones_matematicas_48020.csv":"c7f7b37edcc8689bd015d203c158f89c8c9f84a2b289f8f13610cf4476293283",
 "H7_C24_H4_efectos_pareados_49.csv":"ad93b3e6b1cc7c68ba750f5341a2f965046684ca61d536b6480e4b3b0ee93bf8",
 "H7_C25_H4_detalle_20_semillas_49.csv":"1d117cf7ec8a8cbead7db58a702b96383e74bbf8f797c871276d50bd3d733e04",
 "H7_C26_H4_clasificacion_49.csv":"42cd472d5d495a6c827efdfa662c8f5f3505834197793ad813a533d64a545056",
}
SCALES=(.1,.2,.35,.5,.75,1.0)
COMP=("c1","c2","c3","c4","c5")
CENTER=("ge_1.0","ge_1.25","ge_1.5")
HIGH=("ge_3.0","ge_3.5","ge_4.0")
LOW=("ge_0.5","ge_0.75")
ALPHA=.05
INTEGRATIONS=[("normalized",x) for x in SCALES]+[("ratio",float("nan"))]
AGGS=("arithmetic","quadratic","geometric","harmonic","minimum","penalized","hierarchical")

def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()

def check(ok,msg):
 if not ok:raise ValueError("AUDITORIA DETENIDA: "+msg)

def agg(c,kind):
 c=np.asarray(c,dtype=float)
 check(c.ndim==2 and c.shape[1]==5,"matriz componentes incorrecta")
 check(np.isfinite(c).all() and ((c>=-1e-12)&(c<=1+1e-12)).all(),"componentes invalidas")
 c=np.clip(c,0,1)
 if kind=="arithmetic":return c.mean(axis=1)
 if kind=="quadratic":return np.sqrt(np.mean(c*c,axis=1))
 if kind=="geometric":
  o=np.zeros(len(c));pos=np.all(c>0,axis=1)
  o[pos]=np.exp(np.mean(np.log(c[pos]),axis=1));return o
 if kind=="harmonic":
  o=np.zeros(len(c));pos=np.all(c>0,axis=1)
  o[pos]=1/np.mean(1/c[pos],axis=1);return o
 if kind=="minimum":return np.min(c,axis=1)
 if kind=="penalized":return np.maximum(0,c.mean(axis=1)-.5*c.std(axis=1,ddof=0))
 if kind=="hierarchical":return np.sqrt(np.sqrt(c[:,0]*c[:,1])*c[:,2:].mean(axis=1))
 raise ValueError(kind)

def holm(p):
 p=np.asarray(p,float);n=len(p);order=np.argsort(p,kind="stable")
 adjusted=np.maximum.accumulate((n-np.arange(n))*p[order])
 out=np.empty(n);out[order]=np.minimum(1,adjusted);return out

def key(df,integ,phi,aggregation):
 mask=(df.integration==integ)&(df.aggregation==aggregation)
 mask &= df.phi0.isna() if integ=="ratio" else np.isclose(df.phi0.to_numpy(float),phi,rtol=0,atol=1e-12)
 return df.loc[mask]

def components(raw,integ,phi):
 c=raw[list(COMP)].to_numpy(float).copy()
 c[:,0]=raw["c1_ratio"].to_numpy(float) if integ=="ratio" else 1-np.exp(-raw["phi"].to_numpy(float)/phi)
 return c

def exact_signflip_mean(d,chunk=32768):
 """Enumeracion 2^20 de signos, contraste bilateral sobre |media|; exige simetria bajo H0."""
 d=np.asarray(d,float)
 check(len(d)==20 and np.isfinite(d).all(),"signflip requiere 20 diferencias")
 threshold=abs(d.sum())-1e-12
 hits=0
 # NumPy uint32 bits de las 20 diferencias, sin aleatoriedad ni Monte Carlo
 bits=np.arange(20,dtype=np.uint32)
 for start in range(0,1<<20,chunk):
  vals=np.arange(start,min(start+chunk,1<<20),dtype=np.uint32)
  signs=1-2*((vals[:,None]>>bits[None,:])&1).astype(np.int8)
  sums=signs.astype(float)@d
  hits+=int(np.count_nonzero(np.abs(sums)>=threshold))
 return hits/(1<<20)

def shapley_for_seed(central,high,kind):
 """Identidad exacta: promedio de 9 pares cruzados de ganancias.
 Shapley reemplaza componentes de un vector high por uno central en cada par;
 suma contribuciones = mean(f(central))-mean(f(high)), NO atribucion causal.
 """
 a=np.repeat(central,3,axis=0);b=np.tile(high,(3,1))
 f=np.empty((32,9),dtype=float)
 for mask in range(32):
  mixed=b.copy()
  for k in range(5):
   if mask&(1<<k):mixed[:,k]=a[:,k]
  f[mask]=agg(mixed,kind)
 contrib=np.zeros(5)
 for k in range(5):
  for mask in range(32):
   if mask&(1<<k):continue
   n=mask.bit_count()
   w=math.factorial(n)*math.factorial(4-n)/math.factorial(5)
   contrib[k]+=w*np.mean(f[mask|(1<<k)]-f[mask])
 diff=np.mean(agg(central,kind))-np.mean(agg(high,kind))
 check(abs(contrib.sum()-diff)<1e-12,"Shapley no cierra algebraicamente")
 return contrib,diff

def main():
 here=Path(__file__).resolve().parent
 check(here.name=="01_Python","situar el script en 01_Python")
 root=here.parent/"02_Data"/"H7"
 inp=root/"datos_originales";out=root/"Resultados_Python"
 check(inp.is_dir() and out.is_dir(),"faltan carpetas datos_originales o Resultados_Python")
 files={n:(inp if n=="H4_original.csv" else out)/n for n in SHA}
 for n,p in files.items():
  check(p.is_file(),f"falta {p}")
  check(digest(p)==SHA[n],f"SHA256 distinto: {n}")
 outputs={
  "componentes":out/"H7_C28_H4_componentes_regionales_49.csv",
  "descomposicion":out/"H7_C29_H4_shapley_inversiones_160.csv",
  "resumen":out/"H7_C30_H4_mecanismos_inversiones.csv",
  "sensibilidad":out/"H7_C31_H4_signflip_sensibilidad.csv",
  "auditoria":out/"H7_13_auditoria_componentes_H4.json",
 }
 check(not any(p.exists() for p in outputs.values()),"ya existe alguna salida H7_13; no sobrescribir")
 raw=pd.read_csv(files["H4_original.csv"],float_precision="round_trip")
 c14=pd.read_csv(files["H7_C14_agregaciones_matematicas_48020.csv"],float_precision="round_trip")
 c24=pd.read_csv(files["H7_C24_H4_efectos_pareados_49.csv"],float_precision="round_trip")
 c25=pd.read_csv(files["H7_C25_H4_detalle_20_semillas_49.csv"],float_precision="round_trip")
 c26=pd.read_csv(files["H7_C26_H4_clasificacion_49.csv"],float_precision="round_trip")
 check(len(raw)==160 and len(c24)==196 and len(c25)==3920 and len(c26)==49,"dimensiones inesperadas")
 check(not raw.duplicated(["seed","condition"]).any(),"claves H4 duplicadas")
 seeds=sorted(raw.seed.unique().tolist())
 check(len(seeds)==20,"se esperan 20 semillas")
 for s in seeds:
  check(set(raw.loc[raw.seed==s,"condition"])==set(LOW+CENTER+HIGH),"ganancias incompletas")
 check(len(c14.query("experimento=='H4'"))==160*49,"H7_C14 H4 incompleto")
 inversions=c24.loc[(c24.measure=="C_alt")&(c24.flank=="high")&(c24.status=="inversion_significativa")].copy()
 check(len(inversions)==7,"se esperan exactamente siete inversiones")
 invkeys={(r.integration,None if pd.isna(r.phi0) else float(r.phi0),r.aggregation) for r in inversions.itertuples()}
 check(len(invkeys)==7,"inversiones duplicadas")
 selected=set(invkeys)|{("normalized",.35,"arithmetic")}
 components_rows=[];shap_rows=[];effect_cache={}
 max_recon=0.;max_h7_12=0.;max_shap=0.
 for integ,phi in INTEGRATIONS:
  for kind in AGGS:
   tmp=raw.copy()
   cc=components(raw,integ,phi)
   for j,k in enumerate(COMP):tmp[k+"_alt"]=cc[:,j]
   tmp["C_alt"]=agg(cc,kind)
   matched=key(c14.query("experimento=='H4'"),integ,phi,kind)
   check(len(matched)==160,"H7_C14 faltante")
   merged=tmp.merge(matched[["seed","condition","C_alternativo"]],on=["seed","condition"],validate="one_to_one")
   err=float(np.max(np.abs(merged.C_alt-merged.C_alternativo)))
   max_recon=max(max_recon,err)
   check(err<2e-12,f"reconstruccion H7_C14 incompatible: {integ}, {phi}, {kind}, {err}")
   seed_d=[]
   for seed in seeds:
    sub=tmp.loc[tmp.seed==seed].set_index("condition")
    a=sub.loc[list(CENTER),[k+"_alt" for k in COMP]].to_numpy(float)
    b=sub.loc[list(HIGH),[k+"_alt" for k in COMP]].to_numpy(float)
    low=sub.loc[list(LOW),[k+"_alt" for k in COMP]].to_numpy(float)
    actual=float(sub.loc[list(CENTER),"C_alt"].mean()-sub.loc[list(HIGH),"C_alt"].mean())
    seed_d.append(actual)
    rec={"integration":integ,"phi0":phi,"aggregation":kind,"seed":seed,
         "C_central":float(sub.loc[list(CENTER),"C_alt"].mean()),
         "C_high":float(sub.loc[list(HIGH),"C_alt"].mean()),
         "delta_C":actual,"C_low":float(sub.loc[list(LOW),"C_alt"].mean()),
         "Jensen_gap_central":float(np.mean(agg(a,kind))-agg(a.mean(axis=0,keepdims=True),kind)[0]),
         "Jensen_gap_high":float(np.mean(agg(b,kind))-agg(b.mean(axis=0,keepdims=True),kind)[0])}
    for j,k in enumerate(COMP):
     rec[k+"_central"]=float(a[:,j].mean())
     rec[k+"_high"]=float(b[:,j].mean())
     rec[k+"_low"]=float(low[:,j].mean())
     rec["delta_"+k]=float(a[:,j].mean()-b[:,j].mean())
    components_rows.append(rec)
    config=(integ,None if integ=="ratio" else phi,kind)
    if config in selected:
     contrib,diff=shapley_for_seed(a,b,kind)
     max_shap=max(max_shap,abs(contrib.sum()-actual))
     shap_rows.append({"integration":integ,"phi0":phi,"aggregation":kind,"seed":seed,
                       "delta_C":actual,**{"shapley_"+k:float(contrib[j]) for j,k in enumerate(COMP)},
                       "shapley_sum":float(contrib.sum()),"residual":float(contrib.sum()-actual)})
   effect_cache[(integ,None if integ=="ratio" else phi,kind)]=np.array(seed_d)
   ref=key(c24,integ,phi,kind)
   ref=ref[(ref.measure=="C_alt")&(ref.flank=="high")]
   check(len(ref)==1,"H7_C24 referencia unica")
   err12=abs(float(ref.iloc[0]["mean"])-float(np.mean(seed_d)))
   max_h7_12=max(max_h7_12,err12)
   check(err12<2e-12,"no coincide media H7_12")
 dfc=pd.DataFrame(components_rows)
 dfs=pd.DataFrame(shap_rows)
 check(len(dfc)==49*20 and len(dfs)==8*20,"filas inesperadas componentes/Shapley")
 check(max_shap<1e-12,"residuo Shapley excesivo")
 # Comparación exacta de los 20 contrastes por configuración con H7_C25
 for config,d in effect_cache.items():
  integ,phi,kind=config
  sub=key(c25,integ,float("nan") if phi is None else phi,kind)
  sub=sub[(sub.measure=="C_alt")&(sub.flank=="high")].sort_values("seed")
  check(len(sub)==20 and list(sub.seed)==seeds,"H7_C25 claves incorrectas")
  check(np.max(np.abs(sub.central_minus_flank.to_numpy(float)-d))<2e-12,"H7_C25 diferencias distintas")
 # Diagnósticos: signflip exacto 2^20 para las 7 inversiones, prueba de signos, Wilcoxon
 sensitivity=[]
 for config in sorted(invkeys,key=lambda t:(t[0],-1 if t[1] is None else t[1],t[2])):
  d=effect_cache[config]
  p_sf=exact_signflip_mean(d)
  nz=d[d!=0]
  p_sign=binomtest(int(np.sum(nz<0)),len(nz),.5,alternative="two-sided").pvalue
  p_w=float(wilcoxon(d,alternative="two-sided",zero_method="wilcox",correction=False,method="exact").pvalue)
  sensitivity.append({"integration":config[0],"phi0":config[1],"aggregation":config[2],
                      "n":20,"mean":float(d.mean()),"n_negative":int((d<0).sum()),
                      "p_signflip_exact_two_sided_mean":p_sf,
                      "p_sign_exact_two_sided":p_sign,
                      "p_wilcoxon_two_sided_H7_12_convention":p_w})
 dfsens=pd.DataFrame(sensitivity)
 dfsens["p_signflip_Holm_7_exploratorio"]=holm(dfsens.p_signflip_exact_two_sided_mean)
 dfsens["p_sign_Holm_7_exploratorio"]=holm(dfsens.p_sign_exact_two_sided)
 # Shapley resúmenes de las siete inversiones y referencia aritmética basal
 summary=[]
 for config in sorted(selected,key=lambda t:(t[0],-1 if t[1] is None else t[1],t[2])):
  integ,phi,kind=config
  part=key(dfs,integ,float("nan") if phi is None else phi,kind)
  reg=key(dfc,integ,float("nan") if phi is None else phi,kind)
  d=part.delta_C.to_numpy(float)
  check(len(part)==20 and len(reg)==20,"faltan 20 semillas")
  rec={"integration":integ,"phi0":phi,"aggregation":kind,
       "inversion_H7_12":config in invkeys,
       "delta_C_media":float(d.mean()),
       "n_delta_C_negativa":int((d<0).sum()),
       "Jensen_gap_central_medio":float(reg.Jensen_gap_central.mean()),
       "Jensen_gap_high_medio":float(reg.Jensen_gap_high.mean()),
       "diferencia_Jensen_gap":float((reg.Jensen_gap_central-reg.Jensen_gap_high).mean())}
  for k in COMP:
   rec["delta_"+k+"_medio"]=float(reg["delta_"+k].mean())
   rec["shapley_"+k+"_medio"]=float(part["shapley_"+k].mean())
  rec["cierre"]=float(sum(rec["shapley_"+k+"_medio"] for k in COMP)-rec["delta_C_media"])
  check(abs(rec["cierre"])<1e-12,"descomposicion media no cierra")
  summary.append(rec)
 dfsummary=pd.DataFrame(summary)
 # Salvaguardas de decisión: 7 inversiones y 32/49 mantenidas H7_12
 check(int(c26.H4_reproduced.sum())==32,"H7_C26 no mantiene 32")
 for config in invkeys:
  sub=key(c26,config[0],float("nan") if config[1] is None else config[1],config[2])
  check(len(sub)==1 and not bool(sub.iloc[0].H4_reproduced),"inversion clasificada como H4 mantenida")
 for p,df in [(outputs["componentes"],dfc),(outputs["descomposicion"],dfs),
              (outputs["resumen"],dfsummary),(outputs["sensibilidad"],dfsens)]:
  df.to_csv(p,index=False,float_format="%.17g")
 report={
  "estado":"H7_13_EXPLORATORIO_NO_REEMPLAZA_H1_H6",
  "n_configuraciones":49,"n_semillas":20,"n_inversiones":7,
  "n_componentes":len(dfc),"n_shapley":len(dfs),"n_resumen":len(dfsummary),
  "n_sensibilidad":len(dfsens),"max_error_C14":max_recon,
  "max_error_media_H7_12":max_h7_12,"max_error_cierre_shapley":max_shap,
  "H4_mantenida_H7_12":32,
  "signflip": "2^20 combinaciones de signos, bilateral, estadistico suma/media; requiere simetria/intercambiabilidad de signos bajo H0",
  "shapley":"Descomposicion algebraica simetrica de 9 pares cruzados de ganancias por semilla; no causal",
  "jensen":"Media de f(componentes) menos f(media de componentes) por region; diagnostico de no linealidad",
  "multiplicidad":"Holm 7 inversiones exploratorio y post-seleccion; NO correccion global de 49 configuraciones",
  "fuentes_sha256":SHA,
  "codigo_sha256":digest(Path(__file__).resolve()),
  "entorno":{"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,
            "scipy":scipy.__version__,"plataforma":platform.platform()},
  "salidas_sha256":{p.name:digest(p) for k,p in outputs.items() if k!="auditoria"},
  "advertencias":["No se modifican fuentes ni H1-H6/H7 previos.",
                 "La prueba signflip de medias no contrasta el mismo estimando que Wilcoxon.",
                 "El ajuste Holm de siete inversiones es post-seleccion y no otorga control confirmatorio global.",
                 "La descomposicion Shapley es algebraica, dependiente de las funciones elegidas, no causal.",
                 "No se generan imagenes ni SVG."]
 }
 outputs["auditoria"].write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
 print("H7_13 COMPLETADO",len(dfc),"filas componentes,",len(dfs),"Shapley,",len(dfsummary),"resumen,",len(dfsens),"sensibilidad")
 print("Errores máximos",max_recon,max_h7_12,max_shap)
 print(dfsummary[["integration","phi0","aggregation","delta_C_media"]+["shapley_"+k+"_medio" for k in COMP]].to_string(index=False))
 print(dfsens[["integration","phi0","aggregation","p_signflip_exact_two_sided_mean","p_signflip_Holm_7_exploratorio"]].to_string(index=False))

if __name__=="__main__":
 main()
