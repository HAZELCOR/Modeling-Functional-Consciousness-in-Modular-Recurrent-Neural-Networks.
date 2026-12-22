#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H7_11 — Re-evaluación exploratoria de H1–H5 bajo 49 combinaciones
(7 integraciones x 7 agregaciones) con pesos iguales, sin figuras.
Preserva la inferencia histórica y separa rutas numéricas de H7_10B.
Ejecutar desde Proyecto_IEEE/01_Python: python3 H7_11_inferencia_agregaciones.py
"""
from __future__ import annotations
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon, rankdata

SEED=20261208
ALPHA=.05
N_PERM=10000
SCALES=(.1,.2,.35,.5,.75,1.)
METHODS=("arithmetic","quadratic","geometric","harmonic","minimum","penalized","hierarchical")
EXPECTED={
"H1_resultados(1).csv":"ff4f0227006f6929d7270ccc0d4f94e7e6848cad31dcb442d7b2fc86625d5bf5",
"H2_original.csv":"0425506dcbace9f0be6aec427bf3f7bc614f2772af2bcdc9f8fd8b1e86c66f96",
"H3_original.csv":"f365532b24165e676fa61b21f9faff77d9ddcfa00ededb3fc9428e68bfec2a84",
"H3_levels_original.csv":"12f22898eb82ffa133dff67d13923b43f8ae066d0ff180103a69a2b0ed0d023c",
"H4_original.csv":"3c3e1ca18561687937e3245d83d093717655a0b8065008c9f4f6f82a3e84c502",
"H5_original.csv":"f549c7d07eb4eebdae44676e517aff0823212a54a994e8be9a4dbbda9bbba04e",
"H7_C14_agregaciones_matematicas_48020.csv":"c7f7b37edcc8689bd015d203c158f89c8c9f84a2b289f8f13610cf4476293283",
"H7_C17_auditoria_c1_escala_basal_980.csv":"3185abc2e0c50fa248f0b238c3fdfaeb337fe7fef638186ddd468ef67bd17dc6",
"H7_C18_impacto_geometrica_jerarquica_1960.csv":"5ade3f2049e319a07efd797363d34d9366788fcec60e8087fa30c9b8a461269f",
}
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def check(cond,msg):
    if not cond:raise ValueError("AUDITORIA H7_11: "+msg)
def holm(p):
    p=np.asarray(p,float)
    order=np.argsort(p,kind="stable")
    a=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    out=np.empty_like(a);out[order]=a
    return out
def wilcox(d,alternative="two-sided",mode="exact"):
    d=np.asarray(d,float)
    check(d.shape==(20,) and np.isfinite(d).all(),"diferencias Wilcoxon invalidas")
    if np.all(d==0):return 1.
    # exact: reproduce la convención H1/H2/H4 (SciPy exact con ceros/empates
    # puede ser conservadora; no se presenta como permutación exacta con empates).
    with np.errstate(all="ignore"):
        return float(wilcoxon(d,alternative=alternative,zero_method="wilcox",
                              correction=(mode=="approx"),
                              method=mode).pvalue)
def aggregate(x,method):
    x=np.asarray(x,float)
    check(x.ndim==2 and x.shape[1]==5 and np.isfinite(x).all(),"componentes invalidos")
    x=np.clip(x,0,1)
    if method=="arithmetic":return x.mean(1)
    if method=="quadratic":return np.sqrt(np.mean(x*x,axis=1))
    if method=="geometric":
        out=np.zeros(len(x));good=np.all(x>0,axis=1)
        out[good]=np.exp(np.mean(np.log(x[good]),axis=1));return out
    if method=="harmonic":
        out=np.zeros(len(x));good=np.all(x>0,axis=1)
        out[good]=1/np.mean(1/x[good],axis=1);return out
    if method=="minimum":return x.min(1)
    if method=="penalized":return np.maximum(0,x.mean(1)-.5*x.std(1,ddof=0))
    if method=="hierarchical":return np.sqrt(np.sqrt(x[:,0]*x[:,1])*x[:,2:].mean(1))
    raise ValueError(method)
def key(mode,scale,agg):return f"{mode}|{scale if scale is not None else 'NA'}|{agg}"
def normal_c1(phi,scale,route):
    if route in ("naive","historical"):return np.clip(1-np.exp(-phi/scale),0,1)
    if route=="stable":return np.clip(-np.expm1(-phi/scale),0,1)
    raise ValueError(route)
def calc(df,mode,scale,method,route="historical"):
    x=df[[f"c{i}" for i in range(1,6)]].to_numpy(float).copy()
    if mode=="ratio":x[:,0]=df.c1_ratio.to_numpy(float)
    elif route=="historical" and abs(scale-.35)<1e-12:
        x[:,0]=df.c1.to_numpy(float)
    else:x[:,0]=normal_c1(df.phi.to_numpy(float),scale,route)
    return aggregate(x,method)
def paired(df,metric,control,case):
    a=df.loc[df.condition==control,["seed",metric]].set_index("seed").sort_index()
    b=df.loc[df.condition==case,["seed",metric]].set_index("seed").sort_index()
    check(len(a)==len(b)==20 and a.index.equals(b.index),f"parejas {control}/{case}")
    return a[metric].to_numpy(float)-b[metric].to_numpy(float)
def ranked(x):
    r=rankdata(x,method="average").astype(float)
    r-=r.mean();n=np.linalg.norm(r)
    check(n>0,"rango constante")
    return r/n
def h3_test(df,levels,perms):
    # H3: 28 condiciones distintas; baseline y ge_1.0 son duplicadas.
    a=df.loc[df.condition=="baseline"].sort_values("seed")
    b=df.loc[df.condition=="ge_1.0"].sort_values("seed")
    check(len(a)==len(b)==20 and np.allclose(a.C_alt,b.C_alt,atol=1e-12,rtol=0),
          "H3 baseline y ge_1.0 no coinciden")
    tmp=df.loc[df.condition!="ge_1.0",["seed","condition","C_alt"]].merge(
        levels[["seed","condition","k_mean","L"]],on=["seed","condition"],validate="one_to_one")
    g=tmp.groupby("condition",sort=True)[["C_alt","k_mean","L"]].mean()
    check(len(g)==28 and len(tmp)==560,"H3 no contiene 28 condiciones")
    r=ranked(g.C_alt.to_numpy(float))
    rk=ranked(g.k_mean.to_numpy(float));rl=ranked(g.L.to_numpy(float))
    rho=np.array([r@rk,r@rl])
    p=np.array([(1+np.count_nonzero(np.abs(v[perms]@r)>=abs(rr)-1e-14))/(len(perms)+1)
                 for v,rr in [(rk,rho[0]),(rl,rho[1])]])
    return rho,p,holm(p)
def h4_test(df):
    levels={"low":("ge_0.5","ge_0.75"),
            "central":("ge_1.0","ge_1.25","ge_1.5"),
            "high":("ge_3.0","ge_3.5","ge_4.0")}
    check(set(df.condition)==set(sum((list(v) for v in levels.values()),[])),
          "H4 ganancias inesperadas")
    vals={}
    for metric in ("C_alt","accuracy"):
        piv=df.pivot(index="seed",columns="condition",values=metric).sort_index()
        check(piv.shape==(20,8) and piv.notna().all().all(),"H4 diseño incorrecto")
        means={name:piv[list(cs)].mean(axis=1).to_numpy(float) for name,cs in levels.items()}
        for flank in ("low","high"):
            vals[(metric,flank)]=means["central"]-means[flank]
    order=[("C_alt","low"),("C_alt","high"),("accuracy","low"),("accuracy","high")]
    ps=np.array([wilcox(vals[k],"two-sided","exact") for k in order])
    adj=holm(ps)
    return order,vals,ps,adj
def h5_test(df):
    lv=(.3,.5,.7,.8,.9,.95)
    names=["baseline"]+[f"prune_{v}" for v in lv]
    check(set(df.condition)==set(names),"H5 niveles inesperados")
    diffs=[];labels=[]
    for metric in ("C_alt","accuracy"):
        for level in lv:
            diffs.append(paired(df,metric,"baseline",f"prune_{level}"))
            labels.append((metric,level))
    # Exactitud no se reestima ni se modifica.
    p=np.array([wilcox(x,"greater","approx") for x in diffs])
    adj=holm(p)
    first={}
    for metric in ("C_alt","accuracy"):
        good=[level for (m,level),a,delta in zip(labels,adj,diffs)
              if m==metric and a<ALPHA and np.mean(delta)>0]
        first[metric]=min(good) if good else np.nan
    return labels,diffs,p,adj,first
def main():
    here=Path(__file__).resolve().parent
    check(here.name=="01_Python" and (here.parent/"02_Data").is_dir(),
          "colocar en Proyecto_IEEE/01_Python")
    root=here.parent/"02_Data"/"H7"
    orig=root/"datos_originales"; out=root/"Resultados_Python"
    paths={name:(orig/name if name.endswith("_original.csv") or name=="H1_resultados(1).csv"
                 else out/name) for name in EXPECTED}
    # H3 levels es fuente original.
    paths["H3_levels_original.csv"]=orig/"H3_levels_original.csv"
    for name,p in paths.items():
        check(p.is_file(),f"archivo faltante: {p}")
        check(sha(p)==EXPECTED[name],f"SHA-256 distinto: {name}")
    names=("H7_C20_H1_H5_pruebas_agregaciones.csv",
           "H7_C21_H1_H5_decisiones_49.csv",
           "H7_C22_H1_H3_sensibilidad_numerica.csv",
           "H7_C23_H1_H5_resumen_por_agregacion.csv",
           "H7_11_auditoria_inferencial.json")
    outputs=[out/n for n in names]
    check(not any(p.exists() for p in outputs),
          "Hay salidas H7_11 existentes; no se sobrescriben.")
    raw={e:pd.read_csv(paths[n]) for e,n in [
        ("H1","H1_resultados(1).csv"),("H2","H2_original.csv"),
        ("H3","H3_original.csv"),("H4","H4_original.csv"),("H5","H5_original.csv")]}
    lev=pd.read_csv(paths["H3_levels_original.csv"])
    for e,n in zip(("H1","H2","H3","H4","H5"),(40,60,580,160,140)):
        df=raw[e]
        check(len(df)==n and not df.duplicated(["seed","condition"]).any(),f"diseño {e}")
        check(df.seed.nunique()==20,f"20 semillas {e}")
    c14=pd.read_csv(paths["H7_C14_agregaciones_matematicas_48020.csv"])
    check(len(c14)==48020 and not c14.duplicated(
        ["experimento","seed","condition","integration","phi0","aggregation"]).any(),
        "C14 dimensiones o claves incorrectas")
    rng=np.random.default_rng(SEED)
    perms=np.stack([rng.permutation(28) for _ in range(N_PERM)])
    details=[]; decisions=[]; sensitivity=[]
    variants=[("normalized",s) for s in SCALES]+[("ratio",None)]
    for mode,scale in variants:
      for method in METHODS:
        k=key(mode,scale,method)
        frames={}
        for e,df in raw.items():
            frame=df.copy()
            frame["C_alt"]=calc(df,mode,scale,method)
            frames[e]=frame
            # Verificación cruzada de las 980 filas H7_C14 para esta combinación.
            ref=c14.loc[(c14.integration==mode)&
                (c14.phi0.isna() if scale is None else np.isclose(c14.phi0,scale,atol=1e-12,rtol=0))&
                (c14.aggregation==method)&(c14.experimento==e),
                ["seed","condition","C_alternativo"]]
            compare=frame[["seed","condition","C_alt"]].merge(
                ref,on=["seed","condition"],validate="one_to_one")
            check(len(compare)==len(df) and np.max(np.abs(
                compare.C_alt-compare.C_alternativo))<2e-12,
                f"reproducción C14: {e}/{k}")
        # H1: 3 contrastes, dos respuestas inalteradas y C alternativo.
        h1keys=[("c2","ablate_3"),("C_alt","ablate_3"),("accuracy","ablate_3")]
        h1d=[paired(frames["H1"],m,"baseline",c) for m,c in h1keys]
        h1p=np.array([wilcox(d,"two-sided","exact") for d in h1d]);h1a=holm(h1p)
        # H2: phi (sin cambiar) y C; dos particiones cada una.
        h2keys=[("phi","split_A"),("phi","split_B"),
                ("C_alt","split_A"),("C_alt","split_B")]
        h2d=[paired(frames["H2"],m,"baseline",c) for m,c in h2keys]
        h2p=np.array([wilcox(d,"two-sided","exact") for d in h2d]);h2a=holm(h2p)
        rho,h3p,h3a=h3_test(frames["H3"],lev,perms)
        h4keys,h4d,h4p,h4a=h4_test(frames["H4"])
        h5keys,h5d,h5p,h5a,first=h5_test(frames["H5"])
        base=dict(integration=mode,phi0=scale,aggregation=method)
        def append_test(h,metric,contrast,d,p,pa,rho_value=np.nan):
            details.append(dict(**base,hipotesis=h,medida=metric,contraste=contrast,
                n_unidades=(28 if h=="H3" else 20),
                diferencia_media=(float(np.mean(d)) if d is not None else np.nan),
                rho_spearman=rho_value,p_sin_ajuste=float(p),p_Holm=float(pa),
                significativo_Holm=bool(pa<ALPHA),
                diferencia_positiva=(bool(np.mean(d)>0) if d is not None else bool(rho_value>0)),
                familia_holm={"H1":3,"H2":4,"H3":2,"H4":4,"H5":12}[h],
                inferencia="EXPLORATORIA_H7_11"))
        for (m,c),dd,p,pa in zip(h1keys,h1d,h1p,h1a):append_test("H1",m,c,dd,p,pa)
        for (m,c),dd,p,pa in zip(h2keys,h2d,h2p,h2a):append_test("H2",m,c,dd,p,pa)
        for i,m in enumerate(("k_mean","L")):
            append_test("H3","C_alt",f"Spearman_C_{m}",None,h3p[i],h3a[i],rho[i])
        for (m,flank),p,pa in zip(h4keys,h4p,h4a):
            append_test("H4",m,"central_minus_"+flank,h4d[(m,flank)],p,pa)
        for (m,lv),dd,p,pa in zip(h5keys,h5d,h5p,h5a):
            append_test("H5",m,f"baseline_minus_prune_{lv}",dd,p,pa)
        h1=bool(np.all((h1a<ALPHA)&(np.array([d.mean() for d in h1d])>0)))
        h2=bool(np.all((h2a<ALPHA)&(np.array([d.mean() for d in h2d])>0)))
        h3=bool(rho[0]>0 and h3a[0]<ALPHA)
        h4=bool(np.all((h4a<ALPHA)&(np.array([h4d[t].mean() for t in h4keys])>0)))
        h5=bool(np.isfinite(first["C_alt"]) and np.isfinite(first["accuracy"])
                and first["C_alt"]<first["accuracy"])
        decisions.append(dict(**base,H1=h1,H2=h2,H3_kappa=h3,
             H3_L_positiva_significativa=bool(rho[1]>0 and h3a[1]<ALPHA),
             H4=h4,H5_precedencia_grupal=h5,
             H5_primera_poda_C=first["C_alt"],H5_primera_poda_accuracy=first["accuracy"],
             cinco_criterios=bool(h1 and h2 and h3 and h4 and h5),
             H3_rho_kappa=float(rho[0]),H3_rho_L=float(rho[1]),
             H3_p_Holm_kappa=float(h3a[0]),H3_p_Holm_L=float(h3a[1])))
    # Prueba de sensibilidad numérica basal: H1 y H3 para dos agregaciones.
    # Mismo conjunto de permutaciones para garantizar comparabilidad.
    for e in ("H1","H3"):
      for method in ("geometric","hierarchical"):
        route_results={}
        for route in ("naive","stable"):
            frame=raw[e].copy()
            frame["C_alt"]=calc(frame,"normalized",.35,method,route)
            if e=="H1":
                diffs=[paired(frame,m,"baseline","ablate_3") for m in ("c2","C_alt","accuracy")]
                p=np.array([wilcox(d,"two-sided","exact") for d in diffs]);a=holm(p)
                route_results[route]=(bool(np.all((a<ALPHA)&(np.array([d.mean() for d in diffs])>0))),
                                       float(a[1]),float(np.mean(diffs[1])),np.nan,np.nan)
            else:
                rho,p,a=h3_test(frame,lev,perms)
                route_results[route]=(bool(rho[0]>0 and a[0]<ALPHA),
                                       float(a[0]),np.nan,float(rho[0]),float(rho[1]))
        a,b=route_results["naive"],route_results["stable"]
        sensitivity.append(dict(experimento=e,aggregation=method,phi0=.35,
             criterio_naive=a[0],criterio_expm1=b[0],cambia_decision=bool(a[0]!=b[0]),
             p_Holm_naive=a[1],p_Holm_expm1=b[1],
             diferencia_media_naive=a[2],diferencia_media_expm1=b[2],
             rho_kappa_naive=a[3],rho_kappa_expm1=b[3],
             rho_L_naive=a[4],rho_L_expm1=b[4]))
    tests=pd.DataFrame(details)
    decision=pd.DataFrame(decisions)
    sens=pd.DataFrame(sensitivity)
    summary=decision.groupby("aggregation",sort=False,dropna=False).agg(
        n=("cinco_criterios","size"),H1=("H1","sum"),H2=("H2","sum"),
        H3_kappa=("H3_kappa","sum"),H4=("H4","sum"),
        H5=("H5_precedencia_grupal","sum"),
        cinco_criterios=("cinco_criterios","sum")).reset_index()
    check(len(tests)==49*(3+4+2+4+12) and len(decision)==49
          and len(sens)==4 and len(summary)==7,"dimensiones salidas")
    out.mkdir(parents=True,exist_ok=True)
    for df,p in zip((tests,decision,sens,summary),outputs[:4]):
        df.to_csv(p,index=False,float_format="%.17g")
    basal=decision.loc[(decision.integration=="normalized")&
         np.isclose(decision.phi0,.35)&(decision.aggregation=="arithmetic")]
    check(len(basal)==1 and bool(basal.iloc[0][["H1","H2","H3_kappa","H4","H5_precedencia_grupal"]].all()),
          "referencia aritmética original no reproducida")
    audit=dict(estado="H7_11_EXPLORATORIO_NO_REEMPLAZA_CONFIRMATORIOS",
       fuentes_sha256={n:sha(p) for n,p in paths.items()},
       codigo_sha256=sha(Path(__file__).resolve()),
       entorno=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,
                    scipy=scipy.__version__,plataforma=platform.platform()),
       n_configuraciones=49,n_pruebas=len(tests),n_sensibilidad=len(sens),
       n_permutaciones_H3=N_PERM,semilla_permutaciones=SEED,
       familia_Holm_por_configuracion={"H1":3,"H2":4,"H3":2,"H4":4,"H5":12},
       Wilcoxon_H1_H2_H4="two-sided, scipy method=exact; empates/ceros requieren cautela",
       incidencia_H1_historica="Tabla original H1 informa p_Holm=0.0001435375973558; scipy two-sided exact produce otro valor. Las decisiones coinciden, pero los p historicos NO se reemplazan.",
       Wilcoxon_H5="greater, scipy method=approx, correction=True, zero_method=wilcox; exploratorio",
       H3="28 medias de condiciones; Spearman; 10000 permutaciones bilaterales; Holm 2",
       referencia_aritmetica_basal=basal.iloc[0].to_dict(),
       resultados={col:int(decision[col].sum()) for col in
           ("H1","H2","H3_kappa","H4","H5_precedencia_grupal","cinco_criterios")},
       cambios_decision_numerica=int(sens.cambia_decision.sum()),
       limitaciones=[
         "49 configuraciones dependientes, no 49 experimentos independientes.",
         "Se mantienen pesos iguales; no se evalúa interacción de pesos y agregaciones.",
         "No se reestiman c2, accuracy ni phi, que permanecen inalterados.",
         "H1 y H2 conservan sus familias Holm de 3 y 4 contrastes.",
         "H1: los p historicos no coinciden con Wilcoxon bilateral exacto; el p historico corresponde aproximadamente a cola unilateral con aproximacion normal y correccion. NO se modifica el articulo.",
         "H3 no exige significación C-L, originalmente no respaldada.",
         "H4 usa regiones por semilla y Holm en cuatro pruebas.",
         "H5 precedencia grupal es primer nivel Holm-significativo de C antes de accuracy; no implica precedencia individual.",
         "H5 usa aproximación Wilcoxon exploratoria; no sustituye el protocolo confirmatorio original.",
         "H7_10B compara dos rutas solo en H1/H3, phi0=0.35, geométrica/jerárquica.",
         "La familia Holm se controla dentro de cada configuración, no entre las 49.",
         "Las variantes de integración causal-temporal y PCA permanecen fuera del alcance.",
         "No se modifican H1-H6 ni H7 previos; no se generan imágenes."
       ],
       salidas_sha256={p.name:sha(p) for p in outputs[:4]})
    outputs[4].write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False,
                                    default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),
                          encoding="utf-8")
    print("H7_11 completado:",len(decision),"configuraciones;",len(tests),"contrastes")
    print("Criterios:",audit["resultados"])
    print("Cambios de decisión naive vs expm1:",audit["cambios_decision_numerica"])
    for p in outputs:print(p)
if __name__=="__main__":
    try:main()
    except Exception as exc:
        print("H7_11 DETENIDO:",repr(exc),file=sys.stderr)
        sys.exit(1)
