#!/usr/bin/env python3
"""H7 — sensibilidad exploratoria de H2 y H3 sobre datos CONFIRMATORIOS archivados.
No modifica ni sobrescribe las fuentes ni sustituye análisis originales.
Salidas nuevas: H7_H2_H3_variantes.csv, H7_H2_H3_resumen.csv, H7_integridad.json.
Ejemplo:
 python H7_03_extender_H2_H3.py --h2 "experiment_results(20261208-071744).csv" \
 --recurrent "experiment_results(20261208-071857).csv" \
 --levels "levels_results(6).csv" --out nueva_carpeta
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon,spearmanr

REQUIRED={"seed","condition","phi","c1","c1_ratio","c2","c3","c4","c5","C","accuracy"}
PHI_GRID=(0.10,0.20,0.35,0.50,0.75,1.00)
BASE_PHI=0.35

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(df,name):
    assert REQUIRED.issubset(df.columns),(name,sorted(REQUIRED-set(df.columns)))
    assert not df.duplicated(["seed","condition"]).any(),name
    assert df[list(REQUIRED)].notna().all().all(),name
    assert np.allclose(df.C,df[["c1","c2","c3","c4","c5"]].mean(axis=1),atol=1e-10),name
    assert np.allclose(df.c1,np.clip(-np.expm1(-df.phi/BASE_PHI),0,1),atol=1e-9),name
def variant(df,integ,phi0,w):
    c1=(np.clip(-np.expm1(-df.phi.to_numpy(float)/phi0),0,1)
        if integ=="normalized" else df.c1_ratio.to_numpy(float))
    components=np.column_stack([c1,df[["c2","c3","c4","c5"]].to_numpy(float)])
    return np.clip(components,0,1) @ w
def holm(ps):
    p=np.array(ps,float)
    order=np.argsort(p)
    adj=np.empty(len(p))
    adj[order]=np.maximum.accumulate(np.minimum(1,p[order]*(len(p)-np.arange(len(p)))))
    return adj
def main():
    x=argparse.ArgumentParser()
    x.add_argument("--h2",type=Path,required=True)
    x.add_argument("--recurrent",type=Path,required=True)
    x.add_argument("--levels",type=Path,required=True)
    x.add_argument("--out",type=Path,required=True)
    x.add_argument("--weight-seed",type=int,default=20261208)
    x.add_argument("--n-weights",type=int,default=500)
    a=x.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError("Carpeta de salida no vacía: "+str(a.out))
    h2=pd.read_csv(a.h2); rec=pd.read_csv(a.recurrent); levels=pd.read_csv(a.levels)
    check(h2,"H2");check(rec,"recurrent")
    assert len(h2)==60 and h2.seed.nunique()==20 and set(h2.condition)=={"baseline","split_A","split_B"}
    assert len(rec)==580 and rec.seed.nunique()==20 and rec.condition.nunique()==29
    assert len(levels)==580 and levels.seed.nunique()==20 and levels.condition.nunique()==29
    assert not levels.duplicated(["seed","condition"]).any()
    assert levels[["k_mean","L"]].notna().all().all()
    matched=h2.merge(rec,on=["seed","condition"],suffixes=("_h2","_rec"),validate="one_to_one")
    assert len(matched)==60
    for col in sorted(REQUIRED-{"seed","condition"}):
        assert np.allclose(matched[f"{col}_h2"],matched[f"{col}_rec"],atol=1e-12),col
    joint=rec.merge(levels[["seed","condition","k_mean","L"]],on=["seed","condition"],validate="one_to_one")
    assert len(joint)==580
    # La condición ge_1.0 es idéntica a baseline y se descarta SOLO en el análisis H3.
    b=joint[joint.condition=="baseline"].set_index("seed").sort_index()
    ge=joint[joint.condition=="ge_1.0"].set_index("seed").sort_index()
    for col in ("phi","c1","c2","c3","c4","c5","C","k_mean","L"):
        assert np.allclose(b[col],ge[col],atol=1e-12),col
    h3=joint[joint.condition!="ge_1.0"].copy()
    assert h3.condition.nunique()==28 and len(h3)==560
    # Orden estable, independiente del orden interno de pandas
    h2=h2.sort_values(["seed","condition"]).reset_index(drop=True)
    h3=h3.sort_values(["seed","condition"]).reset_index(drop=True)
    conditions=sorted(h3.condition.unique())
    target=h3.groupby("condition")[["k_mean","L"]].mean().reindex(conditions)
    assert len(target)==28
    weights=[("equal",np.ones(5)/5)]
    weights += [(f"dirichlet_{i+1:03d}",w)
                for i,w in enumerate(np.random.default_rng(a.weight_seed).dirichlet(np.ones(5),size=a.n_weights))]
    configs=[("normalized",v) for v in PHI_GRID]+[("ratio",None)]
    out=[]
    for integ,phi0 in configs:
        for wid,w in weights:
            cc2=variant(h2,integ,phi0,w)
            hh=h2.assign(C_variant=cc2).pivot(index="seed",columns="condition",values=["phi","C_variant"])
            checks=[]
            for metric in ("phi","C_variant"):
                for cond in ("split_A","split_B"):
                    dd=(hh[metric]["baseline"]-hh[metric][cond]).to_numpy(float)
                    p=float(wilcoxon(dd,alternative="two-sided",method="auto").pvalue)
                    checks.append((metric,cond,float(dd.mean()),p))
            adj=holm([r[3] for r in checks])
            h2ok=all(r[2]>0 and adj[i]<0.05 for i,r in enumerate(checks))
            cc3=variant(h3,integ,phi0,w)
            cmean=h3.assign(C_variant=cc3).groupby("condition").C_variant.mean().reindex(conditions)
            rk=float(spearmanr(cmean.to_numpy(),target.k_mean.to_numpy()).statistic)
            rl=float(spearmanr(cmean.to_numpy(),target.L.to_numpy()).statistic)
            # Solo la dirección y el tamaño descriptivos de H3, NO reemplaza tests Holm por permutación.
            out.append(dict(integration=integ,phi0=phi0,weight_id=wid,
                            **{f"lambda{k+1}":float(v) for k,v in enumerate(w)},
                            h2_four_reductions_holm=bool(h2ok),
                            h2_first_C_splitA=float(checks[2][2]),
                            h2_first_C_splitB=float(checks[3][2]),
                            h2_max_p_holm=float(max(adj)),
                            h3_spearman_C_kmean=rk,
                            h3_spearman_C_L=rl,
                            h3_both_rho_positive=bool(rk>0 and rl>0)))
    outdf=pd.DataFrame(out)
    assert len(outdf)==7*(a.n_weights+1)
    a.out.mkdir(exist_ok=False,parents=True)
    outdf.to_csv(a.out/"H7_H2_H3_variantes.csv",index=False)
    summary=outdf.groupby(["integration","phi0"],dropna=False).agg(
        configuraciones=("weight_id","size"),
        H2_proporcion_contrastes_positivos_Holm=("h2_four_reductions_holm","mean"),
        H3_rho_C_kmean_mediana=("h3_spearman_C_kmean","median"),
        H3_rho_C_L_mediana=("h3_spearman_C_L","median"),
        H3_proporcion_ambas_correlaciones_positivas=("h3_both_rho_positive","mean")
    ).reset_index()
    summary.to_csv(a.out/"H7_H2_H3_resumen.csv",index=False)
    orig=outdf[(outdf.integration=="normalized")&(outdf.phi0==0.35)&(outdf.weight_id=="equal")].iloc[0].to_dict()
    integrity=dict(stage="exploratorio_parcial_no_confirmatorio",sources={
        "H2_60":digest(a.h2),"recurrent_580":digest(a.recurrent),"levels_580":digest(a.levels)},
        tests={"H2_subset_recurrent_exact":True,"ge_1_0_equals_baseline":True,
               "c1_phi0_035_reconstructable":True,"C_mean_of_components":True},
        h2_n_seeds=20,h2_n_rows=60,h3_n_unique_conditions=28,h3_n_original_rows=580,
        h3_n_used_seed_condition_records=560,n_configs=len(outdf),
        h3_primary_reference_equal=orig,
        key_limitation="H3: correlaciones descriptivas: NO se han reestimado los 10 000 tests permutacionales/Holm para cada variante. El criterio confirmatorio H3 no se puede asignar solo por rho. H4 requiere datos confirmatorios específicos; variante causal no reconstruible de CSV. No reemplazar análisis H1-H5." )
    (a.out/"H7_H2_H3_integridad.json").write_text(json.dumps(integrity,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    print("SALIDA",a.out)
    print("Variantes",len(outdf))
    print("H2 respaldada",int(outdf.h2_four_reductions_holm.sum()))
    print("H3 ambos rho >0",int(outdf.h3_both_rho_positive.sum()))
    print("H3 original C-kmean, C-L:",orig["h3_spearman_C_kmean"],orig["h3_spearman_C_L"])
if __name__=="__main__": main()
