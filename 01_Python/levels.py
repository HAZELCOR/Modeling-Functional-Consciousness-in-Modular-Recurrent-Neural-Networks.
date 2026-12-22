                                                                                                                                                                                                                                              
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import r2_score,roc_auc_score
from cmodel import ModelConfig,run_trials,make_patterns


def chance_corrected_accuracy(acc,chance):
    return float(np.clip((acc-chance)/(1-chance),0,1))


def ridge_accuracy(train_z,train_y,test_z,test_y,nclasses,ridge=.01):
    reader=Ridge(alpha=ridge).fit(train_z,np.eye(nclasses)[train_y])
    yhat=reader.predict(test_z).argmax(axis=1)
    return float(np.mean(yhat==test_y)),yhat


def dataset(cfg,W,patterns,seed,num=200,amp_low=.1,amp_high=1.,**kwargs):
    rng=np.random.default_rng(seed)
    labels=rng.integers(0,4,size=num)
    amps=rng.uniform(amp_low,amp_high,size=num)
    z=run_trials(cfg,W,labels,amps,patterns,seed+1000,**kwargs)
    return z,labels,amps


def cognitive_indicators(cfg:ModelConfig,W,seed:int=100,ntrain=200,ntest=200,tau=.25,ablate=None,coupling=1.):
                                                                                                                                                                                                                                
    pt=make_patterns(cfg.d,seed+500)
    train,yt,at=dataset(cfg,W,pt,seed+11,ntrain,ablate=ablate,coupling=coupling)
    test,yv,av=dataset(cfg,W,pt,seed+22,ntest,ablate=ablate,coupling=coupling)
    features=lambda z,module:z[:,-1,module,:]
    k1_acc,_=ridge_accuracy(features(train,1),yt,features(test,1),yv,4)
    k1=chance_corrected_accuracy(k1_acc,.25)
    rng=np.random.default_rng(seed+1100)
    corrupt=pt[yv].copy()
    for b in range(len(corrupt)):
        flips=rng.choice(cfg.d,max(1,round(.25*cfg.d)),replace=False)
        corrupt[b,flips]*=-1
    corrupted=run_trials(cfg,W,yv,av,pt,seed+1500,custom_stimuli=corrupt,ablate=ablate,coupling=coupling)
    k2_acc,_=ridge_accuracy(features(train,1),yt,features(corrupted,1),yv,4)
    k2=chance_corrected_accuracy(k2_acc,.25)
    k3_acc,pred=ridge_accuracy(features(train,5),yt,features(test,5),yv,4)
    k3=chance_corrected_accuracy(k3_acc,.25)
                                                                                 
                                                                      
    def balanced_second_labels(first, rng):
        n = len(first)
        if n % 2 != 0:
            raise ValueError("ntrain y ntest deben ser pares.")
        second = first.copy()
        different_idx = rng.choice(n, size=n // 2, replace=False)
        offsets = rng.integers(1, 4, size=n // 2)
        second[different_idx] = (first[different_idx] + offsets) % 4
        return second

    rng = np.random.default_rng(seed + 3300)
    st = balanced_second_labels(yt, rng)
    sv = balanced_second_labels(yv, rng)
    relation_train=run_trials(cfg,W,yt,at,pt,seed+3400,second_labels=st,ablate=ablate,coupling=coupling)
    relation_test=run_trials(cfg,W,yv,av,pt,seed+3500,second_labels=sv,ablate=ablate,coupling=coupling)
    btrain=(yt==st).astype(int);btest=(yv==sv).astype(int)
    k4_acc,_=ridge_accuracy(features(relation_train,5),btrain,
                             features(relation_test,5),btest,2)
    k4=chance_corrected_accuracy(k4_acc,.5)
    rewards=np.linspace(0,1,4)
    model=Ridge(alpha=.01).fit(features(train,4),rewards[yt])
    val_pred=model.predict(features(test,4))
    k5=float(np.clip(r2_score(rewards[yv],val_pred),0,1))
    pairs=np.array([(i,j) for i in range(4) for j in range(i+1,4)])
    rng=np.random.default_rng(seed+4400)
    ctrain=rng.integers(0,6,size=ntrain);ctest=rng.integers(0,6,size=ntest)
    comptr=(pt[pairs[ctrain,0]]+pt[pairs[ctrain,1]])/2
    compte=(pt[pairs[ctest,0]]+pt[pairs[ctest,1]])/2
    trainC=run_trials(cfg,W,np.zeros(ntrain,int),at,pt,seed+4500,custom_stimuli=comptr,ablate=ablate,coupling=coupling)
    testC=run_trials(cfg,W,np.zeros(ntest,int),av,pt,seed+4600,custom_stimuli=compte,ablate=ablate,coupling=coupling)
    k6_acc,_=ridge_accuracy(features(trainC,5),ctrain,features(testC,5),ctest,6)
    k6=chance_corrected_accuracy(k6_acc,1/6)
                                                                              
    conf,cy,ca=dataset(cfg,W,pt,seed+5500,ntrain,ablate=ablate,coupling=coupling)
    report=Ridge(alpha=.01).fit(features(train,5),np.eye(4)[yt])
    err_conf=(report.predict(features(conf,5)).argmax(axis=1)==cy).astype(int)
    err_test=(report.predict(features(test,5)).argmax(axis=1)==yv).astype(int)
    if len(np.unique(err_conf))<2 or len(np.unique(err_test))<2:
        k7=0.
    else:
        cls=LogisticRegression(max_iter=500).fit(features(conf,3),err_conf)
        auc=roc_auc_score(err_test,cls.predict_proba(features(test,3))[:,1])
        k7=float(np.clip(2*auc-1,0,1))
    indicators=np.array([k1,k2,k3,k4,k5,k6,k7])
    L=0
    for i,v in enumerate(indicators,1):
        if v<tau:break
        L=i
    return {**{f'k{i+1}':float(v) for i,v in enumerate(indicators)},
            'k_mean':float(indicators.mean()),'k_mean_without_3_7':float(indicators[[0,1,3,4,5]].mean()),
            'L':L,'tau':tau}
