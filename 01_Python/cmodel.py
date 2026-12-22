                                                                                                                                                                                                                                                                                                                                                                                                                         
from __future__ import annotations
from dataclasses import dataclass, replace
from itertools import combinations
import math
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge

MODULES = ('perception', 'memory', 'global_workspace', 'self_model', 'evaluation', 'action')

@dataclass(frozen=True)
class ModelConfig:
    d: int = 8
    alpha: float = 0.3
    theta: float = 0.5
    beta: float = 14.0
    kappa_b: float = 3.0
    h: float = 1.5
    noise_sd: float = 0.02
    g_e: float = 1.0
    g_i: float = 1.0
    dopamine: float = 0.0
    dop_kappa: float = 1.0                                                               
    phi_0: float = 0.35
    cov_eps: float = 1e-3
    feedback_scale: float = 0.6
    intermodule_sigma: float = 0.5                                                         
    n_steps: int = 70
    stimulus_start: int = 10
    stimulus_end: int = 15

    def __post_init__(self):
        if self.d < 1 or self.n_steps < 2 or self.stimulus_end > self.n_steps:
            raise ValueError('Invalid dimensions or temporal parameters')
        if not 0 < self.alpha <= 1 or self.phi_0 <= 0 or self.cov_eps <= 0:
            raise ValueError('Invalid model parameters')


def connectivity_mask(d: int) -> np.ndarray:
                                                                                                                                                                                                                            
    edges = {(i, i) for i in range(6)}
    edges |= {(2, j) for j in range(6) if j != 2}                         
    edges |= {(i, 2) for i in range(6) if i != 2}                     
    edges |= {(3, j) for j in range(6) if j != 3}                        
    edges |= {(1, 0)}            
    if len(edges) != 21:
        raise AssertionError(f'Expected 21 blocks; got {len(edges)}')
    mask = np.zeros((6*d, 6*d), dtype=bool)
    for i, j in edges:
        mask[i*d:(i+1)*d, j*d:(j+1)*d] = True
    return mask


def initialize_weights(cfg: ModelConfig, seed: int) -> np.ndarray:
                                                                                                                                                                                                                                      
    rng = np.random.default_rng(seed)
    d = cfg.d
    mask = connectivity_mask(d)
    W = np.zeros((6*d, 6*d), dtype=float)
    for i in range(6):
        for j in range(6):
            sl_i, sl_j = slice(i*d, (i+1)*d), slice(j*d, (j+1)*d)
            if not mask[i*d, j*d]:
                continue
            block = rng.normal(0, cfg.intermodule_sigma / np.sqrt(d), size=(d, d))
            if i == j:
                block += np.eye(d) * (1.0 if i in (1, 2) else 0.5)
            elif (j, i) not in ((0, 1), (0, 2), (1, 2)):
                                                                                  
                block *= cfg.feedback_scale
            W[sl_i, sl_j] = block
    return W


def bistable(z: np.ndarray, cfg: ModelConfig) -> np.ndarray:
    return .5 * (np.tanh(cfg.kappa_b*z + cfg.h) + np.tanh(cfg.kappa_b*z - cfg.h))


def activation_fn(inp: np.ndarray, cfg: ModelConfig) -> np.ndarray:
    z = inp.reshape(inp.shape[0], 6, cfg.d)
    out = np.tanh(z)
    out[:, 1:3, :] = bistable(z[:, 1:3, :], cfg)
    return out.reshape(inp.shape[0], 6*cfg.d)


def gated_weighted_input(x: np.ndarray, W: np.ndarray, cfg: ModelConfig):
                                                                            
    B, D = x.shape
    d = cfg.d
    Wp = np.maximum(W, 0.) * cfg.g_e
    Wn = np.maximum(-W, 0.) * cfg.g_i
    exc = x @ Wp.T
    inh = x @ Wn.T
    I = exc - inh
                                                         
    act = np.linalg.norm(x.reshape(B,6,d),axis=-1) / np.sqrt(d)
    gamma = expit(cfg.beta * (act - (cfg.theta - cfg.dop_kappa * cfg.dopamine)))
    s = np.zeros((B,d))
    for j in range(6):
        sl_j = slice(j*d, (j+1)*d)
        sl_gw = slice(2*d, 3*d)
        s += gamma[:,j,None] * (x[:,sl_j] @ (Wp[sl_gw,sl_j]-Wn[sl_gw,sl_j]).T)
    I[:,2*d:3*d] = s
    return I, exc, inh


def run_trials(cfg:ModelConfig, W:np.ndarray, labels:np.ndarray, amplitudes:np.ndarray,
               patterns:np.ndarray, seed:int, *, ablate:int|None=None,
               coupling:float=1., mask_soa:int|None=None, second_labels:np.ndarray|None=None,
               custom_stimuli:np.ndarray|None=None) -> np.ndarray:
                                                                                                                                                                                                                              
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=int)
    amplitudes = np.asarray(amplitudes, dtype=float)
    B = len(labels)
    if len(amplitudes) != B or W.shape != (6*cfg.d,6*cfg.d):
        raise ValueError('Shape mismatch')
    Wc = W.copy()
    if coupling != 1.:
        m = np.ones_like(Wc)
        for i in range(6):
            for j in range(6):
                if i != j:
                    m[i*cfg.d:(i+1)*cfg.d,j*cfg.d:(j+1)*cfg.d] *= coupling
        Wc *= m
    if ablate is not None:
        Wc[ablate*cfg.d:(ablate+1)*cfg.d,:] = 0
        Wc[:,ablate*cfg.d:(ablate+1)*cfg.d] = 0
    states=np.zeros((B,cfg.n_steps,6*cfg.d),dtype=np.float32)
    x=np.zeros((B,6*cfg.d),dtype=np.float64)
    mask_patterns = rng.choice([-1.,1.],size=(B,cfg.d)) if mask_soa is not None else None
    if second_labels is not None and len(second_labels)!=B:raise ValueError('Second label count')
    if custom_stimuli is not None and np.asarray(custom_stimuli).shape!=(B,cfg.d):
        raise ValueError('custom_stimuli must be [B,d]')
    for t in range(cfg.n_steps):
        I,_,_=gated_weighted_input(x,Wc,cfg)
        if cfg.stimulus_start <= t < cfg.stimulus_end:
            stim=patterns[labels] if custom_stimuli is None else np.asarray(custom_stimuli)
            I[:,:cfg.d] += amplitudes[:,None]*stim + rng.normal(0, .05, (B,cfg.d))
        if mask_soa is not None and cfg.stimulus_end+mask_soa <= t < cfg.stimulus_end+mask_soa+5:
            I[:,:cfg.d] += mask_patterns
        if second_labels is not None and 30 <= t < 35:
            I[:,:cfg.d] += amplitudes[:,None]*patterns[second_labels] + rng.normal(0,.05,(B,cfg.d))
        x = (1-cfg.alpha)*x + cfg.alpha*activation_fn(I,cfg)
        x += rng.normal(0,cfg.noise_sd,size=x.shape)
        if ablate is not None:
            x[:,ablate*cfg.d:(ablate+1)*cfg.d] = 0.
        states[:,t,:] = x.astype(np.float32)
    return states.reshape(B,cfg.n_steps,6,cfg.d)


def effective_intermodule_weights(W: np.ndarray, d: int, coupling: float) -> np.ndarray:
    """Return a COPY with off-diagonal module blocks scaled exactly once.

    This mirrors the coupling operation in run_trials; it never mutates W.
    Pass the result to run_trials with coupling=1.0, not coupling again.
    """
    W = np.asarray(W, dtype=float)
    if W.shape != (6*d, 6*d):
        raise ValueError("Invalid connectivity shape")
    if not np.isfinite(coupling) or coupling < 0:
        raise ValueError("coupling must be finite and nonnegative")
    result = W.copy()
    for i in range(6):
        for j in range(6):
            if i != j:
                result[i*d:(i+1)*d, j*d:(j+1)*d] *= coupling
    return result


def make_patterns(d:int, seed:int, K:int=4) -> np.ndarray:
    return np.random.default_rng(seed).choice([-1.,1.], size=(K,d))


def split_test_samples(states:np.ndarray, seed:int=0):
                                                                            
    B=states.shape[0]
    indices=np.random.default_rng(seed).permutation(B)
    a=indices[:max(1,B//2)]; b=indices[max(1,B//2):]
    if not len(b): raise ValueError('At least two trials are required')
    return a,b


def logdet(S:np.ndarray, reg:float) -> float:
    val=np.linalg.slogdet(S+reg*np.eye(S.shape[0]))
    if val[0] <= 0: raise ValueError('Non-PD covariance')
    return float(val[1])


def bipartitions(n:int=6):
                                                        
    for k in range(1,n):
        for a in combinations(range(1,n),k-1):
            A=(0,)+a
            if len(A)==n:continue
            B=tuple(set(range(n))-set(A))
            yield A,B


def gaussian_integration(states:np.ndarray, cfg:ModelConfig):
                                                                     
    v=states.reshape(-1,6*cfg.d).astype(np.float64)
    S=np.cov(v,rowvar=False)
    logS=logdet(S,cfg.cov_eps)
    min_score=np.inf
    min_mi_raw=np.inf
    for A,B in bipartitions():
        ix=np.concatenate([np.arange(j*cfg.d,(j+1)*cfg.d) for j in A]);
        jx=np.concatenate([np.arange(j*cfg.d,(j+1)*cfg.d) for j in B]);
        mi=max(0., .5*(logdet(S[np.ix_(ix,ix)],cfg.cov_eps)
                          +logdet(S[np.ix_(jx,jx)],cfg.cov_eps)-logS))
        min_mi_raw=min(min_mi_raw, mi)
        min_score=min(min_score, mi/min(len(ix),len(jx)))
    c1=1-np.exp(-min_score/cfg.phi_0)
    atomic=.5*(sum(logdet(S[i*cfg.d:(i+1)*cfg.d,i*cfg.d:(i+1)*cfg.d],cfg.cov_eps)
                     for i in range(6))-logS)
    return {'phi':float(min_score),'c1':float(np.clip(c1,0,1)),
            'c1_ratio':float(np.clip(min_mi_raw/atomic,0,1)) if atomic>0 else 0.}


def index_components(states:np.ndarray, W:np.ndarray, cfg:ModelConfig,
                     *, seed:int=1000, include_integration:bool=True) -> dict:
                                                                               
    B,T,n,d=states.shape
    if n != 6 or d != cfg.d:raise ValueError('Invalid state shape')
    z=states.astype(float)
    a=np.linalg.norm(z,axis=3)/np.sqrt(d)
    g=expit(cfg.beta*(a[:,:,2]-cfg.theta)) * np.mean(
      expit(cfg.beta*(np.delete(a,2,axis=2)-cfg.theta)),axis=2)
    c2=float(np.mean(g))
    train,test=split_test_samples(z,seed=seed)
    y=a[:,:,:][:,:,:,None] if False else np.delete(a,3,axis=2)
    X=z[:,:,3,:]
    pred=Ridge(alpha=1.,fit_intercept=True)
    pred.fit(X[train].reshape(-1,d), y[train].reshape(-1,5))
    yp=pred.predict(X[test].reshape(-1,d)); yt=y[test].reshape(-1,5)
    sst=np.sum((yt-yt.mean(axis=0,keepdims=True))**2,axis=0)
    sse=np.sum((yt-yp)**2,axis=0)
    c3=float(np.clip(np.mean(np.where(sst>1.e-12,1-sse/np.maximum(sst,1e-12),0)),0,1))
    Wp=np.maximum(W,0)*cfg.g_e; Wn=np.maximum(-W,0)*cfg.g_i
    flat=z.reshape(-1,6*d)
    rhoE=float(np.mean(np.abs(flat @ Wp.T))); rhoI=float(np.mean(np.abs(flat @ Wn.T)))
    c4=4*rhoE*rhoI/(rhoE+rhoI)**2 if (rhoE+rhoI)>1e-12 else 0.
    gw=z[:,:,2,:]
    v1=gw[:,1:,:];v0=gw[:,:-1,:]
    denom=np.linalg.norm(v1,axis=2)*np.linalg.norm(v0,axis=2)
    cos=np.sum(v1*v0,axis=2)/np.maximum(denom,1e-12)
    c5=float(np.sum(a[:,1:,2]*np.maximum(0,cos))/max(np.sum(a[:,1:,2]),1e-12))
    integ=gaussian_integration(z,cfg) if include_integration else {'phi':np.nan,'c1':np.nan,'c1_ratio':np.nan}
    ck=np.array([integ['c1'],c2,c3,c4,c5])
    C=float(np.mean(ck))
    Cg=float(np.prod(ck)**.2)
    return {**integ, 'c2':c2, 'c3':c3, 'c4':float(c4), 'c5':c5,
            'C':C, 'Cg':Cg}


def prune_weights(W:np.ndarray, fraction:float)->np.ndarray:
    if not 0<=fraction<1:raise ValueError('fraction must be in [0,1)')
    out=W.copy(); nz=np.abs(out[out!=0]);
    if len(nz):
        threshold=np.quantile(nz,fraction)
        out[(out!=0)&(np.abs(out)<threshold)]=0
    return out


def quantize_weights(W:np.ndarray,bits:int)->np.ndarray:
    if bits<2:raise ValueError('bits >=2')
    max_abs=np.max(np.abs(W))
    if max_abs==0:return W.copy()
    step=max_abs/(2**(bits-1)-1)
    return step*np.rint(W/step)


def partition_weights(W:np.ndarray,d:int,partA:tuple[int,...])->np.ndarray:
    out=W.copy();A=set(partA)
    for i in range(6):
        for j in range(6):
            if (i in A)!=(j in A):out[i*d:(i+1)*d,j*d:(j+1)*d]=0.
    return out


def aggregate(ck:np.ndarray,method:str='arithmetic',weights:np.ndarray|None=None)->float:
    ck=np.clip(np.asarray(ck,dtype=float),0,1)
    w=np.ones(len(ck))/len(ck) if weights is None else np.asarray(weights,dtype=float)
    w=w/np.sum(w)
    if method=='arithmetic':return float(w@ck)
    if method=='geometric':return float(np.exp(np.sum(w*np.log(np.maximum(ck,1e-300))))) if np.all(ck[w>0]>0) else 0.
    if method=='quadratic':return float(np.sqrt(np.sum(w*ck**2)))
    if method=='harmonic':return 0. if np.any(ck[w>0]==0) else float(1/np.sum(w/ck))
    if method=='min':return float(np.min(ck))
    if method=='penalized':return float(max(0,np.mean(ck)-.5*np.std(ck)))
    if method=='hierarchical':return float(np.sqrt(np.sqrt(ck[0]*ck[1])*np.mean(ck[2:])))
    raise ValueError('Unknown aggregation')


def pca_score(components:np.ndarray)->np.ndarray:
    from sklearn.decomposition import PCA
    X=np.asarray(components,dtype=float)
    s=np.std(X,axis=0);X=(X-np.mean(X,axis=0))/np.where(s>0,s,1.)
    y=PCA(n_components=1).fit_transform(X).ravel()
    return (y-y.min())/max(y.max()-y.min(),1e-12)


def stochastic_interaction(states:np.ndarray,cfg:ModelConfig)->float:
                                                                                                                                                                                              
    B,T,_,d=states.shape
    prior=states[:,:-1].reshape(-1,6*d).astype(float)
    follow=states[:,1:].reshape(-1,6*d).astype(float)
    def res_cov(part):
        inds=np.concatenate([np.arange(j*d,(j+1)*d) for j in part]);
        X=prior[:,inds];Y=follow[:,inds]
        reg=Ridge(alpha=1e-4).fit(X,Y)
        return np.cov(Y-reg.predict(X),rowvar=False)
    full=logdet(res_cov(range(6)),cfg.cov_eps)
    phi=np.inf
    for A,B_ in bipartitions():
        v=.5*(logdet(res_cov(A),cfg.cov_eps)+logdet(res_cov(B_),cfg.cov_eps)-full)
        phi=min(phi,max(0,v)/min(len(A)*d,len(B_)*d))
    return float(phi)


def linear_phi_proxy(states:np.ndarray,cfg:ModelConfig)->float:
                                                                              
    B,T,n,d=states.shape
    arr=states.reshape(-1,n*d).astype(float)
    S=np.cov(arr,rowvar=False);full=logdet(S,cfg.cov_eps)
    spectral=np.zeros((n,n))
    for i in range(n):
        ix=np.arange(i*d,(i+1)*d)
        for j in range(i+1,n):
            jx=np.arange(j*d,(j+1)*d)
            zz=np.r_[ix,jx]
            mi=.5*(logdet(S[np.ix_(ix,ix)],cfg.cov_eps)
                    +logdet(S[np.ix_(jx,jx)],cfg.cov_eps)
                    -logdet(S[np.ix_(zz,zz)],cfg.cov_eps))
            spectral[i,j]=spectral[j,i]=max(0,mi)
    L=np.diag(spectral.sum(axis=1))-spectral
    _,eig=np.linalg.eigh(L)
    spectralA=tuple(np.where(eig[:,1]>=0)[0]) if n>2 else (0,)
    if not spectralA or len(spectralA)==n:spectralA=tuple(range(n//2))
    splits=[(i,) for i in range(n)]+[spectralA]
    phi=np.inf
    for A in splits:
        Bb=[i for i in range(n) if i not in A]
        ii=np.concatenate([np.arange(i*d,(i+1)*d) for i in A]);
        jj=np.concatenate([np.arange(i*d,(i+1)*d) for i in Bb]);
        mi=max(0,.5*(logdet(S[np.ix_(ii,ii)],cfg.cov_eps)+logdet(S[np.ix_(jj,jj)],cfg.cov_eps)-full))
        phi=min(phi,mi/min(len(ii),len(jj)))
    return float(phi)
