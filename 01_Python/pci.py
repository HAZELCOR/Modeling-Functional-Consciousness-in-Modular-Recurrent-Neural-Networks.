                                                                                                                                                                                                                                                                                     
import numpy as np
from cmodel import run_trials


def lz76_count(bits) -> int:
                                                                        
    s=''.join('1' if bit else '0' for bit in bits)
    if not s:return 0
    n=len(s);i=0;count=0
    while i<n:
        j=i+1
        while j<=n and s[i:j] in s[:max(0,j-1)]:
            j+=1
        count+=1;i=j
    return count


def perturbational_complexity(cfg,W,patterns,seed=0,repeats=40,threshold_z=2.0,*,coupling=1.0,ablate=None):
                                                                                                                                                                                                                                                  
    if repeats < 2:
        raise ValueError("repeats must be >= 2 for sample standard deviation")
    if not np.isfinite(threshold_z) or threshold_z < 0:
        raise ValueError("threshold_z must be finite and nonnegative")
    labels=np.zeros(repeats,dtype=int)
    zeros=np.zeros(repeats,dtype=float)
    control=run_trials(cfg,W,labels,zeros,patterns,seed,coupling=coupling,ablate=ablate)
    evoked=run_trials(cfg,W,labels,np.ones(repeats),patterns,seed,coupling=coupling,ablate=ablate)
    base=np.mean(control,axis=0)
    sigma=np.std(control,axis=0,ddof=1)
    response=np.abs(np.mean(evoked,axis=0)-base)
    z=(response>threshold_z*np.maximum(sigma,1e-8)).astype('uint8').ravel()
    p=float(z.mean())
    if p<=0 or p>=1:return 0.
    H=-(p*np.log2(p)+(1-p)*np.log2(1-p))
    score=lz76_count(z)*np.log2(len(z))/(len(z)*H)
    return float(score)
