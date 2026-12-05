"""y1 particle filter with exact count conservation (joint over zone counts)."""
import numpy as np
from y1_filt2 import *
H_ARR=np.array([2.,1.,0.]); H_DEP=np.array([0.,1.,2.])
def sel(C,k,LR,dirn,rng):
    """for each particle choose k distinct zones sequentially ~ h(c)*LR ; return new C and log-weight increment (importance)"""
    Np,nz=C.shape; Hh=(H_ARR if dirn>0 else H_DEP)[C]          # (Np,nz) hazards
    logw=np.zeros(Np); C=C.copy()
    avail=Hh.copy(); wprop=Hh*LR[None,:]; rows=np.arange(Np)
    for _ in range(k):
        sh=wprop.sum(1); sp=avail.sum(1)
        ok=sh>0
        u=rng.random(Np)*np.where(ok,sh,1)
        cs=np.cumsum(wprop,1); z=(cs<u[:,None]).sum(1); z=np.minimum(z,nz-1)
        # importance factor: (sum_rem h*LR)/(sum_rem h)
        logw+=np.where(ok,np.log(np.where(ok,sh,1)/np.where(sp>0,sp,1)),-50.)
        C[rows,z]+=dirn
        avail[rows,z]=0; wprop[rows,z]=0
    return C,logw
def run_pf(D,d0=1.5,Np=2000,cap=5.,seed=0,use_lr=True,lagw=(1.,),lrfun=None):
    rng=np.random.default_rng(seed)
    n,nz=D['n'],D['nz']; e=D['e']
    E=np.nan_to_num(e-np.nanmedian(e,axis=1,keepdims=True)); nocc=D['nocc']; h=D['hour']
    sig=robust_scale(E,nocc,h,D['dow'],D['ts']); X=E/np.maximum(sig,1e-4)
    S=np.zeros((n,nz))
    for k,wk in enumerate(lagw): S[:n-3-k]+=wk*X[3+k:n]
    C=np.zeros((Np,nz),int); lw=np.zeros(Np)
    marg=np.zeros((n,nz,3)); marg[:,:,0]=1
    parts={}      # store particle sets at each step for decision-time propagation (only those needed): keep all (Np*nz int8)
    store=np.zeros((n,Np,nz),np.int8) if False else None
    PIs=np.zeros((n,nz))
    hist_C={}; hist_w={}
    for i in range(n-3):
        N=nocc[i+2]; Nprev=nocc[i+1]
        if N==0: C[:]=0; lw[:]=0
        else:
            dN=N-Nprev
            if dN!=0:
                dirn=1 if dN>0 else -1; k=abs(int(dN))
                x=np.clip(S[i]*dirn,-cap,cap); LR=(lrfun(S[i]*dirn,dirn) if lrfun is not None else np.exp(d0*x-d0*d0/2)) if use_lr else np.ones(nz)
                C,dl=sel(C,k,LR,dirn,rng); lw+=dl
                C=np.clip(C,0,2)
                w=np.exp(lw-lw.max()); w/=w.sum(); ess=1/(w**2).sum()
                # inclusion marginals (pre-resample)
                # approx: weighted fraction of particles whose count in zone changed -> need prior C; skip (computed via marg diff)
                if ess<Np/2:
                    u=(rng.random()+np.arange(Np))/Np; idx=np.searchsorted(np.cumsum(w),u); idx=np.minimum(idx,Np-1)
                    C=C[idx]; lw[:]=0
        w=np.exp(lw-lw.max()); w/=w.sum()
        for c in range(3): marg[i,:,c]=(w[:,None]*(C==c)).sum(0)
        hist_C[i]=None
    return marg
