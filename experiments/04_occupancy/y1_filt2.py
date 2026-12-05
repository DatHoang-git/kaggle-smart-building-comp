"""y1 filter v2: robust causal per-zone noise scale, per-zone effect size learned online by posterior-weighted EM (no labels)."""
import numpy as np, pandas as pd, warnings
from y1_lib import *
from y1_filt import esp_incl, tilt, adv_unknown, CAPH, at_decision
warnings.filterwarnings('ignore')

def robust_scale(E,nocc,hour,dow,ts):
    """sigma_z[j] constant within a calendar day: robust std of E_cm over all earlier weekday-daytime steps with building occupied.
       before any such step exists: 3x std over all earlier steps (burn-in day, excluded from evaluation)."""
    n,nz=E.shape; day=ts.normalize().values
    udays=pd.unique(day); sig=np.zeros((n,nz))
    mask=(dow<5)&(hour>=6)&(hour<19)&(np.r_[0,0,nocc[2:]]>0)   # nocc lags: info known at j
    for di,dd in enumerate(udays):
        idx=np.where(day==dd)[0]; prev=np.where((day<dd)&mask)[0]
        if len(prev)>=100:
            med=np.median(E[prev],axis=0); mad=np.median(np.abs(E[prev]-med),axis=0)*1.4826
            pooled=np.median(mad); s=np.maximum(mad,0.5*pooled)
        else:
            pr=np.where(day<dd)[0]
            s=3*np.std(E[pr],axis=0) if len(pr)>50 else np.full(nz,np.nanmedian(np.std(E,axis=0)))
            s=np.maximum(s,1e-3)
        sig[idx]=s
    return sig

def run2(D,d0=1.2,B0=6.,cap=5.,em=True,zeff=True,lagw=(1.,),sig_mode='robust',use_lr=True,lrfun=None):
    n,nz=D['n'],D['nz']; e=D['e']
    E=np.nan_to_num(e-np.nanmedian(e,axis=1,keepdims=True))
    nocc=D['nocc']; h=D['hour']
    if sig_mode=='robust': sig=robust_scale(E,nocc,h,D['dow'],D['ts'])
    else: sig=np.tile(E.std(0),(n,1))
    X=E/np.maximum(sig,1e-4)
    S=np.zeros((n,nz))
    for k,wk in enumerate(lagw): S[:n-3-k]+=wk*X[3+k:n]
    p=np.zeros((n,nz,3)); pcur=np.zeros((nz,3)); pcur[:,0]=1
    PI=np.zeros((n,nz)); Pdir=np.zeros((n,nz))
    A=np.zeros(nz); Bw=np.zeros(nz); Ag=0.; Bg=0.
    for i in range(n-3):
        N=nocc[i+2]; Nprev=nocc[i+1]
        if N==0: pcur=np.zeros((nz,3)); pcur[:,0]=1
        else:
            dN=N-Nprev
            if dN!=0:
                dirn=1 if dN>0 else -1; k=abs(int(dN))
                dg=(Ag+B0*d0)/(Bg+B0) if em else d0
                dz=(A+B0*dg)/(Bw+B0) if (em and zeff) else np.full(nz,dg)
                dz=np.clip(dz,0.0,6.0)
                h_=CAPH(dirn); W=(pcur*h_).sum(1)
                x=np.clip(S[i]*dirn,-cap,cap)
                lr=(lrfun(S[i]*dirn,dirn) if lrfun is not None else np.exp(dz*x-dz*dz/2)) if use_lr else np.ones(nz)
                w=W*lr; pi=esp_incl(w,k)
                q=np.zeros_like(pcur)
                if dirn>0: q[:,1]=pcur[:,0]*h_[0]; q[:,2]=pcur[:,1]*h_[1]
                else: q[:,0]=pcur[:,1]*h_[1]; q[:,1]=pcur[:,2]*h_[2]
                qs=q.sum(1,keepdims=True); qn=np.where(qs>0,q/np.where(qs>0,qs,1),pcur)
                pcur=(1-pi)[:,None]*pcur+pi[:,None]*qn
                PI[i]=pi
                if em:
                    # EM accumulate using inclusion posterior; only zones with meaningful posterior
                    A+=pi*x; Bw+=pi; Ag+=(pi*x).sum(); Bg+=pi.sum()
            pcur=tilt(pcur,N)
        p[i]=pcur
    return p,PI,S,sig
