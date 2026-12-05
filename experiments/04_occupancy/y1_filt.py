"""Count-constrained occupancy filter (y1).  Causal: at decision step j uses nocc_obs[<=j] (=tot[<=j-2]) and e[<=j]."""
import numpy as np, pandas as pd, warnings
from y1_lib import *
warnings.filterwarnings('ignore')
CAPH=lambda dirn: (np.array([2.,1.,0.]) if dirn>0 else np.array([0.,1.,2.]))   # hazard by current count c=0,1,2

def esp_incl(w,k):
    """inclusion probabilities for choosing k distinct items with product weights w (conditional Bernoulli)."""
    nz=len(w); k=int(min(k,(w>0).sum()))
    if k<=0: return np.zeros(nz)
    w=w/np.mean(w[w>0]); 
    E=np.zeros(k+1); E[0]=1.
    for x in w:
        E[1:]=E[1:]+x*E[:-1]
    # leave-one-out polynomial: Em^{-z}=Em - x*Em-1^{-z}
    pi=np.zeros(nz)
    for z in range(nz):
        x=w[z]; Ez=np.zeros(k+1); Ez[0]=1.
        for m in range(1,k+1): Ez[m]=E[m]-x*Ez[m-1]
        pi[z]=x*Ez[k-1]/E[k] if E[k]>0 else 0.
    return np.clip(pi,0,1)

def tilt(p,N):
    c=np.arange(3.)
    if N<=0: q=np.zeros_like(p); q[:,0]=1; return q
    if N>=2*p.shape[0]-1e-9: q=np.zeros_like(p); q[:,2]=1; return q
    def Ec(th):
        q=p*np.exp(th*c); q=q/q.sum(1,keepdims=True); return (q*c).sum(1).sum(),q
    lo,hi=-12.,12.
    for _ in range(40):
        mid=(lo+hi)/2; v,_q=Ec(mid)
        if v<N: lo=mid
        else: hi=mid
    return Ec((lo+hi)/2)[1]

def update(p,dN,S,d,nu,use_lr=True):
    """one event update; dN signed count; S score vector (higher = more evidence of arrival, for dN>0), returns new p, inclusion pi"""
    dirn=1 if dN>0 else -1; k=abs(int(dN)); h=CAPH(dirn)
    W=(p*h).sum(1)                       # prior weight of "receives a change"
    if use_lr:
        x=np.clip(S*dirn,-nu,nu)         # sign-adjusted evidence, clipped at +-nu (nu reused as clip)
        lr=np.exp(d*x-d*d/2)
    else: lr=np.ones_like(W)
    w=W*lr
    pi=esp_incl(w,k)
    q=np.zeros_like(p)
    if dirn>0:
        q[:,1]=p[:,0]*h[0]; q[:,2]=p[:,1]*h[1]
    else:
        q[:,0]=p[:,1]*h[1]; q[:,1]=p[:,2]*h[2]
    qs=q.sum(1,keepdims=True); qn=np.where(qs>0,q/np.where(qs>0,qs,1),p)
    pn=(1-pi)[:,None]*p+pi[:,None]*qn
    return pn,pi

def adv_unknown(p,dirn,rate):
    """expected single unknown-count step: each person changes w.p. rate (hazard-only)."""
    h=CAPH(dirn); a=p*h*rate
    pn=p-a
    if dirn>0: pn[:,1]+=a[:,0]; pn[:,2]+=a[:,1]
    else: pn[:,0]+=a[:,1]; pn[:,1]+=a[:,2]
    return pn

def run(D,d=0.7,nu=5.,use_lr=True,zmode='z',lagw=(1.,),rate=1/36.):
    n,nz=D['n'],D['nz']; e=D['e']
    E=e-np.nanmedian(e,axis=1,keepdims=True); E=np.nan_to_num(E)
    if zmode=='z':
        s=pd.DataFrame(E).expanding(min_periods=288).std().shift(1).values
        s0=np.nanmedian(s[300:600] if n>600 else s[-1]) if False else None
        sc=np.where(np.isnan(s),np.nanmedian(np.where(np.isnan(s),np.nan,s)) if (~np.isnan(s)).any() else 0.04,s)
        X=E/np.maximum(sc,1e-3)
    else: X=E
    nocc=D['nocc']; h=D['hour']
    # S[i] = evidence for event at index i, available at step i+3
    S=np.zeros((n,nz)); 
    for k,wk in enumerate(lagw):
        S[:n-3-k]+=wk*X[3+k:n]
    p=np.zeros((n,nz,3)); pcur=np.zeros((nz,3)); pcur[:,0]=1
    PI=np.zeros((n,nz)); evl=np.zeros(n,int)
    for i in range(n-3):
        N=nocc[i+2]; Nprev=nocc[i+1] if i>=0 else 0
        if N==0: pcur=np.zeros((nz,3)); pcur[:,0]=1
        else:
            dN=N-Nprev
            if dN!=0:
                pcur,pi=update(pcur,dN,S[i],d,nu,use_lr); PI[i]=pi; evl[i]=dN
            pcur=tilt(pcur,N)
        p[i]=pcur
    return p,PI,evl,S
def at_decision(D,p,rate=1/36.):
    """P(state) at decision step j: filtered state of index j-3, + known-count step j-2 (LR=1), + 2 unknown steps"""
    n,nz=D['n'],D['nz']; nocc=D['nocc']; h=D['hour']
    out=np.zeros((n,nz,3)); out[:,:,0]=1
    for j in range(3,n):
        q=p[j-3].copy()
        N=nocc[j]
        dirn=1 if h[j]<13 else -1
        dN=nocc[j]-nocc[j-1] if j>=1 else 0     # = tot[j-2]-tot[j-3]
        if N==0: out[j]=np.array([1.,0,0])[None,:].repeat(nz,0); continue
        if dN!=0: q,_=update(q,dN,np.zeros(nz),0,4.,use_lr=False)
        q=adv_unknown(q,dirn,rate); q=adv_unknown(q,dirn,rate)
        out[j]=q
    return out
