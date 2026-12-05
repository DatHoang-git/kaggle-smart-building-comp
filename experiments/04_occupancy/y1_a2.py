import numpy as np, pandas as pd
from y1_lib import *
import warnings; warnings.filterwarnings('ignore')
def cm(e): return e-np.nanmedian(e,axis=1,keepdims=True)
def rollmad(E,w=288):
    df=pd.DataFrame(E)
    med=df.rolling(w,min_periods=48).median().shift(1)
    mad=(df-med).abs().rolling(w,min_periods=48).median().shift(1)*1.4826
    return mad.values
def rollstd(E,w=288): return pd.DataFrame(E).rolling(w,min_periods=48).std().shift(1).values
def evalscore(S,inc,ev,sgn,L):
    t1=t3=0;tk=0;tkn=0
    for i in ev:
        s=sgn*S[i+L]; T=(inc[i]*sgn)>0; o=np.argsort(-s); k=T.sum()
        t1+=T[o[0]]; t3+=T[o[:3]].any(); tk+=T[o[:k]].sum(); tkn+=k
    return t1/len(ev),t3/len(ev),tk/tkn
for nm in SCEN:
    D=load(nm); occ=D['occ']; n,nz=D['n'],D['nz']; h=D['hour']; wk=D['dow']<5
    inc=np.diff(occ,axis=0,prepend=0); E=cm(D['e'])
    E0=np.nan_to_num(E)
    Sstd=rollstd(E); Smad=rollmad(E)
    gz=np.nanstd(E[wk],axis=0)
    cands={'raw':E0,'z_glob':E0/gz,'z_rollstd':np.nan_to_num(E/np.where(Sstd>1e-4,Sstd,np.nan)),'z_rollmad':np.nan_to_num(E/np.where(Smad>1e-4,Smad,np.nan))}
    # lag combos
    print('==',nm)
    for ph,sgn,(h0,h1) in (('arr',1,(6,13)),('dep',-1,(13,19))):
        ev=np.where((((inc*sgn)>0).any(1))&wk&(h>=h0)&(h<h1))[0]; ev=ev[ev+6<n]
        for cn,S in cands.items():
            S34=np.zeros_like(S); S345=np.zeros_like(S)
            S34[:-1]=S[:-1]+0.6*np.vstack([S[1:]])[:] if False else 0
            r=evalscore(S,inc,ev,sgn,3)
            # combine lags 3,4: build shifted
            def comb(ws):
                C=np.zeros_like(S)
                for k,wv in enumerate(ws): 
                    C[:n-k]+=wv*S[k:]
                return C   # C[i] = sum_k w_k S[i+k]; evaluate with L=3 => lags 3..
            # emulate template over lags 3,4,5 by evaluating on C at base lag 3
            r2=evalscore(comb([1,.6]),inc,ev,sgn,3); r3=evalscore(comb([1,.6,.35]),inc,ev,sgn,3)
            print(' %s %-10s lag3 top1 %.3f top3 %.3f topk %.3f | +lag4 %.3f %.3f %.3f | +lag4,5 %.3f %.3f %.3f'%(ph,cn,*r,*r2,*r3))
