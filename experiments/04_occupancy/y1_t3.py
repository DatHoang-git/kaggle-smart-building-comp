import numpy as np
from y1_filt import *
for nm in SCEN:
    D=load(nm); n,nz=D['n'],D['nz']; occ=D['occ']; wk=D['dow']<5; h=D['hour']
    p,PI,evl,S=run(D,d=1.0)
    inc=np.diff(occ,axis=0,prepend=0)
    ev_a=np.where(((inc>0).any(1))&wk)[0]; ev_a=ev_a[ev_a+6<n]
    ev_d=np.where(((inc<0).any(1))&wk)[0]; ev_d=ev_d[ev_d+6<n]
    # per-zone effect in z units at true events (sign adj)
    za=[[S[i,z] for i in ev_a if inc[i,z]>0] for z in range(nz)]
    zd=[[-S[i,z] for i in ev_d if inc[i,z]<0] for z in range(nz)]
    ma=np.array([np.mean(x) if len(x)>3 else np.nan for x in za]); md=np.array([np.mean(x) if len(x)>3 else np.nan for x in zd])
    allv=np.array([v for x in za for v in x]); alld=np.array([v for x in zd for v in x])
    # noise in the z units: std of S at non-event steps within window
    non=[S[i,z] for i in range(n) if wk[i] and 6<=h[i]<19 and not (inc[max(i-2,0):i+3,z]!=0).any() for z in [z]] if False else None
    print(nm,'z-effect arrival mean %.2f (zone range %.2f..%.2f, sd across zones %.2f)  departure mean %.2f (range %.2f..%.2f)'%(allv.mean(),np.nanmin(ma),np.nanmax(ma),np.nanstd(ma),alld.mean(),np.nanmin(md),np.nanmax(md)))
    # noise std of z-score at non-event
    mask=np.ones((n,nz),bool)
    for s in (-3,-2,-1,0,1,2,3):
        mask&=~(np.roll(inc,s,axis=0)!=0)
    mm=mask&wk[:,None]&(h>=6)[:,None]&(h<19)[:,None]
    print('    noise z std at non-event steps: %.2f ; kurtosis-ish frac |z|>3: %.4f'%(S[mm].std(),(np.abs(S[mm])>3).mean()))
