import numpy as np
from y1_lib import *
for nm in SCEN:
    D=load(nm); occ=D['occ']; n,nz=D['n'],D['nz']; h=D['hour']; wk=D['dow']<5
    inc=np.diff(occ,axis=0,prepend=0)
    pos=(inc>0).sum(1); neg=(inc<0).sum(1)
    print(nm,'n',n,'nz',nz,'max occ/zone',occ.max(),'weekday-days',len(set(D['ts'][wk].normalize())))
    print('  arrival steps hour range',h[(inc>0).any(1)].min(),h[(inc>0).any(1)].max(),' departure range',h[(inc<0).any(1)].min(),h[(inc<0).any(1)].max())
    print('  steps with both + and -:',((inc>0).any(1)&(inc<0).any(1)).sum())
    arrs=inc[inc>0]; print('  arrival person-events',arrs.sum(),'zone-events',(inc>0).sum(),'dN dist among arrival steps:',np.bincount((inc.clip(0).sum(1)).astype(int))[1:])
    print('  departure dN dist:',np.bincount((-inc.clip(max=0).sum(1)).astype(int))[1:])
    print('  zone cap seen: frac zones with max 2:',(occ.max(0)==2).mean())
    # timing check: dN from nocc
    no=D['nocc']; dN_obs=np.diff(no,prepend=0)  # dN_obs[j]=tot[j-2]-tot[j-3]
    dN_true=np.diff(D['tot'],prepend=0)
    print('  dN_obs[j]==dN_true[j-2]:',np.array_equal(dN_obs[3:],dN_true[1:-2]))
    print('  std e %.4f; med zone-std in window %.4f'%(np.nanstd(D['e']),np.nanmedian(np.nanstd(D['e'][wk&(h>=6)&(h<19)],axis=0))))
