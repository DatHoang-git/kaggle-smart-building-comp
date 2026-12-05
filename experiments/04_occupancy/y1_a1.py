import numpy as np
from y1_lib import *
def cm(e): 
    return e-np.nanmedian(e,axis=1,keepdims=True)
for nm in SCEN:
    D=load(nm); occ=D['occ']; n,nz=D['n'],D['nz']; h=D['hour']; wk=D['dow']<5
    inc=np.diff(occ,axis=0,prepend=0)
    E=np.nan_to_num(cm(D['e']))
    print('==',nm)
    for ph,sgn,(h0,h1) in (('arr',1,(6,13)),('dep',-1,(13,19))):
        ev=np.where((((inc*sgn)>0).any(1))&wk&(h>=h0)&(h<h1))[0]
        ev=ev[ev+6<n]
        # mean profile at true zone
        prof=[]
        for L in range(0,8):
            vals=[E[i+L,z]*sgn for i in ev for z in np.where(inc[i]*sgn>0)[0]]
            allv=[E[i+L,z]*sgn for i in ev for z in range(nz) if inc[i,z]==0]
            prof.append((np.mean(vals),np.mean(allv)))
        print(ph,'events',len(ev),'zone-events',int(((inc[ev]*sgn)>0).sum()),' mean (sign-adj) e_cm at true zones / other zones by lag:',' '.join('%d:%.4f/%.4f'%(L,a,b) for L,(a,b) in enumerate(prof)))
        for L in (2,3,4):
            t1=t3=0; chance=0; tk=0;tkn=0
            for i in ev:
                s=sgn*E[i+L]; T=(inc[i]*sgn)>0
                o=np.argsort(-s); t1+=T[o[0]]; t3+=T[o[:3]].any(); chance+=T.mean(); k=T.sum(); tk+=T[o[:k]].sum(); tkn+=k
            print('   lag %d: top1 %.3f top3 %.3f top-k precision %.3f (chance top1 %.3f)'%(L,t1/len(ev),t3/len(ev),tk/tkn,chance/len(ev)))
