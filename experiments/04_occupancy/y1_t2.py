import numpy as np, time, sys
from y1_filt import *
from sklearn.metrics import roc_auc_score
def summ(D,pe):
    occ=D['occ'];wk=D['dow']<5;h=D['hour']
    out=[]
    for lab,(a,b) in (('8-18',(8,18)),('8-13',(8,13)),('13-18',(13,18))):
        m=wk&(h>=a)&(h<b); y=(occ[m]==0); pm=pe[m]
        cl=pm>.9
        out.append('%s: AUC %.3f catch %.3f FDR %.4f'%(lab,roc_auc_score(y.ravel(),pm.ravel()),(cl&y).sum()/y.sum(),((cl&~y).sum()/max(cl.sum(),1))))
    return ' | '.join(out)
for nm in SCEN:
    D=load(nm)
    print('==',nm)
    # perfect-localisation bound: build p from true occupancy at index j-3
    occ=D['occ']; n,nz=D['n'],D['nz']
    p=np.zeros((n,nz,3)); 
    for c in range(3): p[:,:,c]=(occ==c)
    Pp=at_decision(D,p); print(' perfect-loc @j-3 + hazards :',summ(D,Pp[:,:,0]))
    for d in (0.7,1.2,2.0):
        pp,PI,evl,S=run(D,d=d); P=at_decision(D,pp); print(' d=%.1f filter:'%d,summ(D,P[:,:,0]))
    pp,PI,evl,S=run(D,d=0,use_lr=False); P=at_decision(D,pp); print(' count-only (no temperature):',summ(D,P[:,:,0]))
