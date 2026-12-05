import numpy as np, time, sys
from y1_filt import *
from sklearn.metrics import roc_auc_score
nm=sys.argv[1]; D=load(nm); n,nz=D['n'],D['nz']; occ=D['occ']; wk=D['dow']<5; h=D['hour']
inc=np.diff(occ,axis=0,prepend=0)
for d in [float(x) for x in sys.argv[2:]]:
    t0=time.time(); p,PI,evl,S=run(D,d=d); 
    for ph,sgn,(h0,h1) in (('arr',1,(6,13)),('dep',-1,(13,19))):
        ev=np.where((((inc*sgn)>0).any(1))&wk&(h>=h0)&(h<h1))[0]; ev=ev[ev+6<n]
        t1=t3=tk=tkn=0
        for i in ev:
            T=(inc[i]*sgn)>0; o=np.argsort(-PI[i]); k=T.sum(); t1+=T[o[0]]; t3+=T[o[:3]].any(); tk+=T[o[:k]].sum(); tkn+=k
        print('d=%.2f %s ev %d filter top1 %.3f top3 %.3f topk %.3f'%(d,ph,len(ev),t1/len(ev),t3/len(ev),tk/tkn))
    P=at_decision(D,p); pe=P[:,:,0]
    m=wk&(h>=8)&(h<18); y=(occ[m]==0); pm=pe[m]
    print('  AUC(empty)=%.3f ; p>0.9: classified %.3f of empty ; FDR(occupied among classified-empty) %.4f ; classified share of all %.3f  (%.0fs)'%(roc_auc_score(y.ravel(),pm.ravel()),((pm>.9)&y).sum()/y.sum(),(((pm>.9)&~y).sum()/max((pm>.9).sum(),1)),(pm>.9).mean(),time.time()-t0))
