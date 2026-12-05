import numpy as np, sys
from y1_filt2 import *
from sklearn.metrics import roc_auc_score
def days_ok(D):
    # occupied days; burn-in = first occupied day
    day=D['ts'].normalize().values; ud=pd.unique(day)
    occd=[dd for dd in ud if D['tot'][day==dd].max()>0]
    return day,occd
def summ(D,pe,burn=True):
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; day,occd=days_ok(D)
    keep=np.isin(day,occd[1:] if burn else occd)
    res=[]
    for lab,(a,b) in (('8-18',(8,18)),('8-13',(8,13)),('13-18',(13,18))):
        m=wk&keep&(h>=a)&(h<b); y=(occ[m]==0); pm=pe[m]; cl=pm>.9
        res.append('%s: AUC %.3f catch %.3f FDR %.4f'%(lab,roc_auc_score(y.ravel(),pm.ravel()),(cl&y).sum()/y.sum(),((cl&~y).sum()/max(cl.sum(),1))))
    return ' | '.join(res)
def loc(D,PI,burn=True):
    occ=D['occ'];wk=D['dow']<5;h=D['hour'];n=D['n']; day,occd=days_ok(D); keep=np.isin(day,occd[1:] if burn else occd)
    inc=np.diff(occ,axis=0,prepend=0); out=[]
    for ph,sgn,(h0,h1) in (('arr',1,(6,13)),('dep',-1,(13,19))):
        ev=np.where((((inc*sgn)>0).any(1))&wk&keep&(h>=h0)&(h<h1))[0]; ev=ev[ev+6<n]
        t1=t3=tk=tkn=0
        for i in ev:
            T=(inc[i]*sgn)>0; o=np.argsort(-PI[i]); k=T.sum(); t1+=T[o[0]]; t3+=T[o[:3]].any(); tk+=T[o[:k]].sum(); tkn+=k
        out.append('%s n=%d top1 %.3f top3 %.3f topk %.3f'%(ph,len(ev),t1/len(ev),t3/len(ev),tk/tkn))
    return ' | '.join(out)
if __name__=='__main__':
    for nm in SCEN:
        D=load(nm); print('==',nm)
        for cfg in (dict(em=False),dict(em=True,zeff=False),dict(em=True,zeff=True)):
            p,PI,S,sig=run2(D,**cfg); P=at_decision(D,p)
            print(' ',cfg,'\n    ',loc(D,PI),'\n    ',summ(D,P[:,:,0]))
