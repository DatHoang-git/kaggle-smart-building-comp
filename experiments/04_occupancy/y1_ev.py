import numpy as np, pandas as pd
def days_ok(D):
    day=D['ts'].normalize().values; ud=pd.unique(day)
    occd=[dd for dd in ud if D['tot'][day==dd].max()>0]
    return day,occd
def cm(D,pe,ths=(.9,.95,.98,.99)):
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; day,occd=days_ok(D); keep=np.isin(day,occd[1:])
    m=wk&keep&(h>=8)&(h<18); y=(occ[m]==0); pm=pe[m]; o=[]
    for t in ths:
        cl=pm>t; o.append('p>%.2f catch %.3f FDR %.3f'%(t,(cl&y).sum()/y.sum(),(cl&~y).sum()/max(cl.sum(),1)))
    return ' ; '.join(o)
