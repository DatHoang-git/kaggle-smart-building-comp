import numpy as np, sys
from y1_filt2 import *
from y1_t4 import days_ok
def cm(D,pe,ths=(.9,.95,.98,.99)):
    occ=D['occ'];wk=D['dow']<5;h=D['hour']; day,occd=days_ok(D); keep=np.isin(day,occd[1:])
    m=wk&keep&(h>=8)&(h<18); y=(occ[m]==0); pm=pe[m]; o=[]
    for t in ths:
        cl=pm>t; o.append('p>%.2f catch %.3f FDR %.3f'%(t,(cl&y).sum()/y.sum(),(cl&~y).sum()/max(cl.sum(),1)))
    return ' ; '.join(o)
if __name__=="__main__":
  pass
Ds=None
for d0 in (1.0,1.5,2.0,2.5):
    print('--- d0',d0)
    for nm,D in Ds.items():
        p,PI,S,sig=run2(D,d0=d0,em=False); P=at_decision(D,p)
        print(' %-17s'%nm,cm(D,P[:,:,0]))
