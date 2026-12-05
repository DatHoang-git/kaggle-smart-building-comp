import sys; sys.path.insert(0,'.')
import numpy as np, tou_eval as te
s='building_train_1/phoenix_5'
r0,a0,clk,ts=te.run(s,300,tou=False)
bad=sum(1 for i,(h,we) in enumerate(clk) if i>0 and (h!=ts[i-1].hour or we!=(ts[i-1].dayofweek>=5)))
print('clock mismatch with ts shifted by one step (ts=step start of previous reward):',bad,'of',len(clk)-1)
for g in (1.,10.,40.):
    r,a,_,_=te.run(s,300,tou=True,tou_gain=g)
    print('gain',g,'steps differing',int((np.abs(a-a0).max(axis=1)>0).sum()),'loss',r['loss'],'vs',r0['loss'])
