import numpy as np
from y1_lr import *
from y1_filt import at_decision
from y1_ev import cm
from y1_t4 import loc
Ds={nm:load(nm) for nm in SCEN}; cache={}
for nm,D in Ds.items():
    tr=training_data(nm,Ds,cache); f=make_lrfun(tr)
    print('==',nm,'LR at x=0,2,4,6,10:',np.round(f(np.array([0,2,4,6,10.]),1),2),' dep:',np.round(f(np.array([0,2,4,6,10.]),-1),2))
    p,PI,S,sig=run2(D,em=False,lrfun=f); P=at_decision(D,p)[:,:,0]
    print('  ',loc(D,PI)); print('  ',cm(D,P,(.9,.95,.98,.99)))
