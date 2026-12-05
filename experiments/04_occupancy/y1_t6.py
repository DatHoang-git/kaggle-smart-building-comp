import numpy as np, sys, time
from y1_pf import *
from y1_filt import at_decision
from y1_ev import cm
Ds={nm:load(nm) for nm in SCEN}
for d0 in (1.5,2.0):
    print('--- PF d0',d0)
    for nm,D in Ds.items():
        t0=time.time(); marg=run_pf(D,d0=d0); P=at_decision(D,marg)
        print(' %-17s'%nm,cm(D,P[:,:,0]),'(%.0fs)'%(time.time()-t0))
