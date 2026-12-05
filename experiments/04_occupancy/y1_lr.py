import numpy as np
from sklearn.isotonic import IsotonicRegression
from y1_filt2 import *
from y1_ev import days_ok
GROUP={'fairbanks_1(30d)':'fb','atlanta_1(30d)':'at1','atlanta_5(7d)':'at5','phoenix_5(7d)':'phx','singapore_8(7d)':'phx'}
def training_data(nm,Ds,cache):
    xs={1:[],-1:[]}; ys={1:[],-1:[]}
    for o,D in Ds.items():
        if GROUP[o]==GROUP[nm]: continue
        if o not in cache:
            p,PI,S,sig=run2(D,d0=1.5,em=False,use_lr=False); cache[o]=S
        S=cache[o]; occ=D['occ']; n=D['n']; wk=D['dow']<5; h=D['hour']
        day,occd=days_ok(D); keep=np.isin(day,occd[1:]); inc=np.diff(occ,axis=0,prepend=0)
        for sgn,(h0,h1) in ((1,(6,13)),(-1,(13,19))):
            m=wk&keep&(h>=h0)&(h<h1); m[n-6:]=False
            xs[sgn].append((sgn*S)[m].ravel()); ys[sgn].append(((inc*sgn)>0)[m].ravel())
    return {s:(np.concatenate(xs[s]),np.concatenate(ys[s])) for s in xs}
def make_lrfun(tr):
    iso={}; 
    for s,(x,y) in tr.items():
        x=np.clip(x,-15,40); ir=IsotonicRegression(increasing=True,y_min=1e-4,y_max=1-1e-4,out_of_bounds='clip').fit(x,y.astype(float))
        iso[s]=(ir,y.mean())
    def f(xs,dirn):
        ir,pr=iso[dirn]; p=ir.predict(np.clip(xs,-15,40)); lr=(p/(1-p))/(pr/(1-pr)); return np.clip(lr,0.02,200.)
    return f
