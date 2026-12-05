import sys; sys.path.insert(0,'.')
import numpy as np, tou_eval as te
from sb_tou import TouPolicy
class Const(TouPolicy):
    def __init__(s,*a,c=1.,**k): super().__init__(*a,**k); s.c=c
    def get_action(s,obs):
        s._tou_saved=s.tou; r=super().get_action(obs); return r
    def _search(s,*a):
        s._w=s.c; return super()._search(*a)
sc='building_train_1/phoenix_5'
r0,a0,_,_=te.run(sc,600,tou=False)
print('base 600 steps',r0['loss'])
for c in (.5,.8,1.25,2.):
    r,a,_,_=te.run(sc,600,cls=Const,c=c,tou=False)
    print('const energy mult',c,'steps differing',int((np.abs(a-a0).max(axis=1)>0).sum()),'loss %.6f (%+.2f%%)'%(r['loss'],100*(r['loss']/r0['loss']-1)),'energy %.6f carbon %.6f comfort %.6f'%(r['energy'],r['carbon'],r['comfort']),'| base e %.6f c %.6f k %.6f'%(r0['energy'],r0['carbon'],r0['comfort']))
