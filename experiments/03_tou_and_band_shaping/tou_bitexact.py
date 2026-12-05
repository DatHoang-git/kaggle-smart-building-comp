import sys; sys.path.insert(0,'.')
import numpy as np, tou_eval as te
from sb_knobs import KnobPolicy
s='building_train_1/phoenix_5'
_,a0,_,_=te.run(s,100,cls=KnobPolicy)
_,a1,_,_=te.run(s,100,tou=False)
_,a2,_,_=te.run(s,100,tou=True)
print('tou=False vs KnobPolicy bit-exact:', np.array_equal(a0,a1), ' max diff', np.abs(a0-a1).max())
print('tou=True differs from KnobPolicy: max diff', np.abs(a0-a2).max(), ' n differing steps', int((np.abs(a0-a2).max(axis=1)>0).sum()))
