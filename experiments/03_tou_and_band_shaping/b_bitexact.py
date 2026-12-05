import sys; sys.path.insert(0,'.')
import numpy as np, b_eval, v19_eval
from sb_knobs import KnobPolicy
from b_policy import BandPolicy
spec='building_train_1/phoenix_5@2023-07-17'
r0,a0,_=v19_eval.run(spec,100,cls=KnobPolicy)
r1,a1,_=v19_eval.run(spec,100,cls=BandPolicy,mode='cool',pre_depth=0.)
r2,a2,_=v19_eval.run(spec,100,cls=BandPolicy,mode='heat',pre_depth=0.)
print('bitexact cool', np.array_equal(a0,a1), r0['loss']==r1['loss'], 'heat', np.array_equal(a0,a2), r0['loss']==r2['loss'], r0['loss'])
r3,a3,_=v19_eval.run(spec,100,cls=BandPolicy,mode='cool',pre_depth=1.0)
print('depth1 differs', not np.array_equal(a0,a3), r3['loss'], r0['loss'], r0)
