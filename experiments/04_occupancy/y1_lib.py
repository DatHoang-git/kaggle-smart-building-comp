import numpy as np, pandas as pd
B='./'
SCEN={'fairbanks_1(30d)':'o_out/fb_pass1.npz','atlanta_1(30d)':'o_out/at_pass1.npz','atlanta_5(7d)':'e_out/occ_atlanta_5.npz',
      'phoenix_5(7d)':'e_out/occ_phoenix_5.npz','singapore_8(7d)':'e_out/occ_singapore_8.npz'}
def load(name):
    d=np.load(B+SCEN[name]); ts=pd.to_datetime(d['ts'])
    D=dict(occ=d['occ'],e=d['e'],dy=d['dy'],raw=d['raw'],bias=d['bias'],Tz=d['Tz'],nocc=d['nocc_obs'],tot=d['totocc'],
           hour=(ts.hour+ts.minute/60).values,dow=ts.dayofweek.values,ts=ts,QG=d['QG'])
    D['n'],D['nz']=D['occ'].shape
    return D
