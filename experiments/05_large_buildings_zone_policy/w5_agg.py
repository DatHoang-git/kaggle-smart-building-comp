import json, glob, os, numpy as np
O='./w5_out'
S=['fairbanks_1','fairbanks_8','fairbanks_2','denver_6','atlanta_1','phoenix_5']
V=['v0','zs','kw350','zs350']
R={(s,v):json.load(open(f'{O}/{s}_{v}.json')) for s in S for v in V}
L=[]
L.append('W5 hold-out validation (1 seed/cell, deterministic sim; params fixed: zs_mass=10, zs_max=6, water_target=350). V0=v6, VA=zs, VB=kw350, VC=zs350')
L.append('\nABSOLUTE (loss | comfort | energy | carbon | in-band occupied zone-steps); mean|reward| = loss')
for s in S:
    for v in V:
        r=R[(s,v)]
        L.append(f"{s:12s} {v:6s} n={r['steps']} loss={r['loss']:.5f} comf={r['comfort']:.5f} en={r['energy']:.5f} carb={r['carbon']:.5f} inband={r['inband_occ']:.4f}")
def pc(s,v,k):
    return 100*(R[(s,v)][k]-R[(s,'v0')][k])/R[(s,'v0')][k]
L.append('\nPAIRED % CHANGE vs V0 (negative = better for loss/comfort-loss/energy/carbon); inband in pp')
for v in V[1:]:
    L.append(f'--- {v}')
    for s in S:
        L.append(f"{s:12s} loss {pc(s,v,'loss'):+6.2f}%  comf {pc(s,v,'comfort'):+7.1f}%  en {pc(s,v,'energy'):+6.2f}%  carb {pc(s,v,'carbon'):+6.2f}%  inband {100*(R[(s,v)]['inband_occ']-R[(s,'v0')]['inband_occ']):+5.2f}pp")
    fb=np.mean([pc(s,v,'loss') for s in S[:3]]); rg=np.mean([pc(s,v,'loss') for s in S[3:]])
    L.append(f'mean fairbanks loss {fb:+.2f}%   mean regression loss {rg:+.2f}%   (abs-loss mean-of-ratios)')
    nb=sum(pc(s,v,'loss')<0 for s in S[:3]); mx=max(pc(s,v,'loss') for s in S); mxf=max(pc(s,v,'loss') for s in S[:3])
    acc = nb>=3 and -fb>=1 and mx<=1
    rej = mxf>1.5 or -fb<0.5
    L.append(f'improved fairbanks {nb}/3; worst scenario {mx:+.2f}%; worst fairbanks {mxf:+.2f}% => '+('ACCEPT' if acc else 'REJECT' if rej else 'INCONCLUSIVE'))
open(f'{O}/summary.txt','w').write('\n'.join(L)+'\n'); print('\n'.join(L))
