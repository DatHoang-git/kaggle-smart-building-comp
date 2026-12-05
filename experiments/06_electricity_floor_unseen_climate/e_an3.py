"""Empty-zone share of the delivered zone cooling (bound on occupancy-aware setback).  usage: e_an3.py tag"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd, e_an
RC = e_an.RC
tag = sys.argv[1]
d = e_an.load(tag); tr = d['tr']; za = np.asarray(d['za'])
occ = np.load(f'./e_out/occ_{tag}.npz')['occ'][:len(tr)]
n, nz = occ.shape
ts = pd.DatetimeIndex([pd.Timestamp(s['ts']) for s in tr]); wk = ts.dayofweek >= 5; hr = ts.hour
D = np.zeros((n, nz)); run = np.zeros((n, nz), bool)
for i, s in enumerate(tr):
    tz = 0.5 * (s['tpre'] + s['tpost'])
    for k, p in enumerate(s['per']):
        ids = np.where(za == k)[0]
        if p['run'] and p['flow'] > .05:
            D[i, ids] = s['vflow'][ids] * RC * (tz[ids] - p['sa_phys']) - s['vreh'][ids]; run[i, ids] = True
emp = occ <= 1e-9
nxt = np.full((n + 1, nz), 10 ** 6, float)
for i in range(n - 1, -1, -1): nxt[i] = np.where(~emp[i], 0., nxt[i + 1] + 1)
win = (~wk) & (hr >= 6) & (hr < 19)
Dp = np.maximum(D, 0)
def share(mask_t, mz, nm):
    m = mask_t[:, None] & mz
    print(f'{nm:52s} zone-steps {m.sum():6d} ({100*m.sum()/(mask_t.sum()*nz):5.1f}% of zone-steps)  share of delivered cooling D: {100*Dp[m].sum()/max(Dp[mask_t].sum(),1):5.1f}%')
print(f'=== {tag}: zones {nz}, mean occupants/zone (weekday 6-19) {occ[win].mean():.2f}, frac zone-steps occupied {np.mean(~emp[win]):.2f}')
share(win, emp, 'weekday 6-19 empty zone-steps')
for H in (6, 12, 24):
    share(win, emp & (nxt[:n] > H), f'weekday 6-19 empty & next arrival > {H*5} min')
share(~win, np.ones_like(emp), 'outside weekday 6-19 (night / weekend) all zones')
print(f'delivered cooling D (kWh_th/day-equivalent over window): weekday 6-19 {Dp[win].sum()*300/3.6e6:.0f} kWh_th ; outside {Dp[~win].sum()*300/3.6e6:.0f} kWh_th ; total {Dp.sum()*300/3.6e6:.0f}')
e = np.array([sum(p['fan'] + abs(p['ac']) for p in s['per']) for s in tr]) * 300 / 3.6e6
print(f'electricity kWh: weekday6-19 {e[win].sum():.0f} ; outside {e[~win].sum():.0f} ; total {e.sum():.0f}')
by_h = [(h, e[(hr == h)].sum()) for h in range(24)]
print('elec kWh by hour: ' + ' '.join(f'{h}:{v:.0f}' for h, v in by_h))
