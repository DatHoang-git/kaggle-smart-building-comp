"""Fan detail: how much of the fan energy is at the pressure floor / min-damper clamp.  usage: e_an4.py tag..."""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd, e_an
RC = e_an.RC
for tag in sys.argv[1:]:
    d = e_an.load(tag); tr = d['tr']; za = np.asarray(d['za'])
    ts = pd.DatetimeIndex([pd.Timestamp(s['ts']) for s in tr]); wk = ts.dayofweek >= 5
    occ = (~wk) & (ts.hour >= 8) & (ts.hour < 18)
    fan_tot = 0.; fan_P200 = 0.; Fsum = 0.; Fext = 0.; fan_excessP = 0.; n = 0
    for i in np.where(occ)[0]:
        s = tr[i]; tz = 0.5 * (s['tpre'] + s['tpost'])
        for k, p in enumerate(s['per']):
            if not p['run'] or p['flow'] < .05: continue
            ids = np.where(za == k)[0]; F = s['vflow'][ids]; Tz = tz[ids]
            D = F * RC * (Tz - p['sa_phys']) - s['vreh'][ids]
            need = np.where(D > 0, D / (RC * np.maximum(Tz - p['sa_phys'], .25)), 0.)
            fmin = 0.1 * s['vmax'][ids] * np.sqrt(max(p['Pst'], 200.) / 2000.)
            ext = np.maximum(F - need, 0.)           # flow above what the load needs (min-damper clamp)
            fan_tot += p['fan']; Fsum += F.sum(); Fext += ext.sum()
            if p['Pst'] <= 210: fan_P200 += p['fan']
            else: fan_excessP += p['fan'] * (1 - 200. / p['Pst'])
            n += 1
    print(f'{tag:14s} wkday8-18 AHU-steps {n}: fan energy at P<=210Pa {100*fan_P200/fan_tot:5.1f}% ; part of fan energy due to P above 200 Pa {100*fan_excessP/fan_tot:5.2f}% ; flow above load-need (min-damper clamp) {100*Fext/Fsum:5.2f}% of flow')
