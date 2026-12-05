"""Task 4: v6's own search grid at sampled steps + regret in v6's model and in the true floor model.  usage: e_an2.py tag"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import e_an
AIR = 1207.2; WATER = 125.4; DISCH = 308.15; GW = .30


def v6_arrays(dg):
    t, d, l, h, g, f = dg['t'], dg['d'], dg['lo'], dg['hi'], dg['g'], dg['f']; oat = dg['oat']; tw = dg['tw']; tin = dg['tin']
    sat = np.arange(285., 305.01, .5); sat = np.r_[sat, np.clip(np.min(h) - 1.5, 285, 305)]
    setpoint = np.repeat(sat, 2); rec = np.full(setpoint.shape, .7)
    if oat < tin - .5: rec[1::2] = np.clip((sat - oat) / (tin - oat), 0, .7)
    mixed = rec * tin + (1 - rec) * oat; sa = np.minimum(mixed, setpoint)[:, None]
    cool = np.maximum(t + d - h, 0) * 1000 / g; heat = np.maximum(l - t - d, 0) * 1000 / g
    fc = cool[None, :] / (AIR * np.maximum(h[None, :] - sa, .05)); fh = heat[None, :] / (AIR * np.maximum(DISCH - l[None, :], .5))
    wc = WATER * np.sqrt(20) * np.maximum(tw - sa, 0); fh = np.minimum(fh, wc / (AIR * np.maximum(DISCH - sa, .1)))
    need = np.maximum(fc, fh)
    pressure = np.clip(2000 * np.max(need / f[None, :], axis=1) ** 2, 200, 2000)
    damper = np.clip(need / (f[None, :] * np.sqrt(pressure[:, None] / 2000)), .1, 1)
    F = damper * f[None, :] * np.sqrt(pressure[:, None] / 2000); G = AIR * F
    Q = np.minimum(np.maximum((l - t - d)[None, :] * 1000 / g[None, :] + G * (l[None, :] - sa), 0), np.minimum(G * np.maximum(DISCH - sa, 0), wc))
    pred = (t + d + g[None, :] * (G * sa + Q) / 1000) / (1 + g[None, :] * G / 1000)
    err = np.maximum(l - pred, 0) + np.maximum(pred - h, 0)
    fan = F.sum(1) * pressure * (2 - rec) / .9; chill = F.sum(1) * AIR * np.maximum(mixed - sa[:, 0], 0) / 3.5
    loss = fan + chill + GW * Q.sum(1) + 65000 * np.sum(err + 2 * err ** 2, axis=1)
    return dict(sat=setpoint, rec=rec, fan=fan, chill=chill, Q=Q.sum(1), pen=65000 * np.sum(err + 2 * err ** 2, axis=1), loss=loss, P=pressure, F=F.sum(1))


tag = sys.argv[1]
d = e_an.load(tag); tr = d['tr']
ts = pd.DatetimeIndex([pd.Timestamp(s['ts']) for s in tr]); wk = ts.dayofweek >= 5
occ = (~wk) & (ts.hour >= 8) & (ts.hour < 18)
rng = np.random.RandomState(0)
idx = np.where(occ)[0]; samp = np.sort(rng.choice(idx, 6, replace=False))
print(f'=== {tag}: v6 internal model on 6 sampled occupied steps, AHU 0 (columns: loss in v6 units W-equivalent)')
for i in samp:
    dg = tr[i]['dg'][0]; a = v6_arrays(dg)
    cho = [j for j in range(len(a['sat'])) if abs(a['sat'][j] - dg['sat']) < 1e-9 and abs(a['rec'][j] - dg['rec']) < 1e-9 and abs(a['F'][j] - dg['G'].sum() / AIR) < 1e-6]
    j = cho[0] if cho else int(np.argmin(a['loss']))
    print(f'{ts[i]} run={dg["run"]} chosen sat {a["sat"][j]:.1f} rec {a["rec"][j]:.2f} P {a["P"][j]:.0f} | loss(chosen) {a["loss"][j]:.0f}  min {a["loss"].min():.0f} at sat {a["sat"][np.argmin(a["loss"])]:.1f}')
    sel = [0, 2, 6, 10, 20, 30, 40]
    print('   SAT  rec   fan_W  chill_W  Qgas_W  pen_W   loss_W   (v6 model, rec=0.7 variant only)')
    for jj in [2 * s_ for s_ in (0, 4, 10, 20, 30, 40)]:
        print(f'   {a["sat"][jj]:5.1f} {a["rec"][jj]:.2f} {a["fan"][jj]:7.0f} {a["chill"][jj]:7.0f} {a["Q"][jj]:7.0f} {a["pen"][jj]:7.0f} {a["loss"][jj]:9.0f}')
# aggregate regret in v6's own model over all running AHU-steps (should be 0 unless the search falls back to 'off')
reg = []; fall = 0; tot = 0
for i in np.where(occ)[0]:
    for k, dg in enumerate(tr[i]['dg']):
        if dg['run'] == 0: fall += 1; continue
        a = v6_arrays(dg); j = int(np.argmin(a['loss'])); tot += 1
        cho = [jj for jj in range(len(a['sat'])) if abs(a['sat'][jj] - dg['sat']) < 1e-9 and abs(a['rec'][jj] - dg['rec']) < 1e-9 and abs(a['F'][jj] - dg['G'].sum() / AIR) < 1e-6]
        if not cho: reg.append(np.nan); continue
        reg.append((a['loss'][cho[0]] - a['loss'][j]) / (a['fan'][j] + a['chill'][j] + 1e-9))
reg = np.array(reg)
print(f'own-model regret over wkday8-18 AHU-steps: n={tot} (off-steps {fall}), unmatched {np.isnan(reg).sum()}, mean regret/elec {np.nanmean(reg)*100:.4f}%  max {np.nanmax(reg)*100:.4f}%')
# true-model regret per step from df
df = pd.read_pickle(f'./e_out/{tag}_df.pkl'); r = df[(df.run == 1) & df.occ]
m6 = (r.m6_fan + r.m6_chill).sum(); jf = (r.jf_fan + r.jf_chill).sum(); meas = (r.fan + r.chill).sum()
print(f'true-model (physical D, optimal flows) SAT/rec regret of v6 config vs grid optimum, wkday8-18: {100*(m6-jf)/meas:.3f}% of fan+chiller ; share of AHU-steps where JF-SAT differs from v6 SAT by >=0.5K: {np.mean(np.abs(r.jf_sat-r.sat)>=0.5):.3f}')
