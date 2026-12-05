"""w3 analysis of one run.  usage: w3_an.py TAG   (reads w3_out/TAG.pkl, writes w3_out/TAG_df.pkl and prints)"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import w3_an_lib as E
RC = E.RC
AIR = 1207.2; WATER = 125.4; DISCH = 308.15; GW = .30
tag = sys.argv[1]
df, aux = E.analyse(tag, verbose=True)
E.report(tag, df, aux)
d = aux['d']; tr = d['tr']; n = aux['n']; ts = aux['ts']; elec = aux['elec']; now = aux['now']; occ = aux['occ']
za = np.asarray(d['za']); nz = len(za); nA = len(tr[0]['per'])
area = np.asarray(d['area_pol'], float)
lo_b, hi_b = d['meta_window']
wk = ts.dayofweek >= 5
hour = ts.hour + ts.minute / 60.
r = df[df.run == 1].copy()
print(f'\n##### {tag}: zones {nz}, AHUs {nA}, area(policy) {area.sum():.0f} m2, area/AHU {area.sum()/nA:.0f}, band [{lo_b:.2f},{hi_b:.2f}] K, steps {n}')
# ---------- electricity intensity
print(f'mean elec kW {elec.mean()/1e3:.1f}  = {elec.mean()/area.sum():.3f} W/m2 = {elec.mean()/1e3/nA:.2f} kW/AHU ; reward energy {d["rc"]["energy"].mean():.5f} carbon {d["rc"]["carbon"].mean():.5f} comfort {d["rc"]["comfort"].mean():.5f} loss {d["rc"]["loss"].mean():.5f}')
# ---------- component shares by period
sets = {'all': np.ones(n, bool), 'wkday8-18': occ, 'now(comfort mode)': now, 'not now': ~now, 'weekend': wk, 'night 22-6': (hour >= 22) | (hour < 6)}
print('--- run-fraction of AHU-steps, mean kW by component')
g = lambda k: np.array([[p[k] for p in s['per']] for s in tr], float)
fin, fex, ac = g('fan_in'), g('fan_ex'), np.abs(g('ac')); run = g('run') > 0; pump = aux['pump']
print(f'{"set":18s} {"n":>5s} {"runfrac":>7s} {"elec":>6s} {"fan_in":>6s} {"fan_ex":>6s} {"chill":>6s} {"pump":>5s} | share% fan chill pump')
for nm, m in sets.items():
    if m.sum() == 0: continue
    e = elec[m].mean()
    print(f'{nm:18s} {m.sum():5d} {run[m].mean():7.2f} {e/1e3:6.1f} {fin[m].sum(1).mean()/1e3:6.1f} {fex[m].sum(1).mean()/1e3:6.1f} {ac[m].sum(1).mean()/1e3:6.1f} {pump[m].mean()/1e3:5.2f} | {100*(fin[m].sum()+fex[m].sum())/elec[m].sum():5.1f} {100*ac[m].sum()/elec[m].sum():5.1f} {100*pump[m].sum()/elec[m].sum():5.1f}')
# ---------- floor ratios by set (fan, chill, total vs structural floors)
print('--- ratio measured / structural floor  (AHU-steps with AHU running)  [fan/fanMin(any SAT) , chill/chillMin(any SAT,rec) , (fan+chill)/JF , (fan+chill)/elec-only-opt , model@v6cfg/JF]')
tot_rows = {}
for nm, m in sets.items():
    rr = r[m[r.i.values]]
    if len(rr) == 0: continue
    fm, cm = rr.fan.sum(), rr.chill.sum(); tm = fm + cm
    jf = (rr.jf_fan + rr.jf_chill).sum(); ef = (rr.ef_fan + rr.ef_chill).sum(); m6 = (rr.m6_fan + rr.m6_chill).sum()
    print(f'{nm:18s} AHUsteps {len(rr):5d} fan {fm/rr.fo_fan.sum():.3f}  chill {cm/max(rr.cf_chill.sum(),1):.3f}  tot/JF {tm/jf:.3f}  tot/ef {tm/ef:.3f}  m6cfg/JF {m6/jf:.3f}  slack kWh(fan+chill meas-JF) {(tm-jf)*300/3.6e6:.1f} of {tm*300/3.6e6:.1f}')
    tot_rows[nm] = (tm - jf) * 300 / 3.6e6
# ---------- airflow vs minimum and flow above need
print('--- airflow per zone vs minimum damper (AHU running)')
for nm in ('wkday8-18', 'now(comfort mode)', 'not now'):
    m = sets[nm]; Fs = 0.; Fext = 0.; Fmin_s = 0.; atmin = 0; cnt = 0; fanE = 0.; fanE_P = 0.; Dp = 0.; Dp_min = 0.
    for i in np.where(m)[0]:
        s = tr[i]; tz = 0.5 * (s['tpre'] + s['tpost'])
        for k, p in enumerate(s['per']):
            if not p['run'] or p['flow'] < .05: continue
            ids = np.where(za == k)[0]; F = s['vflow'][ids]; Tz = tz[ids]
            D = F * RC * (Tz - p['sa_phys']) - s['vreh'][ids]
            need = np.where(D > 0, D / (RC * np.maximum(Tz - p['sa_phys'], .25)), 0.)
            fmin = 0.1 * s['vmax'][ids] * np.sqrt(max(p['Pst'], 200.) / 2000.)
            Fs += F.sum(); Fext += np.maximum(F - need, 0).sum(); Fmin_s += fmin.sum()
            at = F <= 1.05 * fmin; atmin += at.sum(); cnt += len(ids)
            Dp += np.maximum(D, 0).sum(); Dp_min += np.maximum(D, 0)[at].sum()
            fanE += p['fan']; fanE_P += p['fan'] * max(0., 1 - 200. / max(p['Pst'], 200.))
    if cnt == 0: continue
    print(f'{nm:18s} zone-steps {cnt:6d}: mean flow/min-flow {Fs/Fmin_s:5.2f} ; zone-steps at min damper {100*atmin/cnt:5.1f}% ; flow above load-need {100*Fext/Fs:5.1f}% of flow ; delivered cooling carried by at-min zones {100*Dp_min/max(Dp,1):5.1f}% ; fan energy attributable to P above 200Pa {100*fanE_P/fanE:5.1f}%')
# ---------- overcooling
print(f'--- zone temperature vs comfort window [{lo_b:.2f},{hi_b:.2f}] (mid-step zone temp, all zone-steps)')
Tz_all = np.array([0.5 * (s['tpre'] + s['tpost']) for s in tr])         # (n,nz)
Dpos = np.zeros((n, nz))
for i, s in enumerate(tr):
    for k, p in enumerate(s['per']):
        if run[i, k] and p['flow'] > .05:
            ids = np.where(za == k)[0]
            Dpos[i, ids] = np.maximum(s['vflow'][ids] * RC * (Tz_all[i, ids] - p['sa_phys']) - s['vreh'][ids], 0)
for nm in ('wkday8-18', 'now(comfort mode)', 'not now', 'weekend', 'night 22-6'):
    m = sets[nm]
    if m.sum() == 0: continue
    T = Tz_all[m]; Dm = Dpos[m]
    oc5 = T < hi_b - 0.5; oc1 = T < hi_b - 1.0; below = T < lo_b; above = T > hi_b
    print(f'{nm:18s} zone-steps {T.size:7d}: mean T-hi {np.mean(T-hi_b):6.2f} K | frac T<hi-0.5 {oc5.mean():.3f}  T<hi-1 {oc1.mean():.3f}  T<lo {below.mean():.3f}  T>hi {above.mean():.3f} | share of delivered cooling D going to zone-steps with T<hi-0.5: {100*Dm[oc5].sum()/max(Dm.sum(),1):5.1f}%  (T<hi-1: {100*Dm[oc1].sum()/max(Dm.sum(),1):5.1f}%)')
# v6-own band (hi incl. off-hours treatment)
if tr[0]['dg']:
    print('--- v6 own band (dg lo/hi, zones of running AHUs)')
    for nm in ('now(comfort mode)', 'not now'):
        m = np.where(sets[nm])[0]; sh = []; sl = []; hv = []; lv = []
        for i in m:
            for k, dg in enumerate(tr[i]['dg']):
                if dg['run'] == 0: continue
                sh.append(dg['hi'] - dg['t']); sl.append(dg['t'] - dg['lo']); hv.append(dg['hi']); lv.append(dg['lo'])
        if sh:
            sh = np.concatenate(sh); sl = np.concatenate(sl)
            print(f'{nm:18s} own hi mean {np.concatenate(hv).mean():.2f} lo mean {np.concatenate(lv).mean():.2f}; hi-T mean {sh.mean():.2f} K  frac hi-T>0.5 {np.mean(sh>0.5):.3f}  >1 {np.mean(sh>1):.3f}; T-lo mean {sl.mean():.2f}')
# ---------- SAT / rec chosen vs one-step optimum in the v6 search (own model) and in the true floor model
if tr[0]['dg']:
    def v6_arrays(dg):
        t, dr, l, h, gg, f = dg['t'], dg['d'], dg['lo'], dg['hi'], dg['g'], dg['f']; oat = dg['oat']; tw = dg['tw']; tin = dg['tin']
        sat = np.arange(285., 305.01, .5); sat = np.r_[sat, np.clip(np.min(h) - 1.5, 285, 305)]
        setpoint = np.repeat(sat, 2); rec = np.full(setpoint.shape, .7)
        if oat < tin - .5: rec[1::2] = np.clip((sat - oat) / (tin - oat), 0, .7)
        mixed = rec * tin + (1 - rec) * oat; sa = np.minimum(mixed, setpoint)[:, None]
        cool = np.maximum(t + dr - h, 0) * 1000 / gg; heat = np.maximum(l - t - dr, 0) * 1000 / gg
        fc = cool[None, :] / (AIR * np.maximum(h[None, :] - sa, .05)); fh = heat[None, :] / (AIR * np.maximum(DISCH - l[None, :], .5))
        wc = WATER * np.sqrt(20) * np.maximum(tw - sa, 0); fh = np.minimum(fh, wc / (AIR * np.maximum(DISCH - sa, .1)))
        need = np.maximum(fc, fh)
        pressure = np.clip(2000 * np.max(need / f[None, :], axis=1) ** 2, 200, 2000)
        damper = np.clip(need / (f[None, :] * np.sqrt(pressure[:, None] / 2000)), .1, 1)
        F = damper * f[None, :] * np.sqrt(pressure[:, None] / 2000); G = AIR * F
        Q = np.minimum(np.maximum((l - t - dr)[None, :] * 1000 / gg[None, :] + G * (l[None, :] - sa), 0), np.minimum(G * np.maximum(DISCH - sa, 0), wc))
        pred = (t + dr + gg[None, :] * (G * sa + Q) / 1000) / (1 + gg[None, :] * G / 1000)
        err = np.maximum(l - pred, 0) + np.maximum(pred - h, 0)
        fan = F.sum(1) * pressure * (2 - rec) / .9; chill = F.sum(1) * AIR * np.maximum(mixed - sa[:, 0], 0) / 3.5
        return dict(sat=setpoint, rec=rec, fan=fan, chill=chill, loss=fan + chill + GW * Q.sum(1) + 65000 * np.sum(err + 2 * err ** 2, axis=1), F=F.sum(1))
    for nm in ('wkday8-18', 'now(comfort mode)', 'not now'):
        reg = []; offs = 0; tot = 0; satdiff = []; recd = []
        for i in np.where(sets[nm])[0]:
            for k, dg in enumerate(tr[i]['dg']):
                tot += 1
                if dg['run'] == 0: offs += 1; continue
                a = v6_arrays(dg); j = int(np.argmin(a['loss']))
                cho = [jj for jj in range(len(a['sat'])) if abs(a['sat'][jj] - dg['sat']) < 1e-9 and abs(a['rec'][jj] - dg['rec']) < 1e-9 and abs(a['F'][jj] - dg['G'].sum() / AIR) < 1e-6]
                if not cho: reg.append(np.nan); continue
                reg.append((a['loss'][cho[0]] - a['loss'][j]) / (a['fan'][j] + a['chill'][j] + 1e-9))
        reg = np.array(reg)
        if len(reg) == 0:
            print(f'{nm:18s} own-model: all {tot} AHU-steps off'); continue
        print(f'{nm:18s} v6-own-model one-step regret: AHU-steps {tot}, off {offs}, run {len(reg)}, unmatched {np.isnan(reg).sum()}, mean regret/(fan+chill) {np.nanmean(reg)*100:.4f}% max {np.nanmax(reg)*100:.3f}%')
    for nm in ('wkday8-18', 'now(comfort mode)', 'not now'):
        rr = r[sets[nm][r.i.values]]
        if len(rr) == 0: continue
        m6 = (rr.m6_fan + rr.m6_chill).sum(); jf = (rr.jf_fan + rr.jf_chill).sum(); meas = (rr.fan + rr.chill).sum()
        print(f'{nm:18s} true-model SAT/rec regret (v6 cfg vs grid optimum) {100*(m6-jf)/meas:.3f}% of fan+chill ; AHU-steps JF-SAT differs by >=0.5K: {np.mean(np.abs(rr.jf_sat-rr.sat)>=.5):.3f} ; v6 SAT mean {rr.sat.mean():.2f} rec {rr.rec.mean():.2f} ; JF SAT {rr.jf_sat.mean():.2f} rec {rr.jf_rec.mean():.2f}; frac running P<=210: {np.mean(rr.P<=210):.2f}')
else:
    for nm in ('wkday8-18', 'now(comfort mode)', 'not now'):
        rr = r[sets[nm][r.i.values]]
        if len(rr) == 0: continue
        print(f'{nm:18s} (no search) sat mean {rr.sat.mean():.2f} rec {rr.rec.mean():.2f} P mean {rr.P.mean():.0f} ; JF SAT {rr.jf_sat.mean():.2f} rec {rr.jf_rec.mean():.2f}; tsa phys mean {rr.tsa.mean():.2f}')
# ---------- zone temps
print('--- mean zone T by period (K): ' + ' ; '.join(f'{nm} {Tz_all[m].mean():.2f}' for nm, m in sets.items() if m.sum()))
print(f'mean outdoor T wkday8-18 {np.mean([tr[i]["amb"] for i in np.where(occ)[0]]):.2f}, night {np.mean([tr[i]["amb"] for i in np.where(sets["night 22-6"])[0]]):.2f}')
# reheat / gas
R = np.array([s['vreh'].sum() for s in tr]); print(f'reheat mean {R.mean()/1e3:.2f} kW ; burner mean {np.mean([s["burner"] for s in tr])/1e3:.2f} kW')
