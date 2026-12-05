"""w3 copy of e_an.py (paths -> w3_out, dg optional for PID). E-ELEC analysis. usage: e_an.py scenario_tag [pkl]   (reads e_out/<tag>.pkl)"""
import sys, pickle, numpy as np, pandas as pd
RC = 1.2 * 1006.0          # rho*cp [W/K per m3/s]
COP = 3.5; EFF = 0.9; WG = 0.30
SATS = np.arange(285., 305.01, 0.5)
RECS = np.arange(0., 0.7001, 0.05)


def load(tag):
    d = pickle.load(open(f'./w3_out/{tag}.pkl', 'rb'))
    return d


def floor_grid(Tz, D, vmax, tret, toa, sat_extra=None, rec_extra=None):
    """Tz,D,vmax (m,) ; returns dict of arrays over grid G (SATS x RECS [+ 1 extra point at the end])."""
    S, Rr = np.meshgrid(SATS, RECS, indexing='ij')
    sat = S.ravel(); rec = Rr.ravel()
    if sat_extra is not None:
        sat = np.r_[sat, sat_extra]; rec = np.r_[rec, rec_extra]
    tmix = rec * tret + (1 - rec) * toa
    tsa = np.minimum(tmix, sat)
    dT = Tz[None, :] - tsa[:, None]                       # (G,m)
    pos = D[None, :] > 0
    ok = np.where(pos, dT > 0.25, True)
    need = np.where(pos, D[None, :] / (RC * np.maximum(dT, 0.25)), 0.)
    P = np.full(len(sat), 200.)
    for _ in range(6):
        fmin = 0.1 * vmax[None, :] * np.sqrt(P[:, None] / 2000.)
        F = np.maximum(fmin, need)
        Pn = np.clip(2000. * np.max((F / vmax[None, :]) ** 2, axis=1), 200., 2000.)
        if np.all(Pn <= P + 1e-9): break
        P = np.maximum(P, Pn)
    fmin = 0.1 * vmax[None, :] * np.sqrt(P[:, None] / 2000.)
    F = np.maximum(fmin, need)
    feas = ok.all(axis=1) & (np.max((F / vmax[None, :]) ** 2, axis=1) * 2000. <= 2000. + 1e-6)
    R = np.maximum(F * RC * dT - D[None, :], 0.)
    fan = F.sum(1) * P * (2 - rec) / EFF
    chill = F.sum(1) * RC * np.maximum(tmix - sat, 0.) / COP
    gas = R.sum(1)
    return dict(sat=sat, rec=rec, fan=fan, chill=chill, gas=gas, P=P, F=F.sum(1), feas=feas)


def analyse(tag, verbose=True):
    d = load(tag); tr = d['tr']; za = np.asarray(d['za']); nA = len(tr[0]['per'])
    n = len(tr)
    ts = pd.DatetimeIndex([pd.Timestamp(s['ts']) for s in tr])
    hour = ts.hour + ts.minute / 60.; wk = ts.dayofweek >= 5
    now = np.array([s['now'] for s in tr])
    g = lambda k: np.array([[p[k] for p in s['per']] for s in tr], float)   # (n,nA)
    fan = g('fan'); fin = g('fan_in'); fex = g('fan_ex'); ac = np.abs(g('ac')); run = g('run') > 0
    pump = np.array([s['pump'] for s in tr])
    rec = g('rec'); Pst = g('Pst'); satsp = g('sat_sp'); tret = g('tret'); sa_phys = g('sa_phys'); mix_phys = g('mixed_phys'); mix = g('mixed')
    flow = g('flow')
    toa_p = np.array([s['ambp'] for s in tr]); toa = np.array([s['amb'] for s in tr])
    elec = fan.sum(1) + ac.sum(1) + pump
    # check vs reward
    price_chk = d['rc']['elec_usd'] / np.maximum(elec * 300., 1e-9)
    occ = (~wk) & (hour >= 8) & (hour < 18)
    out = dict(tag=tag, n=n, start=str(ts[0]), end=str(ts[-1]), loss=d['res']['loss'], elec_usd=d['res']['elec_usd'], gas_usd=d['res']['gas_usd'])
    sets = {'all': np.ones(n, bool), 'wkday8-18': occ, 'comfort_now': now, 'night/off(not now)': ~now}
    if verbose:
        print(f'=== {tag}: steps {n} {ts[0]} .. {ts[-1]}  loss {d["res"]["loss"]:.5f} comfort {d["res"]["comfort"]:.5f} energy {d["res"]["energy"]:.5f} carbon {d["res"]["carbon"]:.5f} elec$ {d["res"]["elec_usd"]:.2f} gas$ {d["res"]["gas_usd"]:.2f}')
        print(f'price check (elec_usd/(W*300s)) min/max over steps with elec>0: {price_chk[elec>1].min():.3e} {price_chk[elec>1].max():.3e}  (expected 4.4e-8..5.6e-8 $/Ws)')
        print('--- electricity split (mean kW, share of total elec)')
        print(f'{"set":20s} {"n":>5s} {"total":>7s} {"fan_in":>7s} {"fan_ex":>7s} {"chiller":>8s} {"pump":>6s} | share% fan_in fan_ex chiller pump')
        for nm, m in sets.items():
            if m.sum() == 0: continue
            t = elec[m].mean()
            print(f'{nm:20s} {m.sum():5d} {t/1e3:7.1f} {fin[m].sum(1).mean()/1e3:7.1f} {fex[m].sum(1).mean()/1e3:7.1f} {ac[m].sum(1).mean()/1e3:8.1f} {pump[m].mean()/1e3:6.2f} | {100*fin[m].sum()/elec[m].sum():5.1f} {100*fex[m].sum()/elec[m].sum():5.1f} {100*ac[m].sum()/elec[m].sum():6.1f} {100*pump[m].sum()/elec[m].sum():5.2f}')
    # ---- per-step per-AHU physical decomposition + floors
    rows = []
    dgs = [s['dg'] for s in tr]
    stat = dict(coil_th=[], Dair=[], R=[], OA=[], RET=[], coil_phys=[])
    res = []
    for i, s in enumerate(tr):
        tz = 0.5 * (s['tpre'] + s['tpost'])
        for k in range(nA):
            ids = np.where(za == k)[0]
            p = s['per'][k]
            if not run[i, k] or flow[i, k] < 0.05:
                res.append(dict(i=i, k=k, run=0)); continue
            F = s['vflow'][ids]; Tz = tz[ids]; Tsa = p['sa_phys']
            Dair = F * RC * (Tz - Tsa); R = s['vreh'][ids]
            D = Dair - R
            coil_phys = F.sum() * RC * (p['mixed_phys'] - Tsa)
            OA = F.sum() * RC * (1 - p['rec']) * (toa[i] - p['tret_pre'])
            RET = (F * RC * (p['tret_pre'] - Tz)).sum()
            vmax = s['vmax'][ids]
            fl = floor_grid(Tz, D, vmax, p['tret'], toa_p[i], sat_extra=p['sat_sp'], rec_extra=p['rec'])
            feas = fl['feas']
            r = dict(i=i, k=k, run=1, coil_th=ac[i, k] * COP, coil_phys=coil_phys, Dair=Dair.sum(), Dnet=D.sum(), Dpos=np.maximum(D, 0).sum(), R=R.sum(), OA=OA, RET=RET,
                     fan=fan[i, k], chill=ac[i, k], F=F.sum(), P=Pst[i, k], rec=p['rec'], sat=p['sat_sp'], tsa=Tsa, tmix=p['mixed_phys'])
            # v6-config evaluated in the floor model (optimal flows/pressure for v6's SAT/rec)
            j = len(fl['sat']) - 1
            r.update(m6_fan=fl['fan'][j], m6_chill=fl['chill'][j], m6_gas=fl['gas'][j], m6_feas=bool(feas[j]))
            cost = fl['fan'] + fl['chill'] + WG * fl['gas']; cost = np.where(feas, cost, np.inf)
            b = np.argmin(cost)
            r.update(jf_fan=fl['fan'][b], jf_chill=fl['chill'][b], jf_gas=fl['gas'][b], jf_sat=fl['sat'][b], jf_rec=fl['rec'][b], jf_P=fl['P'][b], jf_F=fl['F'][b])
            # elec-only optimum (R free of charge) -> lower bound on fan+chiller
            ce = np.where(feas, fl['fan'] + fl['chill'], np.inf); be = np.argmin(ce)
            r.update(ef_fan=fl['fan'][be], ef_chill=fl['chill'][be], ef_sat=fl['sat'][be], ef_gas=fl['gas'][be])
            # fan-only floor: SAT=285, rec=0.7 (min flow, min exhaust)
            f285 = np.where((fl['sat'] == 285.) & (np.isclose(fl['rec'], 0.7)))[0][0]
            r.update(f285_fan=fl['fan'][f285], f285_chill=fl['chill'][f285], f285_gas=fl['gas'][f285], f285_feas=bool(feas[f285]), f285_P=fl['P'][f285], f285_F=fl['F'][f285])
            # chiller-only optimum
            cc = np.where(feas, fl['chill'], np.inf); bc = np.argmin(cc)
            r.update(cf_chill=fl['chill'][bc], cf_fan=fl['fan'][bc], cf_sat=fl['sat'][bc], cf_rec=fl['rec'][bc])
            # fan-only optimum over the whole grid
            cfn = np.where(feas, fl['fan'], np.inf); bf = np.argmin(cfn)
            r.update(fo_fan=fl['fan'][bf], fo_chill=fl['chill'][bf], fo_sat=fl['sat'][bf])
            # fraction of zone-steps at the damper floor for v6's actual flows
            r.update(atmin=float(np.mean(s['vdamp'][ids] <= 0.1001)), zmin=float(np.mean(F <= 1.05 * 0.1 * vmax * np.sqrt(max(p['Pst'], 200.) / 2000.))))
            # zone temperature slack to upper comfort limit
            if s['dg']:
                dg = s['dg'][k]
                r.update(slack_hi=float(np.mean(dg['hi'] - dg['t'])), slack_lo=float(np.mean(dg['t'] - dg['lo'])), tz_mean=float(np.mean(Tz)), hi=float(np.mean(dg['hi'])))
            else:
                r.update(slack_hi=np.nan, slack_lo=np.nan, tz_mean=float(np.mean(Tz)), hi=np.nan)
            res.append(r)
    df = pd.DataFrame(res)
    df['ts'] = ts[df['i'].values]; df['occ'] = occ[df['i'].values]; df['now'] = now[df['i'].values]; df['h'] = hour[df['i'].values]
    df.to_pickle(f'./w3_out/{tag}_df.pkl')
    return df, dict(elec=elec, fan=fan, ac=ac, pump=pump, occ=occ, now=now, n=n, ts=ts, d=d)


def report(tag, df, aux):
    r = df[df.run == 1]
    elec = aux['elec']; occ = aux['occ']; now = aux['now']; n = aux['n']
    print('--- chiller thermal-load decomposition over AHU-steps with AHU running (mean kW summed over 4 AHUs per step, steps = all steps in set)')
    for nm, m in (('all', np.ones(n, bool)), ('wkday8-18', occ), ('comfort_now', now)):
        rr = r[m[r.i.values]]
        if len(rr) == 0: continue
        per = lambda c: rr[c].sum() / m.sum() / 1e3
        print(f'{nm:12s} coil_billed {per("coil_th"):7.1f} coil_phys {per("coil_phys"):7.1f} | sum(Dair) {per("Dair"):7.1f} = Dnet {per("Dnet"):7.1f} + reheat(iii) {per("R"):6.1f} | OA(ii) {per("OA"):7.1f} RET {per("RET"):6.1f}  chk {per("Dair")+per("OA")+per("RET")-per("coil_phys"):6.2f}')
    print('--- floors  (sums over AHU-steps with AHU running; energies are mean kW over all steps in the set)')
    hdr = f'{"set":12s} {"elec_meas":>9s} {"fan_meas":>8s} {"chill_meas":>10s} | {"m6cfg_fan":>9s} {"m6cfg_ch":>8s} | {"JF_fan":>7s} {"JF_ch":>7s} {"JF_gas*":>7s} | {"fan285":>7s} {"ch@285":>7s} | {"chillMin":>8s} {"fanMin":>7s}'
    print(hdr)
    out = {}
    for nm, m in (('all', np.ones(n, bool)), ('wkday8-18', occ), ('comfort_now', now), ('wkday8-18&now', occ & now)):
        rr = r[m[r.i.values]]
        if len(rr) == 0: continue
        per = lambda c: rr[c].sum() / m.sum() / 1e3
        em = elec[m].mean() / 1e3
        print(f'{nm:12s} {em:9.1f} {per("fan"):8.1f} {per("chill"):10.1f} | {per("m6_fan"):9.1f} {per("m6_chill"):8.1f} | {per("jf_fan"):7.1f} {per("jf_chill"):7.1f} {per("jf_gas"):7.1f} | {per("f285_fan"):7.1f} {per("f285_chill"):7.1f} | {per("cf_chill"):8.1f} {per("fo_fan"):7.1f}')
        fm = rr.fan.sum(); cm = rr.chill.sum(); tm = fm + cm
        jf = (rr.jf_fan + rr.jf_chill).sum(); m6 = (rr.m6_fan + rr.m6_chill).sum(); ef = (rr.ef_fan + rr.ef_chill).sum()
        pump_s = aux['pump'][m].sum() / 300 * 300  # W*steps
        print(f'    ratios: fan_meas/fan_floor@285={fm/rr.f285_fan.sum():.3f}  fan_meas/fanMin(any SAT)={fm/rr.fo_fan.sum():.3f}  chill_meas/chill_min(any SAT/rec)={cm/rr.cf_chill.sum():.3f}  chill_meas/chill@285={cm/rr.f285_chill.sum():.3f}')
        print(f'    (fan+chill)_meas/(fan+chill)_JF={tm/jf:.3f}  /elec-only-opt={tm/ef:.3f}  meas/model-at-v6-cfg={tm/m6:.3f}  model-at-v6-cfg/JF={m6/jf:.3f}  [SAT/rec regret = {(m6-jf)/tm*100:.1f}% of meas fan+chill ; flow/pressure allocation gap = {(tm-m6)/tm*100:.1f}%]')
        wj = ((rr.fan + rr.chill + WG * rr.R).sum()) / ((rr.jf_fan + rr.jf_chill + WG * rr.jf_gas).sum())
        print(f'    joint incl. gas(0.3W/W): (fan+chill+0.3*reheat)_meas/JF = {wj:.3f} ; reheat meas {rr.R.sum()/m.sum()/1e3:.2f} kW vs JF reheat {rr.jf_gas.sum()/m.sum()/1e3:.2f} kW')
        out[nm] = dict(ratio_fan285=fm / rr.f285_fan.sum(), ratio_fanmin=fm / rr.fo_fan.sum(), ratio_chill=cm / rr.cf_chill.sum(), ratio_tot_JF=tm / jf, regret_sat_pct=(m6 - jf) / tm * 100, alloc_gap_pct=(tm - m6) / tm * 100)
    # pressure / damper floor statistics
    rr = r[occ[r.i.values]]
    if len(rr):
        print(f'--- fan at floor (wkday8-18, AHU running): mean P_set {rr.P.mean():.0f} Pa ; frac AHU-steps P<=210 Pa {np.mean(rr.P<=210):.2f} ; mean frac zones at min damper {rr.atmin.mean():.2f} ; mean frac zones flow<=1.05*Fmin {rr.zmin.mean():.2f}')
        print(f'    mean flow v6 {rr.F.mean():.2f} m3/s per AHU ; JF flow {rr.jf_F.mean():.2f} ; flow@285 {rr.f285_F.mean():.2f} ; JF P {rr.jf_P.mean():.0f} Pa ; f285 P {rr.f285_P.mean():.0f}')
        print(f'    v6 SAT mean {rr.sat.mean():.2f} (sd {rr.sat.std():.2f}) rec {rr.rec.mean():.2f} | JF SAT {rr.jf_sat.mean():.2f} rec {rr.jf_rec.mean():.2f} | chiller-only opt SAT {rr.cf_sat.mean():.2f} rec {rr.cf_rec.mean():.2f}')
        print(f'    zone T slack to hi bound (hi - T) mean {rr.slack_hi.mean():.2f} K ; to lo {rr.slack_lo.mean():.2f} K ; mean Tz {rr.tz_mean.mean():.2f} hi {rr.hi.mean():.2f}')
        print(f'    mean outdoor-air load share: OA/coil_phys = {rr.OA.sum()/rr.coil_phys.sum():.2f} ; Dnet/coil_phys {rr.Dnet.sum()/rr.coil_phys.sum():.2f} ; reheat/coil_phys {rr.R.sum()/rr.coil_phys.sum():.3f}')
    return out


if __name__ == '__main__':
    tag = sys.argv[1]
    df, aux = analyse(tag)
    report(tag, df, aux)
