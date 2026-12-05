import sys, numpy as np, pandas as pd
AIR = 1207.2; WATER = 125.6; DIS = 308.15; LO, HI = 294.0, 297.0

def load(p):
    b = np.load(p)
    names = [str(x) for x in b['names']]
    ref = [str(x) for x in b['ref_zones']]
    # tracker order -> reference order
    perm = np.array([names.index(z) for z in ref])
    d = {k: b[k] for k in b.files}
    for k in ['Z', 'flow', 'damper', 'valve', 'flowratio', 'q']:
        d[k] = b[k][:, perm]
    d['zone_ahu'] = b['zone_ahu'][perm]
    d['ref'] = ref
    ts = pd.to_datetime(b['ts'])
    d['dow'] = np.array([t.dayofweek for t in ts]); d['hr'] = np.array([t.hour + t.minute / 60 for t in ts]); d['ts'] = ts
    sched = (d['dow'] < 5) & (d['hr'] >= 6) & (d['hr'] < 19)
    dates = np.array([t.date() for t in ts]); occd = b['occ']
    has = {dt: occd[dates == dt].max() > 0 for dt in set(dates)}
    d['occ_mask'] = sched & np.array([has[x] for x in dates])      # schedule steps on days that really have occupants (Mon 2023-01-02 is a holiday)
    return d

def summ(d, n=None):
    n = n or len(d['loss'])
    m = d['occ_mask'][:n]; Z = d['Z'][:n]
    inb = (Z >= LO) & (Z <= HI)
    mi = [i for i, t in enumerate(d['ts'][:n]) if t.dayofweek == 0 and t.hour == 7 and t.minute == 0]
    ti = [i for i, t in enumerate(d['ts'][:n]) if t.dayofweek == 1 and t.hour == 7 and t.minute == 0]
    return dict(tue0700=float(inb[ti[0]].mean()) if ti else None, loss=float(d['loss'][:n].mean()), comfort=float(d['comfort'][:n].mean()), energy=float(d['energy'][:n].mean()),
                carbon=float(d['carbon'][:n].mean()), inband_occ=float(inb[m].mean()), below_occ=float((Z[m] < LO).mean()),
                mon0700=float(inb[mi[0]].mean()) if mi else None, zone_inband=inb[m].mean(axis=0))

def qmax(Tz, sa, tw, Fmax=2.0, Cw=WATER * np.sqrt(20), Fmin=0.063):
    """best net heat [W] into zone over air flow F in [Fmin,Fmax], full valve, dp=20, discharge cap 308.15."""
    F = np.linspace(Fmin, Fmax, 200)[:, None] if np.ndim(Tz) else np.linspace(Fmin, Fmax, 200)
    G = AIR * F
    net = G * (sa - Tz) + np.minimum(Cw * np.maximum(tw - sa, 0), G * np.maximum(DIS - sa, 0))
    return net.max(axis=0), F[net.argmax(axis=0)] if net.ndim > 1 else F[net.argmax()]

def qneed(theta, bias, oat, Tb=294.1):
    """steady net heat [W] needed to hold Tb at outdoor oat (RLS: drift const + outside + occupied-mode terms)."""
    drift = theta[:, 0] + theta[:, 1] * (oat - Tb) / 20 + theta[:, 4] + bias
    return -drift / theta[:, 5] * 1000
