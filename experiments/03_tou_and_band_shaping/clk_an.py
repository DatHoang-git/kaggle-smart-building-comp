import sys, pandas as pd, numpy as np
df = pd.read_pickle(sys.argv[1])
sim = pd.to_datetime(df.sim_pre)
off = (df.rts - sim)
print('offset rts - sim_pre value counts:', off.value_counts().to_dict())
tH = sim.dt.hour + sim.dt.minute/60
d = ((df.pol_hour - tH + 12) % 24) - 12
print('policy hour - true sim hour: max|d|=%.3g' % d.abs().max(), ' n(|d|>1e-3)=', int((d.abs()>1e-3).sum()))
print('weekday: round vs sim dow mismatches:', int((df.wd_round != sim.dt.dayofweek).sum()), ' floor mismatches:', int((df.wd_floor != sim.dt.dayofweek).sum()))
# tou_eval-style comparison vs reward ts
h = df.pol_hour.astype(float).astype(int) % 24
wk = df.wd_round >= 5
bad = (h != df.rts.dt.hour) | (wk != (df.rts.dt.dayofweek >= 5))
print('tou_eval-style mismatches (int(hour) trunc):', int(bad.sum()), 'of', len(df))
h2 = np.floor(df.pol_hour + 1e-6).astype(int) % 24
bad2 = (h2 != df.rts.dt.hour) | (wk != (df.rts.dt.dayofweek >= 5))
print('with floor(hour+1e-6):', int(bad2.sum()))
# classify
endhour = (df.rts.dt.hour != sim.dt.hour)
endwk = ((df.rts.dt.dayofweek >= 5) != (sim.dt.dayofweek >= 5))
a = bad & (off == pd.Timedelta(minutes=5)) & (h == sim.dt.hour) & (wk == (sim.dt.dayofweek >= 5))
b = bad & ~a & ((df.wd_round != sim.dt.dayofweek) )
c = bad & ~a & ~b
print('class a (pure end-of-step offset):', int(a.sum()), ' b (weekday decode off):', int(b.sum()), ' c (other, e.g. hour int-truncation):', int(c.sum()))
print('  of a: hour-boundary', int((a & endhour).sum()), ' weekend-flag-boundary', int((a & endwk).sum()))
cols = ['i','pol_hour','wd_round','wd_floor','sim_pre','rts']
if (b|c).any(): print(df[b|c][cols].head(10).to_string())
print('mismatch by minute-of-sim-hour (a):', sim[a].dt.minute.value_counts().sort_index().to_dict())
print('mismatch c by hour/min:', sim[c].dt.strftime('%H:%M').value_counts().head(10).to_dict())
print('first/last sim', sim.iloc[0], sim.iloc[-1], ' rts first', df.rts.iloc[0])
print('pol_hour frac unique (min):', sorted(set(np.round((df.pol_hour*12)%1,4)))[:5])
print('rows where pol_hour*12 not near integer:', int((np.abs(df.pol_hour*12-np.round(df.pol_hour*12))>1e-3).sum()))
print('pol_hour exact-integer-below cases (pol_hour<round-1e-9):', int(((df.pol_hour - df.pol_hour.round()) < -1e-9).sum()), 'of hour-aligned', int((np.abs(df.pol_hour-df.pol_hour.round())<1e-3).sum()))
