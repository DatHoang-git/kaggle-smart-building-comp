import numpy as np, pandas as pd
d=np.load('./o_out/fb_pass1.npz')
occ=d['occ']; ts=pd.to_datetime(d['ts']); n,nz=occ.shape
hour=ts.hour+ts.minute/60; dow=ts.dayofweek
wk=(dow<5)
win=(hour>=6)&(hour<19)
print('steps',n,'zones',nz,'first',ts[0],'last',ts[-1])
# any occupancy on weekends?
print('occupancy>0 on weekend steps:', (occ[dow>=5].sum()>0), ' total person-steps weekday', occ[wk].sum())
# fraction of zone-hours empty, weekdays 6-19
m=wk&win
emp=(occ[m]<=1e-9)
print('weekday 6-19h: zone-steps', emp.size, 'fraction empty (avg occupancy==0 in step): %.4f'%emp.mean())
# by hour
for h in range(6,19):
    mh=wk&(np.floor(hour)==h); print(' hour %2d empty frac %.3f  mean people/zone %.3f'%(h,(occ[mh]<=1e-9).mean(),occ[mh].mean()))
# fully-empty building steps in window (weekday)
tot=occ.sum(1)
print('weekday 6-19: building empty fraction %.4f'%(tot[m]==0).mean())
# empty for next 2h / 1h (future)
def future_empty(Hs):
    out=np.zeros_like(occ,bool)
    nxt=np.full(nz,10**6.)
    res=np.zeros_like(occ)
    for i in range(n-1,-1,-1):
        nxt=np.where(occ[i]>1e-9,0,nxt+1); res[i]=nxt
    return res
r=future_empty(24)
print('weekday 6-19: frac zone-steps empty now AND next 2h: %.4f ; next 1h: %.4f'%(((r[m]>24)).mean(),((r[m]>12)).mean()))
# whole-day weekday 0-24 incl. time before 6 and after 19
mw=wk
print('weekday 24h: empty-now AND next 2h: %.4f'%((r[mw]>24).mean()))
# arrival distribution: per person arrival = increments in occupancy between steps
inc=np.diff(occ,axis=0,prepend=0)
arr=(inc>1e-9)
# first arrival per zone per weekday
days=pd.Series(ts.normalize())
first=[]
allarr=[]
for dd in sorted(set(ts[wk].normalize())):
    md=(ts.normalize()==dd)
    for z in range(nz):
        idx=np.where(arr[md,z])[0]
        if len(idx): first.append(hour[md][idx[0]])
        for ix in idx: allarr.append(hour[md][ix])
first=np.array(first); allarr=np.array(allarr)
ndays=len(set(ts[wk].normalize()))
print('weekdays',ndays,'zone-days',ndays*nz,'zone-days with >=1 arrival',len(first),'person arrival events',len(allarr),'(expected 2*nz*ndays=%d, minus those who never arrive)'%(2*nz*ndays))
print('first-arrival hour per zone: mean %.2f median %.2f  q10 %.2f q25 %.2f q75 %.2f q90 %.2f'%(first.mean(),np.median(first),*np.quantile(first,[.1,.25,.75,.9])))
print('all arrivals hour: mean %.2f median %.2f q10 %.2f q90 %.2f'%(allarr.mean(),np.median(allarr),*np.quantile(allarr,[.1,.9])))
h,_=np.histogram(first,bins=np.arange(6,14)); print('first arrival hist 6..13h:',h, ' (counts per hour)')
# per-zone distribution (zone means)
zm=[]; 
for z in range(nz):
    fz=[]
    for dd in sorted(set(ts[wk].normalize())):
        md=(ts.normalize()==dd); idx=np.where(arr[md,z])[0]
        if len(idx): fz.append(hour[md][idx[0]])
    zm.append(np.mean(fz))
zm=np.array(zm); print('per-zone mean first-arrival hour: min %.2f max %.2f std %.3f'%(zm.min(),zm.max(),zm.std()))
# time zone fully empty all window per day
# Loss split
loss=d['loss']; comfort=d['comfort']; energy=d['energy']; carbon=d['carbon']
L=loss.sum()
print('loss mean %.6f comfort %.6f energy %.6f carbon %.6f'%(loss.mean(),comfort.mean(),energy.mean(),carbon.mean()))
print('shares: comfort %.1f%% energy %.1f%% carbon %.1f%%'%(100*comfort.sum()/L,100*energy.sum()/L,100*carbon.sum()/L))
# loss shares: weekday window, building empty
bt=tot
print('loss share while whole building empty (all hrs): %.1f%%  ; weekday 6-19 & empty: %.1f%%'%(100*loss[bt==0].sum()/L,100*loss[m&(bt==0)].sum()/L))
print('loss share hours 4-7: %.1f%%  8-18: %.1f%%'%(100*loss[(np.floor(hour)>=4)&(np.floor(hour)<8)].sum()/L,100*loss[(np.floor(hour)>=8)&(np.floor(hour)<19)].sum()/L))
# gas attributable to empty zones (policy's predicted Q per zone)
Q=d['QG'][:,:nz]; G=d['QG'][:,nz:]
fut=r>24
print('weekday: share of predicted reheat Q going to zones that are empty-now&next2h: %.1f%%  ; empty now only: %.1f%%'%(100*Q[wk][fut[wk]].sum()/Q[wk].sum(),100*Q[wk][(occ[wk]<=1e-9)].sum()/Q[wk].sum()))
mm=wk&win
print('weekday 6-19: share Q to zones empty now&next2h: %.1f%%  empty-now: %.1f%%  of total Q (all hours) %.1f%%'%(100*Q[mm][fut[mm]].sum()/Q.sum(),100*Q[mm][(occ[mm]<=1e-9)].sum()/Q.sum(),100*Q[mm].sum()/Q.sum()))
print('mean burner kW',d['burner'].mean()/1e3)
