import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
import o_e0 as e0
tr=e0.load('./v19_out/s0_fb_default.pkl')
rows=e0.analyse(tr,'default')
d=np.load('./o_out/fb_pass1.npz'); occ=d['occ'][:len(rows)]
# sanity: loss equality with the pickle run's first 864 steps
print('pass1 first-864 mean loss %.6f vs s0_fb_default res'%d['loss'][:864].mean())
import pickle; print(pickle.load(open('./v19_out/s0_fb_default.pkl','rb'))['res']['loss'])
AIR=1207.2
n=len(rows)
coil=np.array([r['coil'] for r in rows]); burner=np.array([r['burner'] for r in rows]); loss=np.array([r['loss'] for r in rows])
Qp=np.array([r['Q'] for r in rows]); F0=np.array([r['F0'] for r in rows]); F1=np.array([r['F1'] for r in rows]); Qz=np.array([r['Qz'] for r in rows])
vent=np.array([r['vent'] for r in rows])
ts=[r['ts'] for r in rows]; wk=np.array([t.dayofweek>=5 for t in ts]); hr=np.array([t.hour for t in ts])
tot=occ.sum(1); emp=occ<=1e-9
def line(nm,m3):   # m3 boolean (n,nz) zone-step mask: ratio of predicted reheat to floor over those zone-steps
    q=Qp[m3].sum(); f0=F0[m3].sum(); f1=F1[m3].sum()
    return f'{nm:48s} zone-steps {m3.sum():6d}  reheat_kW(mean over all steps) {q/n/1e3:6.1f}  F1_kW {f1/n/1e3:6.1f}  reheat/F0 {q/max(f0,1):.3f} reheat/F1 {q/max(f1,1):.3f}'
day=(~wk)[:,None]&np.ones_like(emp)
print(line('ALL zone-steps',np.ones_like(emp)))
print(line('zone occupied (reward interval)',~emp))
print(line('zone EMPTY',emp))
print(line('zone empty & weekday',emp&day))
win=((hr>=6)&(hr<19)&(~wk))[:,None]&np.ones_like(emp)
print(line('weekday 6-19: occupied zones',(~emp)&win))
print(line('weekday 6-19: empty zones',emp&win))
print(line('outside weekday 6-19 (night/weekend)',~win))
# building level
b=(tot>0)
print('building occupied steps: coil kW %.1f  F1 %.1f ratio %.3f | building empty steps (weekday 6-19): n=%d'%(coil[b].mean()/1e3,F1[b].sum(1).mean()/1e3,coil[b].sum()/F1[b].sum(),((tot==0)&win[:,0]).sum()))
print('building empty & in-window(6-19 weekday): coil kW %.1f'%(coil[(tot==0)&win[:,0]].mean()/1e3 if ((tot==0)&win[:,0]).any() else 0))
print('hour: coil_kW  F0  F1 coil/F0 coil/F1 | frac zones empty | reheat kW to empty zones | burner/(F1+loss)')
for h in range(24):
    m=(hr==h)&(~wk)
    if m.sum()==0: continue
    print('%2d  %6.1f %6.1f %6.1f  %.3f %.3f | %.2f | %6.1f | %.3f'%(h,coil[m].mean()/1e3,F0[m].sum(1).mean()/1e3,F1[m].sum(1).mean()/1e3,coil[m].sum()/max(F0[m].sum(),1),coil[m].sum()/max(F1[m].sum(),1),emp[m].mean(),(Qp[m]*emp[m]).sum(1).mean()/1e3,burner[m].sum()/max(F1[m].sum()+loss[m].sum(),1)))
