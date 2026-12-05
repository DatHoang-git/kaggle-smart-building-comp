import numpy as np, pandas as pd, sys
tag=sys.argv[1] if len(sys.argv)>1 else '2A'; PASS1=sys.argv[2] if len(sys.argv)>2 else 'fb_pass1.npz'
a=np.load('./o_out/'+PASS1); b=np.load('./o_out/fb_pass%s.npz'%tag)
print('occupancy identical in pass1/pass2:', np.array_equal(a['occ'],b['occ']), ' totocc equal', np.array_equal(a['totocc'],b['totocc']))
for k in ('loss','comfort','energy','carbon'):
    print('%-8s pass1 %.6f pass2 %.6f  delta %.6f (%.2f%% of pass1 loss)'%(k,a[k].mean(),b[k].mean(),b[k].mean()-a[k].mean(),100*(b[k].mean()-a[k].mean())/a['loss'].mean()))
print('loss change %.2f%%'%(100*(b['loss'].mean()/a['loss'].mean()-1)))
print('gas $ %.1f -> %.1f (%.2f%%), elec $ %.1f -> %.1f'%(a['gas'].sum(),b['gas'].sum(),100*(b['gas'].sum()/a['gas'].sum()-1),a['elec'].sum(),b['elec'].sum()))
print('mean burner kW %.2f -> %.2f'%(a['burner'].mean()/1e3,b['burner'].mean()/1e3))
ts=pd.to_datetime(a['ts']); hr=ts.hour.values; wk=ts.dayofweek.values>=5
print('hour: loss1 share | d(loss) | d(comfort) d(energy+carbon)  [in units of pass1 total loss %]')
L=a['loss'].sum()
for h in range(24):
    m=(hr==h)
    print('%2d  %5.1f  %+6.2f  %+6.2f  %+6.2f'%(h,100*a['loss'][m].sum()/L,100*(b['loss'][m].sum()-a['loss'][m].sum())/L,100*(b['comfort'][m].sum()-a['comfort'][m].sum())/L,100*((b['energy']+b['carbon'])[m].sum()-(a['energy']+a['carbon'])[m].sum())/L))
# mean zone temp in occupied zones vs comfort low bound (294.0?)
occ=a['occ']; Tz1=a['Tz']; Tz2=b['Tz']
oc=occ>1e-9
print('mean Tz when occupied: pass1 %.3f pass2 %.3f ; Tz when empty (weekday 6-19): %.3f -> %.3f'%(Tz1[oc].mean(),Tz2[oc].mean(),Tz1[(~oc)&(hr>=6)[:,None]&(hr<19)[:,None]&(~wk)[:,None]].mean(),Tz2[(~oc)&(hr>=6)[:,None]&(hr<19)[:,None]&(~wk)[:,None]].mean()))
# fraction of occupied zone-steps below 294 by >0.5K, >1K
for nm,Tz in (('pass1',Tz1),('pass2',Tz2)):
    d=294.0-Tz[oc]; print(nm,'occupied zone-steps: frac >0.1K below 294: %.4f  >0.5K: %.4f  >2K: %.4f ; person-weighted mean shortfall %.4f K'%((d>.1).mean(),(d>.5).mean(),(d>2).mean(),(np.maximum(d,0)*occ[oc]).sum()/occ[oc].sum()))
