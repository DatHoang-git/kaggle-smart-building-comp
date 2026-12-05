import sys, numpy as np
PFX='f'
PFX = 'f'
from w4_an import *
base = load('w4_out/'+PFX+'_v6.npz'); ref = base['ref']; sb = summ(base)
bad = ['VAV_6','VAV_40','VAV_15','VAV_7','VAV_46','VAV_22','VAV_38','VAV_32']
bi = [ref.index(z) for z in bad]
cap2 = [ref.index(z) for z in ['VAV_6','VAV_40']]
days = base['ts'].dayofweek
def dayavg(d, k, dw):
    s = days == dw; return d[k][s].mean()
rows = []
for tag in sys.argv[1:]:
    d = load(f'w4_out/{PFX}_{tag}.npz'); s = summ(d); zi = s['zone_inband']
    r = dict(tag=tag, loss=s['loss'], comf=s['comfort'], en=s['energy'], carb=s['carbon'], inb=s['inband_occ'], tue=s['tue0700'], mon=s['mon0700'],
             worst8=zi[bi].mean(), w2=zi[cap2].mean(), n25=int((zi < .25).sum()))
    r['dl_day'] = [dayavg(d,'loss',k)-dayavg(base,'loss',k) for k in (1,2,3)]
    r['dc_day'] = [dayavg(d,'comfort',k)-dayavg(base,'comfort',k) for k in (1,2,3)]
    rows.append(r)
b = rows[0]
print('%-8s %8s %8s %8s %8s | %6s %6s %6s | %6s %6s %3s'%('run','loss','comfort','energy','carbon','inband','tue07','mon07','worst8','VAV6/40','n25'))
for r in rows:
    print('%-8s %8.5f %8.5f %8.5f %8.5f | %6.3f %6.3f %6.3f | %6.3f %6.3f %3d'%(r['tag'],r['loss'],r['comf'],r['en'],r['carb'],r['inb'],r['tue'],r['mon'],r['worst8'],r['w2'],r['n25']))
print('\npaired difference vs v6 (abs, %rel):')
for r in rows[1:]:
    print('%-8s dloss %+.5f (%+.2f%%) dcomf %+.5f (%+.1f%%) den %+.5f (%+.1f%%) dcarb %+.5f (%+.1f%%) | d_inband %+.3f d_worst8 %+.3f | per-day dloss Tue/Wed/Thu %s'%(
        r['tag'], r['loss']-b['loss'], 100*(r['loss']/b['loss']-1), r['comf']-b['comf'], 100*(r['comf']/b['comf']-1), r['en']-b['en'], 100*(r['en']/b['en']-1),
        r['carb']-b['carb'], 100*(r['carb']/b['carb']-1), r['inb']-b['inb'], r['worst8']-b['worst8'], np.round(r['dl_day'],4)))
