import json, os, numpy as np
O='./w7_out/'
def L(p):
    for d in (O, './w2_out/'):
        f=f'{d}res_{p}.json'
        if os.path.exists(f): return json.load(open(f))
cells=[('tr1','mspcold'),('tr1','msphot'),('tr1','marine'),('0502','mspcold'),('0502','msphot'),('0502','marine'),
       ('tr1','fb'),('tr1','ph'),('0502','fb'),('0502','ph')]
out=[]
hdr='cell        steps | v6 loss  comf    en      carb   inband | pid loss comf   en     carb  inband | ratio  comf_share_v6 | mon0700 inband v6/pid | valve_sat damp_sat'
out.append(hdr)
for b,c in cells:
    tag=f'{b}_{c}'
    a=L(tag+'_v6'); p=L(tag+'_pid_water')
    if not a or not p: out.append(f'{tag}: missing'); continue
    k=str(max(int(x) for x in a['cp'])); s=a['cp'][k]; q=p['cp'][k]
    cs=s['occ_comfort_share']; cshare=s['comfort']/s['loss']
    out.append(f"{tag:11s} {s['steps']:5d} | {s['loss']:.5f} {s['comfort']:.5f} {s['energy']:.5f} {s['carbon']:.5f} {1-s['out_band']:.3f} | {q['loss']:.5f} {q['comfort']:.5f} {q['energy']:.5f} {q['carbon']:.5f} {1-q['out_band']:.3f} | {s['loss']/q['loss']:.3f} {cshare:.3f} | {a.get('mon0700',{}).get('frac_in_band',float('nan')):.2f}/{p.get('mon0700',{}).get('frac_in_band',float('nan')):.2f} | {s['valve_sat_occ']:.3f} {s['damper_sat_occ']:.3f}  inband>1K v6 {1-s['out_band_1']:.3f} below {s['below_frac']:.3f} above {s['above_frac']:.3f}")
txt='\n'.join(out); print(txt)
open(O+'w7_table.txt','w').write(txt)
