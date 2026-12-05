import json, os, glob
D = './w2_out'
rows = []
def load(tag, p):
    f = f'{D}/res_{tag}_{p}.json'
    return json.load(open(f)) if os.path.exists(f) else None
tags = ['0502_fb','0502_ph','0504_fb','0504_ph','0507_fb','0507_ph','0500_fb','0500_ph','tr1_fb','tr1_ph','tr7_fb','tr7_ph','tr5_fb','tr5_ph']
out = []
P = lambda *a: out.append(' '.join(str(x) for x in a))
for k in ['1008', 'final']:
    P(f'=== checkpoint {k} ===')
    P('tag      nz nAHU areaT zmed zmax steps | v6 loss  comf   en     carb | pid loss comf   en    carb | ratio  r_comf r_en  r_carb | outband v6/pid | outband>1K v6/pid | mon0700 inband v6/pid')
    for t in tags:
        a, b = load(t, 'v6'), load(t, 'pid_water')
        if not a or not b: continue
        ka = '1008' if k == '1008' else sorted(a['cp'], key=int)[-1]
        if ka not in a['cp'] or ka not in b['cp']: continue
        x, y = a['cp'][ka], b['cp'][ka]
        m = lambda r: f"{r['mon0700']['frac_in_band']:.2f}" if 'mon0700' in r else 'na'
        P(f"{t:8s} {a['nz']:3d} {a['nahu']:3d} {a['area_total']:6.0f} {a['area_med']:4.0f} {a['area_max']:5.0f} {x['steps']:5d} | {x['loss']:.5f} {x['comfort']:.5f} {x['energy']:.5f} {x['carbon']:.5f} | {y['loss']:.5f} {y['comfort']:.5f} {y['energy']:.5f} {y['carbon']:.5f} | {x['loss']/y['loss']:.3f} {x['comfort']/max(y['comfort'],1e-9):.3f} {x['energy']/y['energy']:.3f} {x['carbon']/y['carbon']:.3f} | {x['out_band']:.3f}/{y['out_band']:.3f} | {x['out_band_1']:.3f}/{y['out_band_1']:.3f} | {m(a)}/{m(b)}")
    if k == '1008': P()
P('\n=== v6 diagnostics (final checkpoint) ===')
for t in tags:
    a = load(t, 'v6')
    if not a: continue
    ka = sorted(a['cp'], key=int)[-1]; x = a['cp'][ka]
    r = a.get('rls', {})
    P(f"{t:8s} comfort_share_of_loss={x['comfort']/x['loss']:.2f} energy_share={x['energy']/x['loss']:.2f} carbon_share={x['carbon']/x['loss']:.2f} below={x['below_frac']:.3f} above={x['above_frac']:.3f} valve_sat={x['valve_sat_occ']:.4f} damper_sat={x['damper_sat_occ']:.4f} zones_inband<5%={a['zone_inband_frac']['n_below_5pct']} <25%={a['zone_inband_frac']['n_below_25pct']} outband big/small third={a['outband_big_third']:.3f}/{a['outband_small_third']:.3f} corr(log area,inband)={a['corr_logarea_inband']}")
    P(f"          RLS gain ratio min/med/max={r.get('gain_ratio_min',0):.2f}/{r.get('gain_ratio_med',0):.2f}/{r.get('gain_ratio_max',0):.2f} at_low={r.get('gain_at_lower')} at_high={r.get('gain_at_upper')} coef_low_hits={r.get('coef_hits_low')} coef_high_hits={r.get('coef_hits_high')} err_med={r.get('err_med',0):.3f} err_max={r.get('err_max',0):.3f} bias@5={r.get('bias_at_5')} arx={r.get('arx')}")
    if a['zones_lt25pct']: P('          zones <25% in band:', [(z['name'], round(z['area']), round(z['inband'],2)) for z in a['zones_lt25pct']][:8])
s = '\n'.join(out); print(s); open(f'{D}/summary.txt', 'w').write(s + '\n')
