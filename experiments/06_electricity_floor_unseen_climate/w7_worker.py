"""w2: run one policy (v6 KnobPolicy default | pid_water) on one scenario dir, record metrics at checkpoints.
usage: python w2_worker.py <scenario_dir> <policy> <steps> <outjson>"""
import os, sys, time, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
import numpy as np
ROOT = '/tmp/sk_clone/starter-kit'
sys.path.insert(0, ROOT); sys.path.insert(0, '.')
scen_dir, polname, steps, outjson = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
from pathlib import Path
d = Path(scen_dir)
os.chdir(ROOT)
from smart_buildings import evaluate as ev
from sb_knobs import KnobPolicy
t0 = time.time()
env = ev.load_hybrid_environment(d / 'config.gin')
tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, d)
ref = KnobPolicy(meta, env.action_spec())   # always built: indices/areas for diagnostics (and the v6 policy itself)
if polname == 'v6':
    pol = ref
else:
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    pol = ev.initialize_policy(PIDWaterResetPolicy, meta, env.action_spec())
tr.reset(); obs = tr.last_obs
nz = ref.nz
valve_hist = []; damp_hist = []
for _ in range(steps):
    act = ev.validate_action(pol.get_action(obs), env.action_spec())
    c = act['continuous_action']
    valve_hist.append((c[ref.valve] + 1) / 2); damp_hist.append((c[ref.damp] + 1) / 2)
    obs, _, term, trunc, _ = tr.step(act)
    if term or trunc:
        break
rc = tr.reward_components; n = len(rc)
wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight)
tot = wp + we + wc
g = lambda k: np.array([float(r[k]) for r in rc])
comfort = -g('normalized_productivity_regret') * wp / tot
energy = g('normalized_energy_cost') * we / tot
carbon = g('normalized_carbon_emission') * wc / tot
loss = -g('agent_reward')
gas = g('natural_gas_energy_cost'); elec = g('electricity_energy_cost'); occ = g('total_occupancy')
ts = list(tr.timestamps)
Z = np.asarray(tr.zone_temps)           # (n, nz) K
V = np.asarray(valve_hist); D = np.asarray(damp_hist)
dow = np.array([t.dayofweek for t in ts]); hr = np.array([t.hour + t.minute / 60 for t in ts])
start_h, end_h = float(meta['morning_start_hour']), float(meta['evening_start_hour'])
lo_b, hi_b = meta['comfort_temp_window']
occ_mask = (dow < 5) & (hr >= start_h) & (hr < end_h)      # schedule-occupied steps (comfort mode)
names = list(tr.zone_ids)
def stats(k):
    m = occ_mask[:k]
    z = Z[:k][m]
    if z.size == 0:
        return {}
    below = lo_b - z; above = z - hi_b
    out = dict(
        steps=int(k), loss=float(loss[:k].mean()), comfort=float(comfort[:k].mean()), energy=float(energy[:k].mean()),
        carbon=float(carbon[:k].mean()), gas_usd=float(gas[:k].sum()), elec_usd=float(elec[:k].sum()),
        n_occ_steps=int(m.sum()),
        out_band=float(np.mean((below > 0) | (above > 0))), out_band_0p5=float(np.mean((below > .5) | (above > .5))),
        out_band_1=float(np.mean((below > 1) | (above > 1))),
        below_frac=float(np.mean(below > 0)), above_frac=float(np.mean(above > 0)),
        mean_abs_dev=float(np.mean(np.maximum(np.maximum(below, above), 0))),
        occ_comfort_share=float(comfort[:k][m].sum() / max(comfort[:k].sum(), 1e-12)),
        valve_sat_occ=float(np.mean(V[:k][m] >= .99)), damper_sat_occ=float(np.mean(D[:k][m] >= .99)),
        valve_sat_given_below=float(np.mean((V[:k][m] >= .99)[below > 0.5])) if np.any(below > .5) else None,
        mean_valve_occ=float(V[:k][m].mean()), mean_damper_occ=float(D[:k][m].mean()),
    )
    return out
res = dict(scenario=str(d), policy=polname, nz=nz, nahu=len(ref.ahus), area_total=float(ref.area.sum()),
           area_med=float(np.median(ref.area)), area_max=float(ref.area.max()), steps_run=n,
           weights=[wp, we, wc], secs=time.time() - t0)
res['cp'] = {str(k): stats(k) for k in sorted(set([min(1008, n), n]))}
# Monday 07:00 state (first Monday after start)
mi = [i for i, t in enumerate(ts) if t.dayofweek == 0 and t.hour == 7 and t.minute == 0]
if mi:
    z = Z[mi[0]]
    res['mon0700'] = dict(step=mi[0], frac_in_band=float(np.mean((z >= lo_b) & (z <= hi_b))), frac_below=float(np.mean(z < lo_b)),
                          frac_below_1K=float(np.mean(z < lo_b - 1)), frac_above=float(np.mean(z > hi_b)),
                          mean_dev_below=float(np.mean(np.maximum(lo_b - z, 0))), min_T=float(z.min()), max_T=float(z.max()))
# per-zone: occupied steps in band
zb = np.mean((Z[occ_mask] >= lo_b) & (Z[occ_mask] <= hi_b), axis=0)
res['zone_inband_frac'] = dict(p10=float(np.percentile(zb, 10)), median=float(np.median(zb)), min=float(zb.min()),
                               n_below_5pct=int((zb < .05).sum()), n_below_25pct=int((zb < .25).sum()))
bad = np.where(zb < .25)[0]
res['zones_lt25pct'] = [dict(name=names[i], area=float(ref.area[i]) if len(ref.area) > i else None, inband=float(zb[i])) for i in bad[:15]]
cor = np.corrcoef(np.log(ref.area), zb)[0, 1] if nz > 2 else None
res['corr_logarea_inband'] = None if cor is None or not np.isfinite(cor) else float(cor)
# split of daytime loss by area tertile (occupied steps): fraction of out-of-band by zone size
big = ref.area >= np.percentile(ref.area, 67); small = ref.area <= np.percentile(ref.area, 33)
ob = (Z[occ_mask] < lo_b) | (Z[occ_mask] > hi_b)
res['outband_big_third'] = float(ob[:, big].mean()); res['outband_small_third'] = float(ob[:, small].mean())
if polname == 'v6':
    th = pol.theta; pg = pol.prior_gain; ratio = th[:, 5] / pg
    res['rls'] = dict(arx=bool(getattr(pol, 'arx', False)), fit=bool(getattr(pol, 'fit', False)),
                      gain_ratio_min=float(ratio.min()), gain_ratio_med=float(np.median(ratio)), gain_ratio_max=float(ratio.max()),
                      gain_at_lower=int((ratio <= .26).sum() if getattr(pol, 'arx', False) else (ratio <= .501).sum()),
                      gain_at_upper=int((ratio >= 3.99).sum() if getattr(pol, 'arx', False) else (ratio >= 1.499).sum()),
                      err_med=float(np.median(pol.error)), err_max=float(pol.error.max()),
                      theta_med=np.median(th, axis=0).round(4).tolist(), theta_min=th.min(axis=0).round(4).tolist(), theta_max=th.max(axis=0).round(4).tolist(),
                      bias_absmax=float(np.abs(pol.bias).max()), bias_at_5=int((np.abs(pol.bias) >= 4.99).sum()))
    if getattr(pol, 'arx', False):
        lowb = np.array([-2., 0., 0., -4., 0.]); upb = np.array([2., 10., .99, 0., 2.])
    else:
        lowb = np.array([-2., 0., 0., 0., 0.]); upb = np.array([2., 5., 2., 2., 2.])
    res['rls']['coef_hits_low'] = [int((th[:, j] <= lowb[j] + 1e-6).sum()) for j in range(5)]
    res['rls']['coef_hits_high'] = [int((th[:, j] >= upb[j] - 1e-6).sum()) for j in range(5)]
json.dump(res, open(outjson, 'w'), indent=1)
np.savez_compressed(outjson.replace('.json', '.npz'), loss=loss.astype(np.float32), comfort=comfort.astype(np.float32),
                    energy=energy.astype(np.float32), carbon=carbon.astype(np.float32))
print(os.path.basename(outjson), 'n', n, 'loss', round(float(loss.mean()), 5), 'secs', round(time.time() - t0))
