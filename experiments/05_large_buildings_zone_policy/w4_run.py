"""w4: run one policy variant on a scenario for N steps, record per-step zone physics.
usage: python w4_run.py <scenario_dir> <variant> <steps> <outprefix>
variant: v6 | pid | kw:key=val,key=val | zs:key=val,...  (zs = w4_policy.ZonePolicy)"""
import os, sys, time, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
import numpy as np
ROOT = '/tmp/sk_clone/starter-kit'
sys.path.insert(0, ROOT); sys.path.insert(0, '.')
scen_dir, variant, steps, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), os.path.abspath(sys.argv[4])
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
def parse(s):
    out = {}
    for kv in s.split(','):
        if kv:
            k, v = kv.split('='); out[k] = float(v)
    return out
if variant == 'v6':
    pol = KnobPolicy(meta, env.action_spec())
elif variant == 'pid':
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    pol = ev.initialize_policy(PIDWaterResetPolicy, meta, env.action_spec())
elif variant.startswith('kw:'):
    pol = KnobPolicy(meta, env.action_spec(), **parse(variant[3:]))
elif variant.startswith('zs:'):
    from w4_policy import ZonePolicy
    pol = ZonePolicy(meta, env.action_spec(), **parse(variant[3:]))
ref = KnobPolicy(meta, env.action_spec()) if variant == 'pid' else pol
tr.reset(); obs = tr.last_obs
nz = ref.nz
vavs = [tr.vavs[z] for z in tr.zone_ids]
assert [z.replace('VAV_', '') for z in tr.zone_ids] == [z.replace('VAV_', '') for z in ref.zones] or True
names = list(tr.zone_ids)
order = [names.index(z) for z in ref.zones] if set(names) == set(ref.zones) else list(range(nz))
V = []; D = []; FL = []; DS = []; VS = []; Q = []; TW = []; OAT = []; SA = []; FR = []; DT = []
for _ in range(steps):
    act = ev.validate_action(pol.get_action(obs), env.action_spec())
    c = act['continuous_action']
    V.append((c[ref.valve] + 1) / 2); D.append((c[ref.damp] + 1) / 2)
    obs, _, term, trunc, _ = tr.step(act)
    log = tr.ahu_log[-1]
    sa_ahu = np.array(log['ahu_supply_temps'], float)
    zt = np.array([v.zone_air_temperature for v in vavs])
    tw = float(vavs[0].hot_water_system.supply_water_temperature_sensor)
    za = np.array(tr.zone_ahu_indices)
    q = np.array([v.compute_energy_applied_to_zone(zt[i], sa_ahu[za[i]], tw) for i, v in enumerate(vavs)])
    FL.append([v.flow_rate_demand for v in vavs]); DS.append([v.damper_setting for v in vavs]); VS.append([v.reheat_valve_setting for v in vavs])
    FR.append([v.supply_air_flow_ratio for v in vavs])
    Q.append(q); TW.append(tw); OAT.append(log['outside_air']); SA.append(sa_ahu)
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
occ = g('total_occupancy')
ts = [t.isoformat() for t in tr.timestamps]
Z = np.asarray(tr.zone_temps)
extra = {}
if hasattr(pol, 'theta'):
    extra = dict(theta=pol.theta, prior_gain=pol.prior_gain, area=pol.area, bias=pol.bias, err=pol.error)
if hasattr(pol, 'zs_log') and pol.zs_log:
    extra['zs_lead'] = np.array([l for _, l in pol.zs_log]); extra['zs_steps'] = np.array([k for k, _ in pol.zs_log])
np.savez_compressed(outp + '.npz', Z=Z, V=np.array(V), D=np.array(D), flow=np.array(FL), damper=np.array(DS), valve=np.array(VS),
                    flowratio=np.array(FR), q=np.array(Q), tw=np.array(TW), oat=np.array(OAT), sa=np.array(SA), loss=loss, comfort=comfort,
                    energy=energy, carbon=carbon, occ=occ, ts=np.array(ts), names=np.array(names), zone_ahu=np.array(tr.zone_ahu_indices),
                    ref_zones=np.array(ref.zones), area_ref=ref.area, **extra)
print(os.path.basename(outp), variant, 'n', n, 'loss', round(float(loss.mean()), 5), 'comf', round(float(comfort.mean()), 5),
      'en', round(float(energy.mean()), 5), 'carb', round(float(carbon.mean()), 5), 'secs', round(time.time() - t0), flush=True)
