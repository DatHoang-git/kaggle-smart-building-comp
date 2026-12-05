"""w5: hold-out validation run. usage: python w5_run.py <scenario_dir> <variant> <steps> <out.json>
variant: v0 | zs (ZonePolicy zs_mass=10,zs_max=6) | kw350 (KnobPolicy water_target=350) | zs350 (ZonePolicy + water_target=350)"""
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
if variant == 'v0':
    pol = KnobPolicy(meta, env.action_spec())
elif variant == 'kw350':
    pol = KnobPolicy(meta, env.action_spec(), water_target=350.)
elif variant == 'zs':
    from w4_policy import ZonePolicy
    pol = ZonePolicy(meta, env.action_spec(), zs_mass=10., zs_max=6.)
elif variant == 'zs350':
    from w4_policy import ZonePolicy
    pol = ZonePolicy(meta, env.action_spec(), zs_mass=10., zs_max=6., water_target=350.)
else:
    raise SystemExit('bad variant')
tr.reset(); obs = tr.last_obs
for _ in range(steps):
    act = ev.validate_action(pol.get_action(obs), env.action_spec())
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
occ = g('total_occupancy')
ts = list(tr.timestamps)
Z = np.asarray(tr.zone_temps)
dow = np.array([t.dayofweek for t in ts]); hr = np.array([t.hour + t.minute / 60 for t in ts])
sh, eh = float(meta['morning_start_hour']), float(meta['evening_start_hour'])
lo_b, hi_b = meta['comfort_temp_window']
m = (dow < 5) & (hr >= sh) & (hr < eh) & (occ > 0)
z = Z[m]
inband = float(np.mean((z >= lo_b) & (z <= hi_b))) if z.size else None
res = dict(scenario=str(d), variant=variant, steps=int(n), loss=float(loss.mean()), comfort=float(comfort.mean()),
           energy=float(energy.mean()), carbon=float(carbon.mean()), mean_abs_reward=float(np.abs(-loss).mean()),
           inband_occ=inband, n_occ_steps=int(m.sum()), first_ts=str(ts[0]), last_ts=str(ts[-1]),
           weights=[wp, we, wc], nz=int(Z.shape[1]), secs=round(time.time() - t0))
Path(outp).write_text(json.dumps(res))
print(d.parent.name + '/' + d.name, variant, 'n', n, 'loss', round(res['loss'], 5), 'comf', round(res['comfort'], 5),
      'en', round(res['energy'], 5), 'carb', round(res['carbon'], 5), 'inband', None if inband is None else round(inband, 3), 'secs', res['secs'], flush=True)
