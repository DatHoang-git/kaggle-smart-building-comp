"""Clock diagnostic: policy obs-derived time vs simulator time.  usage: clk_diag.py scen steps out.csv"""
import sys, math
sys.path.insert(0, '.')
import numpy as np, pandas as pd
import run_sweep as rs
from sb_knobs import KnobPolicy
ROOT = '/kaggle/input/competitions/neurips-2026-smart-buildings'
scen, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ev = rs._load_evaluate(ROOT)
d = rs.find_scenario_dir(ROOT, scen)
env = ev.load_hybrid_environment(d / 'config.gin')
tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, d)
pol = KnobPolicy(meta, env.action_spec())
tr.reset(); obs = tr.last_obs
rows = []
for i in range(steps):
    o = np.asarray(obs, float)
    ix = pol.idx
    hs, hc, ds, dc = (o[ix[k]] for k in ('hod_sin_000','hod_cos_000','dow_sin_000','dow_cos_000'))
    hour = pol._clock(o)
    ang = math.atan2(ds, dc) % (2*math.pi)
    wd_round = int(round(ang*7/(2*math.pi))) % 7
    wd_floor = int(math.floor(ang*7/(2*math.pi))) % 7
    sim = env.current_simulation_timestamp
    loc = env.current_local_timestamp
    a = ev.validate_action(pol.get_action(obs), env.action_spec())
    obs, _, term, trunc, _ = tr.step(a)
    r = tr.reward_components[-1]
    rows.append(dict(i=i, hs=hs, hc=hc, ds=ds, dc=dc, pol_hour=hour, wd_round=wd_round, wd_floor=wd_floor, wd_ang=ang*7/(2*math.pi),
                     sim_pre=str(sim), loc_pre=str(loc), rts=r['timestamp'], tz=str(env.time_zone)))
    if term or trunc: break
df = pd.DataFrame(rows)
df['rts'] = pd.to_datetime(df['rts'])
df.to_pickle(out)
print(len(df), df.iloc[0].to_dict())
