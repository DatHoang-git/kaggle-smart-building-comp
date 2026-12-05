"""Run a TouPolicy config on a scenario for N steps; print loss and comfort/energy/carbon split.  usage: tou_eval.py scen steps k=v ..."""
import os, sys, json
sys.path.insert(0, '.')
import numpy as np
import run_sweep as rs
from sb_tou import TouPolicy
from sb_knobs import KnobPolicy

ROOT = '/kaggle/input/competitions/neurips-2026-smart-buildings'

def run(scen, steps, check_clock=False, cls=TouPolicy, **kw):
    ev = rs._load_evaluate(ROOT)
    d = rs.find_scenario_dir(ROOT, scen)
    env = ev.load_hybrid_environment(d / 'config.gin')
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    pol = cls(meta, env.action_spec(), **kw)
    tr.reset(); obs = tr.last_obs
    acts = []; clk = []
    for _ in range(steps):
        a = ev.validate_action(pol.get_action(obs), env.action_spec())
        acts.append(np.concatenate([a['continuous_action'], np.asarray(a['discrete_action'], float)]))
        clk.append((pol._hour if hasattr(pol, '_hour') else -1, pol._weekend if hasattr(pol, '_weekend') else None))
        obs, _, term, trunc, _ = tr.step(a)
        if term or trunc: break
    rc = tr.reward_components; n = len(rc)
    wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight); tot = wp+we+wc
    g = lambda k: np.array([float(r[k]) for r in rc])
    comfort = -g('normalized_productivity_regret')*wp/tot
    energy = g('normalized_energy_cost')*we/tot
    carbon = g('normalized_carbon_emission')*wc/tot
    loss = -g('agent_reward')
    ts = [r['timestamp'] for r in rc]
    res = dict(loss=loss.mean(), comfort=comfort.mean(), energy=energy.mean(), carbon=carbon.mean(), n=n)
    return res, np.array(acts), clk, ts

if __name__ == '__main__':
    scen, steps = sys.argv[1], int(sys.argv[2])
    kw = {k: float(v) if v not in ('True','False') else v=='True' for k, v in (a.split('=') for a in sys.argv[3:])}
    res, acts, clk, ts = run(scen, steps, **kw)
    print(json.dumps(dict(scen=scen, kw=kw, **{k: float(v) for k, v in res.items()})))
    # clock check
    bad = sum(1 for (h, we), t in zip(clk, ts) if h != t.hour or we != (t.dayofweek >= 5))
    print('clock mismatches vs reward timestamp:', bad, 'of', len(ts), ' first ts', ts[0], clk[0])
