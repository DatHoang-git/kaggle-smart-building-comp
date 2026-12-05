
import os, sys, time, hashlib, gc
import numpy as np
sys.path.insert(0, os.environ["V20_SRC"])
_EV = {}


def _evaluate(root):
    if root not in _EV:
        os.chdir(root)            # cac file gin dung duong dan tuong doi theo goc du an
        sys.path.insert(0, root)
        from smart_buildings import evaluate as ev
        _EV[root] = ev
    return _EV[root]


def _scenario_dir(root, scenario):
    from pathlib import Path
    b, w = scenario.split("/")
    for sub in ("training_scenarios", "evaluation_scenarios"):
        d = Path(root) / "smart_buildings" / sub / b / w
        if (d / "config.gin").exists():
            return d
    raise FileNotFoundError(scenario)


def make_policy(kind, meta, spec, kw):
    if kind == "zone":
        from w4_policy import ZonePolicy as cls
    else:
        from sb_knobs import KnobPolicy as cls
    return cls(meta, spec, **kw)


def run_one(args):
    """Chay 1 (scenario, bien the) STEPS buoc; tra ve dict thong ke (hoac {'error':...})."""
    root, scenario, vname, kwargs, steps = args
    t0 = time.time()
    try:
        ev = _evaluate(root)
        kw = dict(kwargs)
        kind = kw.pop("_cls", "knob")
        d = _scenario_dir(root, scenario)
        env = ev.load_hybrid_environment(d / "config.gin")
        tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, d)
        pol = make_policy(kind, meta, env.action_spec(), kw)
        tr.reset(); obs = tr.last_obs
        sha = hashlib.sha256()
        for _ in range(steps):
            act = ev.validate_action(pol.get_action(obs), env.action_spec())
            sha.update(np.asarray(act["continuous_action"]).tobytes())
            sha.update(np.asarray(act["discrete_action"]).tobytes())
            obs, _, term, trunc, _ = tr.step(act)
            if term or trunc:
                break
        rc = tr.reward_components
        n = len(rc)
        wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight)
        tot = wp + we + wc
        g = lambda k: np.array([float(r[k]) for r in rc])
        comfort = -g("normalized_productivity_regret") * wp / tot
        energy = g("normalized_energy_cost") * we / tot
        carbon = g("normalized_carbon_emission") * wc / tot
        loss = -g("agent_reward")
        res = dict(scenario=scenario, variant=vname, steps=int(n), loss=float(loss.mean()),
                   comfort=float(comfort.mean()), energy=float(energy.mean()), carbon=float(carbon.mean()),
                   recon_err=float(np.abs(loss - (comfort + energy + carbon)).max()),
                   gas_usd=float(g("natural_gas_energy_cost").sum()), elec_usd=float(g("electricity_energy_cost").sum()),
                   start=str(rc[0]["timestamp"]) if n else "", action_sha256=sha.hexdigest(), secs=time.time() - t0)
        del tr, env, pol
        gc.collect()
        return res
    except Exception as e:
        import traceback
        return dict(scenario=scenario, variant=vname, error=repr(e), tb=traceback.format_exc()[-600:], secs=time.time() - t0)
