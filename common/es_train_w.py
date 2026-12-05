"""Elitist evolution strategy for the residual layer, trained on chosen windows, validated on 30 days.

Scenario specs may carry a start date, e.g. building_train_1/fairbanks_1@2023-01-04, so training can use
representative cold weekdays instead of the first (holiday) days of the month.

Each generation: sample theta_c +/- sigma*eps around the best-ever centre theta_c, also try one
gradient step from theta_c; the new centre is the best of {centre, best sample, gradient point}.
So the centre's fitness never gets worse. sigma shrinks 20% after a generation with no gain.
At the end the best-ever theta and v6 are run for 8640 steps on train and held-out scenarios.
"""
import argparse, json, os, re, sys, tempfile, time
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_EV = {}


def _split(spec):
    """'building/weather@2023-01-04' -> ('building/weather', '2023-01-04'); no '@' -> default start."""
    sc, _, start = spec.partition('@')
    return sc, start


def _gin(d, start):
    """Path of the scenario config, with the simulation start moved to `start` 06:00 (weather csv covers the year)."""
    if not start:
        return d / 'config.gin'
    txt = (d / 'config.gin').read_text()
    new = re.sub(r"start_timestamp = '[^']*'", f"start_timestamp = '{start} 06:00'", txt, count=1)
    assert new != txt, 'start_timestamp line not found'
    p = Path(tempfile.gettempdir()) / f"gin_{d.parent.name}_{d.name}_{start}_{os.getpid()}.gin"
    p.write_text(new)
    return p


def episode(job):
    root, spec, theta, steps = job
    scenario, start = _split(spec)
    import run_sweep as rs
    from residual import ResidualPolicy
    if root not in _EV:
        _EV[root] = rs._load_evaluate(root)
    ev = _EV[root]
    d = rs.find_scenario_dir(root, scenario)
    env = ev.load_hybrid_environment(_gin(d, start))
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    pol = ResidualPolicy(meta, env.action_spec(), theta=theta)
    tr.reset(); obs = tr.last_obs
    for _ in range(steps):
        act = ev.validate_action(pol.get_action(obs), env.action_spec())
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break
    return float(-np.mean(tr.rewards))


def fit(pool, root, scen, thetas, steps, base):
    jobs = [(root, s, th, steps) for th in thetas for s in scen]
    L = np.array(list(pool.map(episode, jobs))).reshape(len(thetas), len(scen))
    return (L / base[None, :]).mean(axis=1), L


def main():
    from residual import N_PARAMS, theta0
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--out', default='es_out')
    ap.add_argument('--scenarios', default='building_train_1/fairbanks_1')
    ap.add_argument('--validate', default='')
    ap.add_argument('--steps', type=int, default=864); ap.add_argument('--vsteps', type=int, default=8640)
    ap.add_argument('--pop', type=int, default=8); ap.add_argument('--sigma', type=float, default=.1)
    ap.add_argument('--lr', type=float, default=.5); ap.add_argument('--gens', type=int, default=12)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scen = a.scenarios.split(',')
    pool = ProcessPoolExecutor(a.workers)
    base = np.maximum(np.array(list(pool.map(episode, [(a.root, s, np.zeros(N_PARAMS), a.steps) for s in scen]))), 1e-6)
    print('v6 baseline losses:', dict(zip(scen, base.round(6).tolist())), flush=True)
    centre, f_c, sigma = theta0(a.seed), 1.0, a.sigma
    rng = np.random.RandomState(a.seed)
    mask = np.ones(N_PARAMS); mask[:7 * 8] = 0.
    n_act = float(mask.sum())
    rank = lambda x: np.argsort(np.argsort(x)) / (len(x) - 1) - .5
    # theta0 has a zero output layer, i.e. it IS v6 (fitness 1.0 by construction)
    for g in range(a.gens):
        t0 = time.time()
        eps = rng.randn(a.pop, N_PARAMS) * mask
        cand = np.concatenate([centre + sigma * eps, centre - sigma * eps])
        f, _ = fit(pool, a.root, scen, cand, a.steps, base)
        r = rank(f)
        grad = ((r[:a.pop] - r[a.pop:])[:, None] * eps).sum(0) / (2 * a.pop * sigma)
        gpt = centre - a.lr * sigma * np.sqrt(n_act) * grad / (np.linalg.norm(grad) + 1e-12)
        fg, _ = fit(pool, a.root, scen, gpt[None], a.steps, base)
        pool_f = np.r_[f, fg[0]]; pool_t = np.concatenate([cand, gpt[None]])
        b = int(np.argmin(pool_f))
        improved = pool_f[b] < f_c - 1e-9
        if improved:
            centre, f_c = pool_t[b].copy(), float(pool_f[b])
        else:
            sigma *= .8
        print(f"gen {g:3d}  centre={f_c:.5f}  best_sample={f.min():.5f}  grad_point={fg[0]:.5f}  mean={f.mean():.5f}  "
              f"sigma={sigma:.3f}  {'IMPROVED' if improved else 'no gain'}  ({round(time.time() - t0)}s)", flush=True)
        json.dump(dict(theta=centre.tolist(), fitness=f_c, gen=g, sigma=sigma), open(os.path.join(a.out, 'best.json'), 'w'))
    print('BEST_THETA_JSON=' + json.dumps([round(x, 5) for x in centre.tolist()]), flush=True)
    vs = [s for s in (a.scenarios + ',' + a.validate).split(',') if s]
    vs = list(dict.fromkeys(vs))
    print(f'validation, {a.vsteps} steps, scenarios {vs}', flush=True)
    jobs = [(a.root, s, th, a.vsteps) for s in vs for th in (np.zeros(N_PARAMS), centre)]
    res = list(pool.map(episode, jobs))
    print('\nscenario                          v6        learned    change%   (negative = better)')
    tot = []
    for i, s in enumerate(vs):
        v6, ln = res[2 * i], res[2 * i + 1]
        v6 = max(v6, 1e-12); tot.append(100 * (ln / v6 - 1))
        print(f'{s:30s} {v6:.6f}  {ln:.6f}  {100 * (ln / v6 - 1):+.2f}%')
    print(f'mean change {np.mean(tot):+.2f}%')


if __name__ == '__main__':
    main()
