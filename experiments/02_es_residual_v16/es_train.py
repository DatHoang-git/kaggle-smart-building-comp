"""Evolution-strategies training of the residual layer against the real simulator.

  python es_train.py --root R --out OUT --scenarios building_train_1/fairbanks_1,... --steps 864 \
      --pop 8 --sigma 0.1 --lr 0.05 --gens 20 --workers 4

Fitness of theta = mean over scenarios of loss(theta)/loss(v6). Antithetic sampling, rank shaping.
State (theta, history) is written to OUT/state.json after every generation, so a rerun resumes.
"""
import argparse, json, os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_EV = {}


def episode(job):
    root, scenario, theta, steps = job
    import run_sweep as rs
    from residual import ResidualPolicy
    if root not in _EV:
        _EV[root] = rs._load_evaluate(root)
    ev = _EV[root]
    d = rs.find_scenario_dir(root, scenario)
    env = ev.load_hybrid_environment(d / 'config.gin')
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


def fitness_all(pool, root, scen, thetas, steps, base):
    jobs = [(root, s, th, steps) for th in thetas for s in scen]
    res = list(pool.map(episode, jobs))
    L = np.array(res).reshape(len(thetas), len(scen))
    return (L / base[None, :]).mean(axis=1), L


def main():
    from residual import N_PARAMS, theta0
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--out', default='es_out')
    ap.add_argument('--scenarios', default='building_train_1/fairbanks_1')
    ap.add_argument('--steps', type=int, default=864); ap.add_argument('--pop', type=int, default=8)
    ap.add_argument('--sigma', type=float, default=.1); ap.add_argument('--lr', type=float, default=.05)
    ap.add_argument('--gens', type=int, default=20); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scen = a.scenarios.split(',')
    sp = os.path.join(a.out, 'state.json')
    pool = ProcessPoolExecutor(a.workers)
    th = theta0(a.seed)
    if os.path.exists(sp):
        st = json.load(open(sp)); th = np.array(st['theta']); hist = st['hist']; base = np.array(st['base'])
        print(f'resumed at gen {len(hist)}', flush=True)
    else:
        zero = np.zeros(N_PARAMS)
        base = np.array(list(pool.map(episode, [(a.root, s, zero, a.steps) for s in scen])))
        hist = []
        base = np.maximum(base, 1e-6)
        print('v6 baseline losses:', dict(zip(scen, base.round(6))), flush=True)
    rng = np.random.RandomState(a.seed + len(hist))
    # only the second layer and biases move at first (W1 stays the fixed random projection)
    mask = np.ones(N_PARAMS); mask[:7 * 8] = 0.
    for g in range(len(hist), a.gens):
        t0 = time.time()
        eps = rng.randn(a.pop, N_PARAMS) * mask
        cand = np.concatenate([th + a.sigma * eps, th - a.sigma * eps])
        f, L = fitness_all(pool, a.root, scen, np.concatenate([cand, th[None]]), a.steps, base)
        f_c, f_cur = f[:-1], f[-1]
        fp, fm = f_c[:a.pop], f_c[a.pop:]
        rank = lambda x: (np.argsort(np.argsort(x)) / (len(x) - 1) - .5)
        r = rank(f_c)                              # lower fitness is better -> negative rank is good
        grad = ((r[:a.pop] - r[a.pop:])[:, None] * eps).sum(0) / (2 * a.pop * a.sigma)
        th = th - a.lr * a.sigma * np.sqrt(np.sum(mask)) * grad / (np.linalg.norm(grad) + 1e-12)   # step = lr x (norm of one perturbation)
        best = int(np.argmin(f_c))
        if f_c[best] < f_cur:                      # greedy safeguard: keep the best sampled point if it beats the mean
            pass
        hist.append(dict(gen=g, cur=float(f_cur), best=float(f_c[best]), mean=float(f_c.mean()),
                         per=dict(zip(scen, (L[-1] / base).round(5).tolist())), sec=round(time.time() - t0)))
        print(f"gen {g:3d}  current={f_cur:.5f}  best_sample={f_c[best]:.5f}  mean={f_c.mean():.5f}  ({hist[-1]['sec']}s)", flush=True)
        best_th = cand[best] if f_c[best] < f_cur else th
        json.dump(dict(theta=th.tolist(), best_theta=best_th.tolist(), hist=hist, base=base.tolist()), open(sp, 'w'))
    print('done. theta in', sp)


if __name__ == '__main__':
    main()
