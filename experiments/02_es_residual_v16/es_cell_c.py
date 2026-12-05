# ES C: Fairbanks + Atlanta, sigma 0.1, buoc cap nhat lon (lr 0.5), seed 2. Input: First_Test + cuoc thi.
# Chay duoc nhieu lan: tu tiep tuc tu /kaggle/working/es_out/state.json (neu session con).
import os, shutil, subprocess, sys
from pathlib import Path

SCENARIOS = "building_train_1/fairbanks_1,building_train_8/atlanta_1"
STEPS = 864          # 3 ngay dau moi kich ban (nhanh de tim kiem; se kiem lai 30 ngay sau)
POP, SIGMA, LR, GENS = 8, 0.1, 0.5, 12
SEED = 2
WORKERS = os.cpu_count() or 2
OUT = "/kaggle/working/es_out"

ROOT = next(str(p) for p in (Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                             Path("/kaggle/input/neurips-2026-smart-buildings")) if (p / "smart_buildings").is_dir())
SRC_DIR = next(Path(p) for p, d, f in os.walk("/kaggle/input") if "run_sweep.py" in f and "sb_knobs.py" in f)
for f in ("causal_base.py", "sb_knobs.py", "run_sweep.py"):
    shutil.copy(SRC_DIR / f, f)

RESIDUAL_PY = r'''"""Learned residual layer on top of the Causal Adaptive v6 controller (MIT).

a = clip(a_v6 + alpha * f_theta(s)) on three continuous action groups of the AHUs:
supply-air-temperature setpoint, supply static pressure, and the hot-water setpoint.
f_theta is a tiny MLP (7 -> 8 -> 3). theta = 0 (W2 = 0) reproduces v6 bit for bit.
Only the 91 numbers in theta are learned (evolution strategies, see es_train.py).
"""
import numpy as np

try:
    from sb_knobs import KnobPolicy as _Knob
except ImportError:  # inlined by the submission builder
    pass

N_IN, N_HID, N_OUT = 7, 8, 3
N_PARAMS = N_IN * N_HID + N_HID + N_HID * N_OUT + N_OUT
ALPHA = np.array([.15, .15, .0])           # max shift in normalised action units: SAT, pressure, water (water off: billing seam B1)


def theta0(seed=0):
    """Fixed random first layer, zero output layer: the layer starts as the identity on v6."""
    rng = np.random.RandomState(seed)
    th = np.zeros(N_PARAMS)
    th[:N_IN * N_HID] = rng.randn(N_IN * N_HID) / np.sqrt(N_IN)
    return th


def unpack(th):
    th = np.asarray(th, float)
    i = N_IN * N_HID
    W1 = th[:i].reshape(N_IN, N_HID); b1 = th[i:i + N_HID]; i += N_HID
    W2 = th[i:i + N_HID * N_OUT].reshape(N_HID, N_OUT); b2 = th[i + N_HID * N_OUT:]
    return W1, b1, W2, b2


class ResidualPolicy(_Knob):
    def __init__(self, building_meta_data, action_spec, theta=None, **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.res_theta = np.zeros(N_PARAMS) if theta is None else np.asarray(theta, float)
        self._net = unpack(self.res_theta)
        self._band = (0., 0.)
        self._hod = 0.
        self.last_out = np.zeros(N_OUT)

    def _targets(self, obs, t):
        lo, hi, mode = super()._targets(obs, t)
        self._band = (float(np.mean(t - lo)), float(np.mean(hi - t)))
        return lo, hi, mode

    def _res_features(self, obs):
        ang = np.arctan2(obs[self.idx['hod_sin_000']], obs[self.idx['hod_cos_000']])
        oat = np.mean([self._read(obs, i, 'outside_air_temperature_sensor', 290.) for i in self.out_obs])
        age = min(self.step - self.last_heat, 864) / 864.
        heating = 1. if self.history and np.max(self.history[-1]['Q']) > 10 else 0.
        return np.array([np.sin(ang), np.cos(ang), (oat - 283.) / 15.,
                         np.clip(self._band[0] / 3., -2, 2), np.clip(self._band[1] / 3., -2, 2),
                         age, heating])

    def get_action(self, obs):
        obs_a = np.asarray(obs, float)
        action = super().get_action(obs)
        if not np.any(self.res_theta):
            return action
        W1, b1, W2, b2 = self._net
        x = self._res_features(obs_a)
        out = np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2) * ALPHA
        self.last_out = out
        c = action['continuous_action'].copy()
        run = [k for k in range(len(self.ahus)) if c[self.pressure[k]] > -.999]
        for k in run:
            c[self.sat[k]] += out[0]
            c[self.pressure[k]] += out[1]
        if self.water and run:
            c[self.water[0]] += out[2]
        action['continuous_action'] = np.clip(c, -1., 1.).astype(np.float32)
        return action
'''
ES_PY = r'''"""Evolution-strategies training of the residual layer against the real simulator.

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
'''
Path("residual.py").write_text(RESIDUAL_PY)
Path("es_train.py").write_text(ES_PY)

p = subprocess.Popen([sys.executable, "-u", "es_train.py", "--root", ROOT, "--out", OUT, "--scenarios", SCENARIOS,
                      "--steps", str(STEPS), "--pop", str(POP), "--sigma", str(SIGMA), "--lr", str(LR),
                      "--gens", str(GENS), "--workers", str(WORKERS), "--seed", str(SEED)],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
p.wait()
