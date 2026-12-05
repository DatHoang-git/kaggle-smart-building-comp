# ES W (windows): train lop residual tren cac cua so NGAY LAM VIEC LANH (khong phai 3 ngay dau thang 1 co ngay nghi),
# giu theta tot nhat, cuoi cung tu kiem 30 ngay: thang 1 + THANG 2 (khoang thoi gian chua train) + toa nha giu lai.
# Input: First_Test + cuoc thi. Accelerator: None (CPU). Spec "toa/thoi_tiet@YYYY-MM-DD" = bat dau tu ngay do luc 06:00.
import os, shutil, subprocess, sys
from pathlib import Path

SCENARIOS = ",".join([
    "building_train_1/fairbanks_1@2023-01-04",     # T4-T6, dot lanh, loss ~0.07/ngay (gap 3x cua so cu)
    "building_train_1/fairbanks_1@2023-01-09",     # T2-T4, ngay xau nhat
    "building_train_8/atlanta_1@2023-01-10",
])
VALIDATE = ",".join([
    "building_train_1/fairbanks_1", "building_train_8/atlanta_1",                   # thang 1 day du
    "building_train_1/fairbanks_1@2023-02-01", "building_train_8/atlanta_1@2023-02-01",  # thang 2: thoi gian chua thay
    "building_train_4/fairbanks_4", "building_train_5/denver_3",                    # toa nha giu lai
])
STEPS = 864           # moi cua so train: 3 ngay
VSTEPS = 8640         # kiem cuoi: 30 ngay
POP, SIGMA, LR, GENS, SEED = 8, 0.15, 0.5, 10, 5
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
ES_PY = r'''"""Elitist evolution strategy for the residual layer, trained on chosen windows, validated on 30 days.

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
'''
Path("residual.py").write_text(RESIDUAL_PY)
Path("es_train.py").write_text(ES_PY)

p = subprocess.Popen([sys.executable, "-u", "es_train.py", "--root", ROOT, "--out", OUT, "--scenarios", SCENARIOS,
                      "--validate", VALIDATE, "--steps", str(STEPS), "--vsteps", str(VSTEPS), "--pop", str(POP),
                      "--sigma", str(SIGMA), "--lr", str(LR), "--gens", str(GENS), "--workers", str(WORKERS),
                      "--seed", str(SEED)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
p.wait()
