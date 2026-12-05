# V14: do sai so mo hinh nhiet cua v6 (khong doi controller). Input: First_Test + cuoc thi. Chay CPU.
import os, shutil, subprocess, sys
from pathlib import Path

ROOT = next(str(p) for p in (Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                             Path("/kaggle/input/neurips-2026-smart-buildings")) if (p / "smart_buildings").is_dir())
SRC_DIR = next(Path(p) for p, d, f in os.walk("/kaggle/input") if "run_sweep.py" in f and "sb_knobs.py" in f)
for f in ("causal_base.py", "sb_knobs.py", "run_sweep.py"):
    shutil.copy(SRC_DIR / f, f)

PROBE_PY = r'''"""Where does v6's one-step thermal model go wrong?  (no change to the controller)

Runs v6 on one scenario and records, every step and every zone, the one-step forecast error
e = observed_next - predicted_next (the same quantity v6 uses for its own error reserve).
Prints: error by hour of day, by operating mode, by zone, and how much of the comfort penalty
falls where the model is wrong.  Also writes probe.npz for further analysis.

  python probe_error.py --root R --scenario building_train_1/fairbanks_1 --steps 8640 --out probe_out
"""
import argparse, os, sys
import numpy as np

HERE = os.getcwd()
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--scenario', default='building_train_1/fairbanks_1')
    ap.add_argument('--steps', type=int, default=8640)
    ap.add_argument('--out', default='probe_out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import run_sweep as rs
    from sb_knobs import KnobPolicy

    class Probe(KnobPolicy):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.e_signed = None; self.lo = None; self.hi = None; self.mode_now = False; self.occ = 1.
            self.tmeas = None

        def _update(self, t):
            self.e_signed = None
            if (not self.arx) and self.last_obs is not None and len(self.history) >= 2:
                h = self.history[-2]
                f = self._features(self.last_obs, h['oat'], h['mode'], h['slow'])
                g = self.theta[:, 5] / 1000
                pred = (self.last_obs + np.sum(self.theta[:, :5] * f, axis=1) + self.bias
                        + g * (h['G'] * h['sa'] + h['Q'])) / (1 + g * h['G'])
                self.e_signed = np.clip(t - pred, -2., 2.)
            super()._update(t)

        def _targets(self, obs, t):
            lo, hi, mode = super()._targets(obs, t)
            self.lo, self.hi, self.mode_now = lo.copy(), hi.copy(), bool(mode)
            self.soon = bool(obs[self.idx['comfort_mode_soon']] > .5)
            self.occ = float(obs[self.idx['num_occupants']]) if 'num_occupants' in self.idx else 1.
            return lo, hi, mode

    ev = rs._load_evaluate(a.root)
    d = rs.find_scenario_dir(a.root, a.scenario)
    env = ev.load_hybrid_environment(d / 'config.gin')
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    pol = Probe(meta, env.action_spec())
    tr.reset(); obs = tr.last_obs
    rec = dict(hour=[], e=[], short=[], mode=[], occ=[], loss=[], area=None)
    for _ in range(a.steps):
        act = ev.validate_action(pol.get_action(obs), env.action_spec())
        hour = pol._clock(np.asarray(obs, float))
        t = pol.current_measured
        short = np.maximum(pol.lo - t, 0) + np.maximum(t - pol.hi, 0)       # shortfall vs the live band, K
        # mode code: 0 standby/night, 1 pre-warm ('soon'), 2 occupied hours, 3 occupied hours but building empty
        code = 2 if pol.mode_now else (1 if pol.soon else 0)
        if code == 2 and pol.occ == 0:
            code = 3
        rec['hour'].append(hour); rec['mode'].append(code); rec['occ'].append(pol.occ)
        rec['e'].append(pol.e_signed if pol.e_signed is not None else np.full(pol.nz, np.nan))
        rec['short'].append(short)
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break
    rec['loss'] = -np.asarray(tr.rewards, float)
    n = min(len(rec['loss']), len(rec['hour']))
    hour = np.asarray(rec['hour'][:n]); E = np.asarray(rec['e'][:n]); S = np.asarray(rec['short'][:n])
    mode = np.asarray(rec['mode'][:n]); loss = rec['loss'][:n]
    area = pol.area
    np.savez(os.path.join(a.out, 'probe.npz'), hour=hour, E=E, S=S, mode=mode, loss=loss, area=area)
    H = np.floor(hour).astype(int) % 24
    tot = loss.sum()
    print(f'\nscenario {a.scenario}  steps {n}  mean loss {loss.mean():.6f}')
    print('\nhour  share_of_loss%  mean|e|(K)  signed_e(K)  mean_shortfall(K)  share_of_shortfall%')
    ssum = S.sum()
    for h in range(24):
        m = H == h
        if not m.any():
            continue
        ae = np.nanmean(np.abs(E[m])); se = np.nanmean(E[m])
        print(f'{h:4d}  {100 * loss[m].sum() / tot:13.1f}  {ae:10.4f}  {se:+11.4f}  {S[m].mean():17.4f}  {100 * S[m].sum() / max(ssum, 1e-12):18.1f}')
    names = {0: 'standby/night', 1: 'pre-warm (soon)', 2: 'occupied hours, people present', 3: 'occupied hours, building empty'}
    print('\nmode                              steps%   mean|e|   signed_e   shortfall   share_of_shortfall%')
    for c in range(4):
        m = mode == c
        if m.any():
            print(f'{names[c]:32s} {100 * m.mean():7.1f}  {np.nanmean(np.abs(E[m])):8.4f}  {np.nanmean(E[m]):+9.4f}  {S[m].mean():10.4f}  {100 * S[m].sum() / max(ssum, 1e-12):18.1f}')
    print('\nzones with the largest mean |e| (zone index, area m2, mean|e|, mean shortfall, share of all shortfall %):')
    ze = np.nanmean(np.abs(E), axis=0)
    for z in np.argsort(-ze)[:6]:
        print(f'  zone {z:3d}  area {area[z]:7.1f}  |e| {ze[z]:.4f}  shortfall {S[:, z].mean():.4f}  {100 * S[:, z].sum() / max(ssum, 1e-12):5.1f}%')
    flat_e = np.abs(E).ravel(); flat_s = S.ravel()
    ok = np.isfinite(flat_e)
    for thr in (.05, .1, .2):
        hi_e = ok & (flat_e > thr)
        print(f'|e| > {thr:.2f} K: {100 * hi_e.mean():5.1f}% of zone-steps, carry {100 * flat_s[hi_e].sum() / max(flat_s.sum(), 1e-12):5.1f}% of the shortfall')
    # does a larger error now precede a larger shortfall next step?
    e_now = np.abs(E[:-1]).ravel(); s_next = S[1:].ravel(); ok2 = np.isfinite(e_now)
    print(f'corr(|e_t|, shortfall_t+1) = {np.corrcoef(e_now[ok2], s_next[ok2])[0, 1]:.3f}')


if __name__ == '__main__':
    main()
'''
open("probe_error.py", "w").write(PROBE_PY)

for sc, out in (("building_train_1/fairbanks_1", "probe_fb"), ("building_train_8/atlanta_1", "probe_atl")):
    print("=" * 30, sc, flush=True)
    subprocess.run([sys.executable, "-u", "probe_error.py", "--root", ROOT, "--scenario", sc,
                    "--steps", "8640", "--out", "/kaggle/working/" + out], check=False)
