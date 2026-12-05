# V15: tach ton that cua v6 thanh thoai mai / nang luong / carbon, gas vs dien (khong doi controller). CPU.
import os, shutil, subprocess, sys
from pathlib import Path

ROOT = next(str(p) for p in (Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                             Path("/kaggle/input/neurips-2026-smart-buildings")) if (p / "smart_buildings").is_dir())
SRC_DIR = next(Path(p) for p, d, f in os.walk("/kaggle/input") if "run_sweep.py" in f and "sb_knobs.py" in f)
for f in ("causal_base.py", "sb_knobs.py", "run_sweep.py"):
    shutil.copy(SRC_DIR / f, f)

DECOMP_PY = r'''"""Where does v6's loss come from?  (no change to the controller)

Runs v6 on one scenario and splits the per-step loss into comfort / energy / carbon, and the energy
cost into gas vs electricity.  Prints shares by hour of day, occupied vs empty, weekday vs weekend.
Writes decompose.npz.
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
    ap.add_argument('--out', default='/kaggle/working/decompose_out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import run_sweep as rs
    from sb_knobs import KnobPolicy

    ev = rs._load_evaluate(a.root)
    d = rs.find_scenario_dir(a.root, a.scenario)
    env = ev.load_hybrid_environment(d / 'config.gin')
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    pol = KnobPolicy(meta, env.action_spec())
    tr.reset(); obs = tr.last_obs
    hours = []
    for _ in range(a.steps):
        act = ev.validate_action(pol.get_action(obs), env.action_spec())
        hours.append(pol._clock(np.asarray(obs, float)))
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break
    rc = tr.reward_components
    n = min(len(rc), len(hours))
    wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight)
    tot = wp + we + wc
    g = lambda k: np.array([float(r[k]) for r in rc[:n]])
    comfort = -g('normalized_productivity_regret') * wp / tot
    energy = g('normalized_energy_cost') * we / tot
    carbon = g('normalized_carbon_emission') * wc / tot
    loss = -g('agent_reward')
    gas = g('natural_gas_energy_cost'); elec = g('electricity_energy_cost')
    occ = g('total_occupancy')
    ts = [r['timestamp'] for r in rc[:n]]
    hour = np.floor(np.asarray(hours[:n])).astype(int) % 24
    wkend = np.array([t.dayofweek >= 5 for t in ts])
    np.savez(os.path.join(a.out, 'decompose.npz'), comfort=comfort, energy=energy, carbon=carbon,
             loss=loss, gas=gas, elec=elec, occ=occ, hour=hour, wkend=wkend)
    print(f'\nscenario {a.scenario}  steps {n}  mean loss {loss.mean():.6f}  (weights p/e/c = {wp:g}/{we:g}/{wc:g})')
    print(f'check: max|loss - (comfort+energy+carbon)| = {np.abs(loss - (comfort + energy + carbon)).max():.2e}')
    L = loss.sum()
    print(f'\nshare of total loss:  comfort {100 * comfort.sum() / L:5.1f}%   energy {100 * energy.sum() / L:5.1f}%   carbon {100 * carbon.sum() / L:5.1f}%')
    G, E = gas.sum(), elec.sum()
    print(f'energy cost split ($):  gas {100 * G / (G + E):5.1f}%   electricity {100 * E / (G + E):5.1f}%   (total {G + E:,.0f} $)')
    print('\nhour  loss%   comfort%  energy%  carbon%   gas$%of_energy')
    for h in range(24):
        m = hour == h
        if not m.any():
            continue
        lh = loss[m].sum()
        print(f'{h:4d}  {100 * lh / L:5.1f}  {100 * comfort[m].sum() / max(lh, 1e-12):8.1f}  {100 * energy[m].sum() / max(lh, 1e-12):7.1f}  {100 * carbon[m].sum() / max(lh, 1e-12):7.1f}  {100 * gas[m].sum() / max(gas[m].sum() + elec[m].sum(), 1e-12):10.1f}')
    for name, m in (('building occupied (occupancy>0)', occ > 0), ('building empty', occ <= 0),
                    ('weekday', ~wkend), ('weekend', wkend)):
        if m.any():
            print(f'{name:32s} steps {100 * m.mean():5.1f}%  loss {100 * loss[m].sum() / L:5.1f}%  gas$ {100 * gas[m].sum() / max(G, 1e-12):5.1f}%  elec$ {100 * elec[m].sum() / max(E, 1e-12):5.1f}%')
    day = np.array([t.normalize() for t in ts])
    ud = sorted(set(day))
    dl = np.array([loss[day == u].mean() for u in ud])
    print(f'\nper-day mean loss: min {dl.min():.5f}  median {np.median(dl):.5f}  max {dl.max():.5f}  (days {len(ud)})')
    print('worst 5 days share of total loss: %.1f%%' % (100 * np.sort(dl)[-5:].sum() / dl.sum()))


if __name__ == '__main__':
    main()
'''
open("decompose.py", "w").write(DECOMP_PY)

for sc, out in (("building_train_1/fairbanks_1", "dec_fb"), ("building_train_8/atlanta_1", "dec_atl")):
    print("=" * 30, sc, flush=True)
    subprocess.run([sys.executable, "-u", "decompose.py", "--root", ROOT, "--scenario", sc,
                    "--steps", "8640", "--out", "/kaggle/working/" + out], check=False)
