# SCALE sweep cua Residual PPO (khong train lai). Can them dataset "smart-buildings-residual-rl" lam Input.
import os, subprocess, sys
from pathlib import Path

SCALES = "0,0.5,1,1.5"     # 1 = chinh sach goc cua tac gia, 0 = chi con luat (khong RL)
SCENARIOS = "screen"       # fairbanks_1, atlanta_1, phoenix_3 (cung bo voi lan chay v6)
STEPS = 8640
WORKERS = os.cpu_count() or 2

ROOT = next(str(p) for p in (Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                             Path("/kaggle/input/neurips-2026-smart-buildings")) if (p / "smart_buildings").is_dir())

SRC = r'''#!/usr/bin/env python3
"""SCALE sweep of the shipped Residual PPO policy (Alex Chilton's dataset, no retraining).

The policy acts as   action = rule_action + SCALE * correction(NET).
SCALE = 0 removes the learned correction, SCALE = 1 is the shipped policy.
Same simulator harness and scenarios as run_sweep.py, so the numbers are comparable with the v6 runs.

    python run_scale.py run    --root <folder with smart_buildings/> --scales 0,0.5,1,1.5 --scenarios screen --out scale_out
    python run_scale.py report --out scale_out

Needs the Kaggle dataset "smart-buildings-residual-rl" (file skynet.pt) as an input, or SKYNET_DIR=<folder>.
Results go to <out>/results.jsonl; finished jobs are skipped when you re-run.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import numbers
import shutil
import sys
import time
from pathlib import Path

SCENARIO_SETS = {
    "screen": ["building_train_1/fairbanks_1", "building_train_8/atlanta_1", "building_train_7/phoenix_3"],
    "seven": ["building_train_1/fairbanks_1", "building_train_8/fairbanks_8", "building_train_8/atlanta_1",
              "building_train_7/phoenix_3", "building_train_2/denver_8", "building_train_4/fairbanks_4",
              "building_train_5/denver_3"],
}
# Loss of the unmodified v6 controller, measured earlier with the same harness (8640 steps).
V6_REF = {"building_train_1/fairbanks_1": 0.043357, "building_train_8/atlanta_1": 0.004203,
          "building_train_7/phoenix_3": 0.005428}
PKG_FILES = ("__init__.py", "base.py", "features.py", "nets.py", "policy.py", "zt_controller.py")
PKG_DIR = Path("/tmp/pkg")


def find_weights():
    env = os.environ.get("SKYNET_DIR")
    if env and (Path(env) / "skynet.pt").exists():
        return Path(env)
    for p, _d, f in os.walk("/kaggle/input"):
        if "skynet.pt" in f:
            return Path(p)
    raise FileNotFoundError("skynet.pt not found: add the dataset 'smart-buildings-residual-rl' as an input")


def prepare_package(w):
    """The dataset stores the package flat; rebuild skynet/ exactly as the original notebook does."""
    (PKG_DIR / "skynet").mkdir(parents=True, exist_ok=True)
    for f in PKG_FILES:
        shutil.copy(Path(w) / f, PKG_DIR / "skynet" / f)


def find_scenario_dir(root, scenario):
    building, weather = scenario.split("/")
    for sub in ("training_scenarios", "evaluation_scenarios"):
        d = Path(root) / "smart_buildings" / sub / building / weather
        if (d / "config.gin").exists():
            return d
    raise FileNotFoundError(f"scenario {scenario} not found under {root}/smart_buildings")


_EV = None


def _load_evaluate(root):
    global _EV
    if _EV is None:
        os.chdir(root)  # the gin configs use paths relative to the project root
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(Path(root) / "kaggle_evaluation"))
        from smart_buildings import evaluate as ev
        _EV = ev
    return _EV


def scale_by(s, k):
    """Multiply the policy's correction scale by k, whatever container the weights file uses."""
    if isinstance(s, numbers.Number):
        return s * k
    if isinstance(s, dict):
        return {a: scale_by(b, k) for a, b in s.items()}
    if isinstance(s, (list, tuple)):
        return type(s)(scale_by(b, k) for b in s)
    return s * k  # numpy array or torch tensor


def run_job(job):
    import numpy as np
    root, scenario, k, steps, w = job["root"], job["scenario"], job["scale_mult"], job["steps"], job["weights"]
    t0 = time.time()
    ev = _load_evaluate(root)
    sys.path.insert(0, str(PKG_DIR))
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from skynet.policy import SkynetPolicy, load

    net, params, scale0, latch = load(Path(w) / "skynet.pt")
    scale = scale_by(scale0, k)

    input_dir = find_scenario_dir(root, scenario)
    env = ev.load_hybrid_environment(input_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, input_dir)
    policy = SkynetPolicy(meta, env.action_spec(), net, params, scale, PIDWaterResetPolicy, ev.validate_action, latch)

    tracker.reset()
    obs = tracker.last_obs
    for _ in range(steps):
        action = ev.validate_action(policy.get_action(obs), env.action_spec())
        obs, _, terminated, truncated, _ = tracker.step(action)
        if terminated or truncated:
            break

    rewards = np.asarray(tracker.rewards, float)
    comps = tracker.reward_components

    def mean_of(key):
        return float(np.mean([c[key] for c in comps])) if comps else 0.0

    return {
        "scale_mult": k, "scale_repr": repr(scale0)[:80], "scenario": scenario, "steps": int(len(rewards)),
        "loss": float(-rewards.mean()) if len(rewards) else None,
        "comfort_regret": mean_of("normalized_productivity_regret"),
        "energy_cost": mean_of("normalized_energy_cost"),
        "carbon": mean_of("normalized_carbon_emission"),
        "seconds": round(time.time() - t0, 1),
    }


def _safe_run(job):
    try:
        return run_job(job)
    except Exception as e:
        import traceback
        return {"scale_mult": job["scale_mult"], "scenario": job["scenario"], "steps": job["steps"],
                "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


def cmd_run(args):
    root = Path(args.root).resolve()
    scenarios = SCENARIO_SETS.get(args.scenarios) or args.scenarios.split(",")
    scales = [float(x) for x in args.scales.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    w = find_weights()
    prepare_package(w)
    print(f"weights: {w}", flush=True)

    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["scale_mult"], r["scenario"], r["steps"]))
    jobs = [dict(root=str(root), scenario=s, scale_mult=k, steps=args.steps, weights=str(w))
            for k in scales for s in scenarios if (k, s, args.steps) not in done]
    jobs.sort(key=lambda j: ("fairbanks" not in j["scenario"], j["scale_mult"]))
    print(f"{len(jobs)} jobs to run ({len(done)} already done), workers={args.workers}, steps={args.steps}", flush=True)

    t0 = time.time()
    with open(results_path, "a") as fh:
        if args.workers <= 1:
            it = map(_safe_run, jobs)
            pool = None
        else:
            pool = mp.get_context("spawn").Pool(args.workers)
            it = pool.imap_unordered(_safe_run, jobs)
        for r in it:
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if "error" in r:
                print(f"ERROR scale={r['scale_mult']} {r['scenario']}: {r['error']}\n{r.get('trace', '')}", flush=True)
            else:
                print(f"[{time.time() - t0:7.1f}s] done scale={r['scale_mult']:<4} {r['scenario']:<30} "
                      f"loss={r['loss']:.6f} ({r['seconds']}s)", flush=True)
        if pool:
            pool.close()
            pool.join()
    cmd_report(args)


def cmd_report(args):
    rows = [json.loads(line) for line in (Path(args.out) / "results.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "error" not in r and r.get("loss") is not None]
    if not rows:
        print("no results yet")
        return
    steps = max(r["steps"] for r in rows)
    rows = [r for r in rows if r["steps"] == steps]
    scenarios = sorted({r["scenario"] for r in rows})
    loss = {(r["scale_mult"], r["scenario"]): r["loss"] for r in rows}
    scales = sorted({r["scale_mult"] for r in rows})
    print(f"\n=== Residual PPO, SCALE sweep, steps={steps} (loss, lower is better) ===")
    print("SCALE is the multiplier on the shipped correction scale (1.0 = shipped policy, 0 = rule only).")
    short = [s.split("/")[1] for s in scenarios]
    print(f"{'scale':>6} " + " ".join(f"{n:>14}" for n in short) + f" {'mean%':>8} {'worst%':>8}   (delta% vs scale=1.0)")
    for k in scales:
        cells, deltas = [], []
        for s in scenarios:
            v, ref = loss.get((k, s)), loss.get((1.0, s))
            cells.append(f"{v:14.6f}" if v is not None else f"{'-':>14}")
            if v is not None and ref:
                deltas.append(100 * (v - ref) / ref)
        mean_d = f"{sum(deltas) / len(deltas):+8.2f}" if deltas else f"{'-':>8}"
        worst_d = f"{max(deltas):+8.2f}" if deltas else f"{'-':>8}"
        print(f"{k:6.2f} " + " ".join(cells) + f" {mean_d} {worst_d}")
    print("\nReference, unmodified v6 controller (same harness):")
    print(f"{'v6':>6} " + " ".join(f"{V6_REF.get(s, float('nan')):14.6f}" for s in scenarios))
    print("\nscale=1.0 vs v6, delta%: " + ", ".join(
        f"{s.split('/')[1]} {100 * (loss[(1.0, s)] - V6_REF[s]) / V6_REF[s]:+.1f}%"
        for s in scenarios if (1.0, s) in loss and s in V6_REF))
    print("\nloss components (comfort / energy / carbon, same units as the score):")
    for r in sorted(rows, key=lambda r: (r["scenario"], r["scale_mult"])):
        print(f"  scale={r['scale_mult']:<4} {r['scenario']:<30} 0.6*comfort={0.6 * abs(r['comfort_regret']):.5f} "
              f"0.2*energy={0.2 * r['energy_cost']:.5f} 0.2*carbon={0.2 * r['carbon']:.5f} total={r['loss']:.5f}")
    print("\nscale object of the weights:", rows[0].get("scale_repr"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--scales", default="0,0.5,1,1.5")
    r.add_argument("--scenarios", default="screen")
    r.add_argument("--steps", type=int, default=8640)
    r.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    r.add_argument("--out", default="scale_out")
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--out", default="scale_out")
    p.set_defaults(func=cmd_report)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
'''
Path("run_scale.py").write_text(SRC)

OUT = "/kaggle/working/scale_out"
subprocess.run(["rm", "-rf", OUT])
p = subprocess.Popen([sys.executable, "-u", "run_scale.py", "run", "--root", ROOT, "--scales", SCALES,
                      "--scenarios", SCENARIOS, "--steps", str(STEPS), "--workers", str(WORKERS), "--out", OUT],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
p.wait()
