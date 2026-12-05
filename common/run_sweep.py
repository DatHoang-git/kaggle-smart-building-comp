#!/usr/bin/env python3
"""Run knob sweeps of the Causal Adaptive controller on Smart Buildings scenarios.

Typical use (from the folder holding causal_base.py, sb_knobs.py, run_sweep.py):

    python run_sweep.py run    --root <path with smart_buildings/> --preset baseline --scenarios screen
    python run_sweep.py run    --root <path>  --preset gas --scenarios screen --workers 4
    python run_sweep.py report --out sweep_out

`--root` is the folder that contains `smart_buildings/` (the starter kit clone, or on Kaggle
/kaggle/input/competitions/neurips-2026-smart-buildings). Results are appended to
<out>/results.jsonl, and jobs already present there are skipped, so you can stop and resume.
"""
import os

# One BLAS thread per process: needed for reproducible numbers (the repo's own rule).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCENARIO_SETS = {
    # Quick screen: one very cold, one mild, one hot.
    "screen": ["building_train_1/fairbanks_1", "building_train_8/atlanta_1", "building_train_7/phoenix_3"],
    # The 7 scenarios of the original author's validation.json (spans all six buildings).
    "seven": ["building_train_1/fairbanks_1", "building_train_8/fairbanks_8", "building_train_8/atlanta_1",
              "building_train_7/phoenix_3", "building_train_2/denver_8", "building_train_4/fairbanks_4",
              "building_train_5/denver_3"],
}

# Every preset is a list of (config name, params). Params are KnobPolicy keyword arguments.
# "_policy": "v6" runs the original unmodified v6 class (used for the parity check).
PRESETS = {
    "baseline": [("baseline", {})],
    "parity": [("v6_original", {"_policy": "v6"})],
    "gas": [("gas_weight=0.5", {"gas_weight": 0.5}), ("gas_weight=0.8", {"gas_weight": 0.8})],
    "setback": [("setback_frac=0.25", {"setback_frac": 0.25}), ("setback_frac=0.5", {"setback_frac": 0.5}),
                ("setback_frac=1.0", {"setback_frac": 1.0})],
    "water": [("water_target=335", {"water_target": 335.}), ("water_target=340", {"water_target": 340.}),
              ("water_hold=288", {"water_hold": 288}), ("water_hold=576", {"water_hold": 576})],
    "prestart": [("prestart=0.5", {"prestart": 0.5}), ("prestart=1.5", {"prestart": 1.5}),
                 ("prestart=2.0", {"prestart": 2.0}), ("early_thresh=3", {"early_thresh": 3.}),
                 ("early_thresh=9", {"early_thresh": 9.}), ("early_hours=3", {"early_hours": 3.})],
    "margin": [("margin=0.0", {"margin": 0.0}), ("margin=0.04", {"margin": 0.04}),
               ("margin=0.15", {"margin": 0.15})],
}
PRESETS["all"] = [c for k in ("gas", "setback", "water", "prestart", "margin") for c in PRESETS[k]]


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
        sys.path.insert(0, str(HERE))
        from smart_buildings import evaluate as ev  # noqa: E402
        _EV = ev
    return _EV


def run_job(job):
    """Run one (config, scenario) rollout and return a result dict."""
    import numpy as np

    root, scenario, cname, params, steps = job["root"], job["scenario"], job["config"], dict(job["params"]), job["steps"]
    t0 = time.time()
    ev = _load_evaluate(root)
    which = params.pop("_policy", "knob")
    if which == "v6":
        from causal_base import AdaptiveHVACPolicy as policy_cls
    else:
        from sb_knobs import KnobPolicy as policy_cls

    input_dir = find_scenario_dir(root, scenario)
    env = ev.load_hybrid_environment(input_dir / "config.gin")
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, input_dir)
    policy = policy_cls(meta, env.action_spec(), **params)

    tracker.reset()
    obs = tracker.last_obs
    sha = hashlib.sha256()
    for _ in range(steps):
        action = ev.validate_action(policy.get_action(obs), env.action_spec())
        sha.update(action["continuous_action"].tobytes())
        sha.update(action["discrete_action"].tobytes())
        obs, _, terminated, truncated, _ = tracker.step(action)
        if terminated or truncated:
            break

    rewards = np.asarray(tracker.rewards, float)
    comps = tracker.reward_components

    def mean_of(key):
        return float(np.mean([c[key] for c in comps])) if comps else 0.0

    hourly = np.zeros(24)
    counts = np.zeros(24)
    for ts, r in zip(tracker.timestamps, rewards):
        hourly[ts.hour] += -r
        counts[ts.hour] += 1
    return {
        "config": cname, "params": job["params"], "scenario": scenario, "steps": int(len(rewards)),
        "loss": float(-rewards.mean()) if len(rewards) else None,
        "comfort_regret": mean_of("normalized_productivity_regret"),
        "energy_cost": mean_of("normalized_energy_cost"),
        "carbon": mean_of("normalized_carbon_emission"),
        "elec_cost": mean_of("electricity_energy_cost"),
        "gas_cost": mean_of("natural_gas_energy_cost"),
        "hourly_loss": (hourly / np.maximum(counts, 1)).round(6).tolist(),
        "action_sha256": sha.hexdigest(),
        "eco_window": [float(x) for x in meta["eco_temp_window"]],
        "comfort_window": [float(x) for x in meta["comfort_temp_window"]],
        "seconds": round(time.time() - t0, 1),
    }


def _safe_run(job):
    try:
        return run_job(job)
    except Exception as e:  # keep the sweep going; the error is logged to results
        import traceback
        return {"config": job["config"], "params": job["params"], "scenario": job["scenario"],
                "steps": job["steps"], "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}


def cmd_run(args):
    root = Path(args.root).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.jsonl"
    scenarios = SCENARIO_SETS.get(args.scenarios) or args.scenarios.split(",")
    configs = []
    for p in args.preset.split(","):
        configs += PRESETS[p]
    if args.config_json:
        configs += [(c["name"], c["params"]) for c in json.loads(Path(args.config_json).read_text())]

    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["config"], r["scenario"], r["steps"]))
    jobs = [dict(root=str(root), scenario=s, config=n, params=p, steps=args.steps)
            for n, p in configs for s in scenarios if (n, s, args.steps) not in done]
    # Fairbanks first: the slowest and the most important scenarios.
    jobs.sort(key=lambda j: ("fairbanks" not in j["scenario"], j["config"]))
    print(f"{len(jobs)} jobs to run ({len(done)} already done), workers={args.workers}, steps={args.steps}", flush=True)
    if args.steps != 8640:
        print("WARNING: steps != 8640. Short runs skip most off-hours/morning behaviour and are NOT comparable "
              "to full-episode numbers. Use them only as a smoke test.", flush=True)
    if not jobs:
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool, open(results_path, "a") as f:
        for r in pool.imap_unordered(_safe_run, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if "error" in r:
                print(f"ERROR {r['config']} @ {r['scenario']}: {r['error']}", flush=True)
            else:
                print(f"done {r['config']:<22} {r['scenario']:<30} loss={r['loss']:.6f} ({r['seconds']}s)", flush=True)
    cmd_report(args)


def cmd_report(args):
    out = Path(args.out)
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "error" not in r]
    steps_set = sorted({r["steps"] for r in rows})
    for steps in steps_set:
        sub = [r for r in rows if r["steps"] == steps]
        scen = sorted({r["scenario"] for r in sub})
        by = {(r["config"], r["scenario"]): r for r in sub}
        configs = sorted({r["config"] for r in sub}, key=lambda c: (c != "baseline", c))
        print(f"\n=== steps={steps}  (loss = -mean reward; delta% vs baseline, negative = better) ===")
        if not any(c == "baseline" for c in configs):
            print("No 'baseline' config in results; run --preset baseline first.")
            continue
        short = [s.replace("building_train_", "b") for s in scen]
        print(f"{'config':<22}" + "".join(f"{s:>16}" for s in short) + f"{'mean%':>9}{'worst%':>9}  verdict")
        for c in configs:
            cells, deltas, fb_worst = [], [], -1e9
            for s in scen:
                r, b = by.get((c, s)), by.get(("baseline", s))
                if r is None or b is None:
                    cells.append(f"{'-':>16}")
                    continue
                if c == "baseline":
                    cells.append(f"{r['loss']:>16.6f}")
                    continue
                d = 100 * (r["loss"] - b["loss"]) / b["loss"]
                deltas.append(d)
                if "fairbanks" in s:
                    fb_worst = max(fb_worst, d)
                cells.append(f"{d:>+15.2f}%")
            if c == "baseline":
                print(f"{c:<22}" + "".join(cells) + f"{'':>9}{'':>9}  (absolute loss)")
                continue
            if not deltas:
                continue
            mean_d, worst = sum(deltas) / len(deltas), max(deltas)
            if mean_d <= -2 and worst <= 1 and fb_worst <= 0.5:
                verdict = "PROMISING"
            elif mean_d >= 2 or worst >= 5:
                verdict = "worse"
            else:
                verdict = "within noise"
            print(f"{c:<22}" + "".join(cells) + f"{mean_d:>+8.2f}%{worst:>+8.2f}%  {verdict}")
        print("verdict rule (our own heuristic): PROMISING = mean <= -2%, no scenario worse than +1%, no Fairbanks "
              "scenario worse than +0.5%. Hidden-leaderboard noise is reported at 1-6%, so treat small gaps as noise.")
        print("\nloss components of the baseline (comfort / energy / carbon), same units as the score:")
        for s in scen:
            b = by.get(("baseline", s))
            if b:
                print(f"  {s:<30} 0.6*comfort={0.6*abs(b['comfort_regret']):.5f}  0.2*energy={0.2*b['energy_cost']:.5f}  "
                      f"0.2*carbon={0.2*b['carbon']:.5f}  total={b['loss']:.5f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True, help="folder containing smart_buildings/")
    r.add_argument("--preset", default="baseline", help="comma list of: " + ", ".join(PRESETS))
    r.add_argument("--config-json", default=None, help='extra configs: [{"name": "...", "params": {...}}]')
    r.add_argument("--scenarios", default="screen", help="screen | seven | comma list like b/w,b/w")
    r.add_argument("--steps", type=int, default=8640)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--out", default="sweep_out")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--out", default="sweep_out")
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
