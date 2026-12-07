"""Paired comparison of two policies on the same scenarios (official result trees).

Reads the ``summary.json`` files that ``python -m smart_buildings.evaluate``
writes (``<root>/<building>/<weather>/<policy>/summary.json``) for a baseline and
a candidate, and reports what the plan's gate needs:

  * leaderboard-style score of each (mean over scenarios of -mean step reward);
  * per-scenario relative change, wins / ties / losses (ties: |Δ| < tie_rel);
  * bootstrap 95 % CI of the mean relative change (scenarios resampled);
  * exact two-sided sign test p-value;
  * the same split by weather station (prefix of the strip name) and the
    comfort / energy / carbon decomposition of the change;
  * the gate verdict (see RESEARCH_PLAN.md, section "Cổng chấp nhận").

Usage:
    python paired_eval.py --root results/run_a --base ctrlx --cand ctrlx_floor268 \
        [--root-cand results/run_b] [--expect-steps 8640] [--tie-rel 1e-4]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(root: Path, policy: str, expect_steps: int | None) -> dict[str, dict]:
    out = {}
    for f in root.glob(f"building_*/*/{policy}/summary.json"):
        s = json.loads(f.read_text())
        n = int(s.get("total_steps", 0))
        if expect_steps and n != expect_steps:
            raise SystemExit(f"{f}: {n} steps, expected {expect_steps} (never compare different lengths)")
        key = f"{f.parts[-4]}/{f.parts[-3]}"
        out[key] = {
            "score": -float(s["total_reward"]) / n,
            # regret is <= 0; its loss contribution is -0.6 * regret
            "comfort": -0.6 * float(s.get("total_normalized_productivity_regret", 0.0)) / n,
            "energy": 0.2 * float(s.get("total_normalized_energy_cost", 0.0)) / n,
            "carbon": 0.2 * float(s.get("total_normalized_carbon_emission", 0.0)) / n,
        }
    return out


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--root-cand", type=Path)
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--expect-steps", type=int, default=None)
    ap.add_argument("--tie-rel", type=float, default=1e-4)
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()

    B = load(a.root, a.base, a.expect_steps)
    C = load(a.root_cand or a.root, a.cand, a.expect_steps)
    keys = sorted(set(B) & set(C))
    if not keys:
        raise SystemExit("no common scenarios")
    sb = np.array([B[k]["score"] for k in keys])
    sc = np.array([C[k]["score"] for k in keys])
    rel = (sc - sb) / sb
    wins = int(np.sum(rel < -a.tie_rel)); losses = int(np.sum(rel > a.tie_rel)); ties = len(keys) - wins - losses
    rng = np.random.default_rng(0)
    boots = rng.choice(rel, size=(a.boot, len(rel)), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    d_score = sc.mean() / sb.mean() - 1

    print(f"scenarios: {len(keys)}")
    print(f"score  base {sb.mean():.7f}  cand {sc.mean():.7f}  Δ {100 * d_score:+.3f}% (score-level)")
    print(f"mean per-scenario Δ {100 * rel.mean():+.3f}%  95% CI [{100 * lo:+.3f}%, {100 * hi:+.3f}%]")
    print(f"wins/ties/losses {wins}/{ties}/{losses}  sign-test p={sign_test(wins, losses):.4f}")
    print(f"worst scenario {keys[int(np.argmax(rel))]} {100 * rel.max():+.2f}%  best {keys[int(np.argmin(rel))]} {100 * rel.min():+.2f}%")

    print("\nby station (share of base score, Δ score-level):")
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k.split("/")[1].rsplit("_", 1)[0]].append(i)
    worst_group = 0.0
    for g, idx in sorted(groups.items()):
        idx = np.array(idx)
        dg = sc[idx].sum() / sb[idx].sum() - 1
        worst_group = max(worst_group, dg)
        print(f"  {g:14s} n={len(idx):3d} share {100 * sb[idx].sum() / sb.sum():5.1f}%  Δ {100 * dg:+.3f}%")

    print("\ndecomposition of the change (mean over scenarios, per-step units):")
    for comp in ("comfort", "energy", "carbon"):
        db = np.mean([B[k][comp] for k in keys]); dc = np.mean([C[k][comp] for k in keys])
        print(f"  {comp:8s} base {db:.7f}  cand {dc:.7f}  Δ {dc - db:+.7f}")

    gate = (hi < 0) and (d_score < -0.003) and (worst_group < 0.01)
    print(f"\nGATE (CI<0, Δscore<-0.3%, no station worse >1%): {'PASS' if gate else 'FAIL'}")


if __name__ == "__main__":
    main()
