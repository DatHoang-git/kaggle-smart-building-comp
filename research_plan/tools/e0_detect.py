"""E0: is per-zone departure observable once the *event times* are used?

The building headcount N(t) is observed exactly, so every departure's time is
known; only its zone is hidden. This script scores, from observations only:

  1. a per-event matched filter: for each departure at step tau, a z-scored
     drop of the zone's temperature and the change of its control effort over
     the next W steps against the previous B steps;
  2. a constrained assignment of all of an afternoon's departures to zones
     (each zone has at most `cap` occupants, everyone leaves by 19:00),
     solved as a linear assignment with each zone duplicated `cap` times.

Ground-truth per-zone occupancy (logged by run_probe.py, never seen by the
policy) is used only to score. Outputs per-scenario metrics:

  * event top-1 / top-3 accuracy of the matched filter vs chance;
  * assignment accuracy (fraction of departures put in the right zone);
  * AUC of "zone is empty" at each afternoon step from the assignment's
    implied counts, vs the 0.63 reported by the public audit with
    unsynchronised features.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.r_[pos, neg]
    r = s.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def analyse(path: Path, W: int = 4, B: int = 3, cap: int = 2) -> dict:
    d = np.load(path)
    T, valve, damp = d["temp"], d["valve"], d["damper"]
    occ = d["occ_true"]
    N = d["n_occ"]
    hour = d["hour"]
    n_steps, nz = T.shape
    v = 0.5 + 0.5 * valve
    dm = 0.5 + 0.5 * damp
    # Mode per step from what the plant is doing: reheat in use -> heating.
    heating = (v.mean(1) > 0.05)
    # Effort signal: in heating more reheat after a departure, in cooling less
    # damper. Sign-align so that "a departure" is always positive.
    effort = np.where(heating[:, None], v, -dm)
    sig_T = -T

    # Align: N_obs[t] equals true total of interval t-1 (measured lag 1).
    tot = occ.sum(1)
    day = np.cumsum(np.r_[0, (np.diff(hour) < 0)])

    def window_stat(x: np.ndarray, t: int) -> np.ndarray:
        a = x[max(0, t - B):t].mean(0)
        b = x[t:min(n_steps, t + W)].mean(0)
        return b - a

    # Null distribution per zone: same statistic at afternoon steps with no
    # departure in [t-B, t+W).
    dep_steps = np.where(np.diff(N) < 0)[0] + 1   # obs index where N drops
    aft = (hour >= 13.0) & (hour < 19.5)
    busy = np.zeros(n_steps, bool)
    for t in dep_steps:
        busy[max(0, t - B):t + W] = True
    null_ts = [t for t in np.where(aft & ~busy)[0] if B <= t < n_steps - W]
    if len(null_ts) < 10:  # dense afternoons: fall back to all afternoon steps
        null_ts = [t for t in np.where(aft)[0] if B <= t < n_steps - W]
    nT = np.array([window_stat(sig_T, t) for t in null_ts])
    nE = np.array([window_stat(effort, t) for t in null_ts])
    muT, sdT = nT.mean(0), nT.std(0) + 1e-6
    muE, sdE = nE.mean(0), nE.std(0) + 1e-6

    res = {"scenario": path.stem, "zones": nz, "events": 0, "top1": 0, "top3": 0,
           "chance_top1": [], "assign_correct": 0, "assign_total": 0}
    empty_scores, empty_truth = [], []
    for dd in np.unique(day):
        idx = np.where((day == dd) & aft)[0]
        if len(idx) == 0 or tot[idx].max() == 0:
            continue
        ev = [t for t in dep_steps if t in set(idx) and t + W < n_steps]
        if not ev:
            continue
        # truth: which zone(s) lost someone between occ[t-2] and occ[t-1]
        rows, truth = [], []
        for t in ev:
            k = int(N[t - 1] - N[t])
            drop = occ[t - 2] - occ[t - 1] if t >= 2 else np.zeros(nz)
            zs = np.where(drop > 0)[0]
            sT = (window_stat(sig_T, t) - muT) / sdT
            sE = (window_stat(effort, t) - muE) / sdE
            score = sT + sE
            for _ in range(k):
                rows.append(score)
            truth.extend(list(np.repeat(zs, drop[zs].astype(int))))
            if k == 1 and len(zs) == 1:
                order = np.argsort(-score)
                rank = int(np.where(order == zs[0])[0][0])
                res["events"] += 1
                res["top1"] += rank == 0
                res["top3"] += rank < 3
                res["chance_top1"].append(1.0 / max(1, int((occ[t - 2] > 0).sum())))
        if not rows or len(rows) != len(truth):
            continue
        S = np.array(rows)                       # events x zones
        # zones' capacity: each zone can absorb at most `cap` departures.
        cost = -np.repeat(S, cap, axis=1)        # events x (zones*cap)
        r_i, c_i = linear_sum_assignment(cost)
        assigned = c_i // cap
        res["assign_correct"] += int(np.sum(assigned == np.array(truth)[r_i]))
        res["assign_total"] += len(truth)
        # implied "already-departed" counts per zone over the afternoon; a zone
        # is predicted empty once it has absorbed as many departures as it had
        # occupants at 13:00. Score = departures absorbed so far (more -> more
        # likely empty); truth = zone empty now.
        start_occ = occ[idx[0] - 1]
        absorbed = np.zeros(nz)
        ev_sorted = sorted(zip(np.repeat(ev, [int(N[t - 1] - N[t]) for t in ev])[r_i], assigned))
        p = 0
        for t in idx:
            while p < len(ev_sorted) and ev_sorted[p][0] <= t:
                absorbed[ev_sorted[p][1]] += 1
                p += 1
            m = start_occ > 0                    # zones occupied at 13:00
            empty_scores.append(absorbed[m])
            empty_truth.append(occ[t - 1][m] == 0)
    es = np.concatenate(empty_scores) if empty_scores else np.array([])
    et = np.concatenate(empty_truth) if empty_truth else np.array([], bool)
    out = {
        "scenario": res["scenario"], "zones": nz, "single_events": res["events"],
        "matched_filter_top1": res["top1"] / max(1, res["events"]),
        "matched_filter_top3": res["top3"] / max(1, res["events"]),
        "chance_top1": float(np.mean(res["chance_top1"])) if res["chance_top1"] else float("nan"),
        "assignment_accuracy": res["assign_correct"] / max(1, res["assign_total"]),
        "assignment_chance": float(np.mean(res["chance_top1"])) if res["chance_top1"] else float("nan"),
        "empty_auc_from_assignment": auc(es[et], es[~et]) if len(es) else float("nan"),
        "W": W, "B": B,
    }
    return out


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    rows = []
    for p in paths:
        for W in (2, 4, 8):
            r = analyse(p, W=W)
            rows.append(r)
            print(json.dumps(r))
