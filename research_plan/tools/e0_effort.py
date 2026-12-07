"""E0b: per-zone departure evidence from the controller's own effort.

Two estimators, observations only (truth used to score):
  A. event top-1: at each single departure, the zone whose effort changed most
     in the departure direction (z-scored per zone), among all zones;
  B. cumulative drift: a zone's effort now minus its effort at 13:00, minus the
     median change of its AHU group (common mode: weather, sun), z-scored.
     A departure removes 70 W, so cooling effort falls and heating effort rises
     by a fixed amount per person. Scored as within-step AUC for "zone empty"
     among zones occupied at 13:00 (the release decision).
"""
import sys
import numpy as np


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    s = np.r_[pos, neg]
    order = s.argsort(kind="mergesort")
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


for path in sys.argv[1:]:
    d = np.load(path)
    T, occ, N, hour, ahu = d["temp"], d["occ_true"], d["n_occ"], d["hour"], d["ahu_of"]
    v = 0.5 + 0.5 * d["valve"]; dm = 0.5 + 0.5 * d["damper"]
    nS, nz = T.shape
    # departure direction: heating -> valve up (+), cooling -> damper down (-dm up)
    E = v - dm
    day = np.cumsum(np.r_[0, (np.diff(hour) < 0)])
    aft = (hour >= 13) & (hour < 19.0)
    dep = np.where(np.diff(N) < 0)[0] + 1
    # per-zone scale of 4-step effort change in afternoons
    dE = np.full_like(E, np.nan); dE[3:-4] = E[3:-4][:, :] * 0
    chg = np.array([E[t:t + 4].mean(0) - E[t - 3:t].mean(0) if 3 <= t < nS - 4 else np.zeros(nz) for t in range(nS)])
    sc = np.nanstd(chg[aft], axis=0) + 1e-9
    top1 = top3 = n = 0; ch = []
    for t in dep:
        if not aft[t] or t < 4 or t + 4 >= nS or N[t - 1] - N[t] != 1:
            continue
        drop = occ[t - 2] - occ[t - 1]; zs = np.where(drop > 0)[0]
        if len(zs) != 1:
            continue
        s = chg[t] / sc
        order = np.argsort(-s); rank = int(np.where(order == zs[0])[0][0])
        top1 += rank == 0; top3 += rank < 3; n += 1
        ch.append(1 / max(1, (occ[t - 2] > 0).sum()))
    aucs = []
    for dd in np.unique(day):
        idx = np.where((day == dd) & aft)[0]
        if len(idx) < 10 or occ[idx].sum() == 0:
            continue
        t13 = idx[0]
        ref = E[t13 - 2:t13 + 1].mean(0)
        occ13 = occ[t13 - 1] > 0
        for t in idx[6::3]:
            drift = E[t - 2:t + 1].mean(0) - ref
            for k in np.unique(ahu):
                g = ahu == k
                drift[g] -= np.median(drift[g])
            score = drift / sc
            m = occ13
            empty = occ[t - 1] == 0
            aucs.append(auc(score[m & empty], score[m & ~empty]))
    print(f"{path.split('/')[-1]:38s} single-departure events {n:4d} | top1 {top1/max(n,1):.3f} "
          f"top3 {top3/max(n,1):.3f} chance {np.mean(ch):.3f} | within-step AUC(empty) "
          f"{np.nanmean(aucs):.3f} (n={np.sum(~np.isnan(aucs))})")
