"""Event-triggered averages: how big is a departure's trace vs the noise?"""
import sys
import numpy as np

for path in sys.argv[1:]:
    d = np.load(path)
    T, occ, N, hour = d["temp"], d["occ_true"], d["n_occ"], d["hour"]
    v = 0.5 + 0.5 * d["valve"]; dm = 0.5 + 0.5 * d["damper"]
    nS, nz = T.shape
    dep = np.where(np.diff(N) < 0)[0] + 1
    aft = (hour >= 13) & (hour < 19.5)
    out = {}
    for name, X in (("temp", T), ("valve", v), ("damper", dm)):
        hit, miss = [], []
        for t in dep:
            if not aft[t] or t < 4 or t + 8 >= nS:
                continue
            drop = occ[t - 2] - occ[t - 1]
            zs = np.where(drop > 0)[0]
            base = X[t - 3:t].mean(0)
            resp = X[t:t + 4].mean(0) - base
            others = np.setdiff1d(np.where(occ[t - 2] > 0)[0], zs)
            hit.extend(resp[zs]); miss.extend(resp[others])
        hit, miss = np.array(hit), np.array(miss)
        dprime = (hit.mean() - miss.mean()) / (miss.std() + 1e-12)
        out[name] = f"hit {hit.mean():+.4f} miss {miss.mean():+.4f} sd {miss.std():.4f} d'={dprime:+.2f}"
    # how jittery is the controlled temperature itself (step-to-step)?
    occ_steps = aft & (occ.sum(1) > 0)
    jit = np.abs(np.diff(T, axis=0))[occ_steps[1:]].mean()
    print(path.split('/')[-1], "| step jitter %.3f K |" % jit, " | ".join(f"{k}: {s}" for k, s in out.items()))
