---
created: 2026-12-10
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
status: draft
tags:
  - report
  - smart_buildings
---

## 5. Experimental Setup

**Evaluation suites.** We separate in-distribution design from held-out out-of-distribution (OOD) testing. The *development suite* spans six official climate scenarios (Fairbanks, Minneapolis, Denver, Atlanta, Phoenix, and Singapore), plus one Fairbanks diagnostic building whose heating plant saturates in extreme cold. For held-out transfer, *OOD-12* contains 12 unseen generated buildings, two per climate, spanning $22$ to $64$ zones and $4$ to $7$ AHUs. Every OOD-12 building is locked by SHA-256 hashes and never used for tuning. *Stress-6* adds six unseen extreme-scale buildings across all climates ($4$ to $8$ AHUs): three compact ($21$ to $25$ zones) and three oversized ($65$ to $78$ zones). For occupancy sensing, a *multi-seed suite* repeats three development scenarios across three random occupancy seeds ($n = 9$), plus one unseen Minneapolis building across three seeds. All episodes run 30 days ($T = 8{,}640$ steps) with deterministic single-threaded execution.

**Compliance tracks and runtime budget.** Track 1 allows unoccupied night drift, matching public baselines. On the development suite and Fairbanks diagnostic building, Track 2 enforces a $277.15\text{ K}$ ($4^\circ\text{C}$) freeze-protection floor during unoccupied hours. Officially, 30 test episodes of $8{,}640$ steps ($259{,}200$ steps total) must finish within 9 CPU hours [2], implying a $125\text{ ms/step}$ total budget for simulator plus policy. We therefore report mean and peak per-step policy latency.

**Metrics and switching-noise floor.** We report aggregate relative loss change ($\Delta\text{Score}$) against base [10] and offline CMA-ES [12], where negative values are better, decomposed into comfort, energy, and carbon percentage-point (pp) contributions. Across buildings, we report win, tie, and loss counts (W/T/L) under a $0.01\%$ tie band, 10,000-resample paired bootstrap $95\%$ confidence intervals (CI), and exact two-sided sign-test $p$-values ($p_{\text{sign}}$). For occupancy sensing, we measure ground-truth departure precision, afternoon recall (truly empty room-steps released after 13:00 during scheduled occupied hours), and residual signal-to-noise ratio (SNR). Because discrete switching amplifies tiny changes, we run a null perturbation ($A_0$) shifting base static pressure by $+0.01\text{ Pa}$ on OOD-12. This shifts aggregate loss by $+0.10\%$ ($95\%$ CI $[-0.15\%, +0.23\%]$, range $[-0.59\%, +0.91\%]$), giving sample standard deviation $\sigma_{A_0} = 0.325\%$ and median absolute shift $0.0024\%$. We report $|Z|_{A_0} = |\Delta\text{Score}| / \sigma_{A_0}$ and disregard shifts inside this band. Across nine verified checkpoints from starter-kit PI [2, 3] to our full controller, development rankings match Round 2 public leaderboard (LB) rankings monotonically. Appendix C provides the full nine-checkpoint table, manifests, and SHA-256 hashes.
