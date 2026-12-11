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

**Evaluation suites.** We evaluate controllers under a two-stage protocol separating in-distribution development from held-out out-of-distribution (OOD) generalization. The *development suite* contains the six official training climate scenarios: Fairbanks, Minneapolis, Denver, Atlanta, Phoenix, and Singapore. We use this suite for module design and ablations, so all development-suite scores are strictly in-distribution. We also include one severe-cold Fairbanks diagnostic building whose heating coils run at full capacity, exposing early-morning recovery failures. For held-out evaluation, *OOD-12* contains 12 unseen generated buildings, two per climate, spanning 22 to 64 zones and 4 to 7 AHUs. Every OOD-12 building file is verified with cryptographic SHA-256 file hashes across all runs and never touched during tuning. To test extreme scales, *Stress-6* adds six unseen buildings across all climates (4 to 8 AHUs). Three are compact (21 to 25 zones), and three exceed OOD-12's upper size limit (65 to 78 zones). For occupancy sensing, a *multi-seed occupancy suite* repeats three development scenarios across three independent random occupancy seeds ($n = 9$ episodes). It also evaluates one unseen Minneapolis building over three occupancy seeds to catch false-release generalization failures. All simulator episodes run for 30 days ($T = 8{,}640$ steps) with deterministic single-threaded execution.

**Dual-track compliance.** We evaluate controllers under two night-operation tracks. Track 1 allows indoor temperatures to drift freely during unoccupied hours, matching the public challenge baselines. On the development suite and Fairbanks diagnostic building, Track 2 enforces a hard $277.15\text{ K}$ ($4^\circ\text{C}$) freeze-protection floor during unoccupied hours to verify code-compliant operation.

**Metrics and statistical testing.** For each suite, we report aggregate relative loss change ($\Delta\text{Score}$) against both the base controller [10] and the offline CMA-ES baseline [12]. Negative values indicate lower total loss and better control performance. We decompose $\Delta\text{Score}$ into comfort, energy, and carbon percentage-point contributions that sum to the total change up to rounding. To assess consistency across buildings, we report win, tie, and loss counts alongside 10,000-resample paired bootstrap $95\%$ confidence intervals (CI) on mean per-building relative change. We also compute exact two-sided sign-test $p$-values ($p_{\text{sign}}$) over building-level outcomes. For occupancy sensing, we measure ground-truth departure precision, afternoon departure recall, and residual signal-to-noise ratio ($\text{SNR}$). Precision is the fraction of released room-steps that are truly empty during scheduled comfort hours. Afternoon departure recall is the fraction of truly empty room-steps released after 13:00 while the building remains occupied. Here, $\text{SNR}$ measures the ratio of single-occupant thermal step response to background residual spread. Finally, we track mean and peak per-step CPU latency ($\text{ms/step}$) to verify compliance with the nine-hour evaluation budget.

**Switching-noise floor ($A_0$).** Discrete fan and plant switching makes simulated building trajectories highly sensitive to tiny input changes. To quantify this noise floor, we run a null perturbation experiment ($A_0$) shifting the base controller's static duct pressure by $+0.01\text{ Pa}$ on OOD-12. This perturbation shifts aggregate loss by $+0.10\%$ (mean per-building shift $+0.03\%$, $95\%$ CI $[-0.15\%, +0.23\%]$), with per-building shifts spanning $[-0.59\%, +0.91\%]$. Across the 12 buildings, this null shift yields a sample standard deviation $\sigma_{A_0} = 0.325\%$ and a median absolute shift of $0.0024\%$. We therefore report the standardized effect size $|z|_{A_0} = |\Delta\text{Score}| / \sigma_{A_0}$ and never claim improvements inside this noise band.

**Leaderboard alignment.** Table 1 verifies monotonic rank alignment between the six-scenario development suite and the Round 2 public leaderboard across seven benchmark and submitted checkpoints. The public leaderboard averages loss over 30 hidden test buildings, where lower scores are better. Development-suite ordering matches public leaderboard ranking monotonically across all seven entries, including the causal adaptive physics controller [11], base controller [10], and offline CMA-ES baseline [12]. Our early BMA-and-shadow prototype (without excitation gating, conformal margins, or hygiene) ties the base controller on the leaderboard at five decimal places. Adding Modules 1 and 2 with physics hygiene lowers leaderboard loss to $0.00941$ without any offline tuning. Our full three-module controller with physics hygiene reaches $0.00920$, cutting leaderboard loss by $3.46\%$ versus the base controller [10] and $2.75\%$ versus offline CMA-ES [12]. Appendix C provides full per-building breakdowns, suite specifications, and cryptographic SHA-256 file hashes.

**Table 1:** Development-suite loss and Round 2 public leaderboard score across seven checkpoints (lower is better).

| Controller | Development suite | Public leaderboard |
| :--- | :---: | :---: |
| Starter-kit PI [2, 3] | 0.11658 | 0.07414 |
| Causal adaptive physics [11] | 0.01585 | 0.00994 |
| Base controller [10] | 0.01555 | 0.00953 |
| Early BMA + shadow prototype (no gating/ACI) | 0.01553 | 0.00953 |
| Offline CMA-ES baseline [12] | 0.01543 | 0.00946 |
| Modules 1 and 2 + physics hygiene (ours, no offline tuning) | 0.01530 | 0.00941 |
| **Full 3-module controller + physics hygiene (ours, no offline tuning)** | **0.01509** | **0.00920** |
