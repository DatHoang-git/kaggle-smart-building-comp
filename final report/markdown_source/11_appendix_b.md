---
created: 2026-12-11
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
status: draft
tags:
  - report
  - smart_buildings
  - appendix
---

## Appendix B: Iterative Exploration, Saturation Diagnostics, and Negative Results Ledger

Complementing the problem anatomy and offline-tuning audit in Appendix A, this appendix documents our exploratory linear-regression progression and early morning-recovery diagnostics. It also compiles a ledger of $19$ rejected hypotheses across the project.

### B.1 Exploratory Progression on the Linear-Regression Branch (`v6` to `V30`)

Before migrating to the semi-implicit heat-balance backbone [10], we ran controlled ablations on the open-source online RLS linear-regression controller [11] (`v6`, Public LB $0.00994$). Every modification was wrapped via inheritance and verified bit-exact (`np.array_equal` and trajectory SHA-256) against `v6` over all $8{,}640$ steps with all flags disabled. Table B1 reports per-scenario 30-day losses across ten training scenarios (`b1`–`b8` denote `building_train_1`–`8`, a 10-scenario training subset distinct from the six-scenario development suite).

**`v6` baseline.** Online RLS (forgetting factor $0.997$) over six features per zone with one-step grid dispatch achieves $0.009727$ mean loss across the ten training scenarios (Public LB $0.00994$).

**`+V23` (night and evening rules).** Adding night free-cooling flush, 18:55 evening boundary trim, and a $268\text{ K}$ weekend floor lowered the 10-scenario mean to $0.009548$ ($-1.84\%$; Public LB $0.00983$). Raising the weekend floor to an above-freezing $274\text{ K}$ ($+0.85^\circ\text{C}$) retained a $-1.52\%$ loss reduction, confirming most benefit came from night flush and evening trimming.

**`+V27a` (occupancy gating port).** Porting strict per-zone departure gating from [10] lowered the 10-scenario mean to $0.009340$ ($-3.98\%$ versus `v6`; Public LB $0.00975$).

**`+V30` (`OptStart`).** Replacing fixed 2-hour preheating with an online per-AHU warm-up rate estimator lowered the 10-scenario mean to $0.009269$ ($-4.71\%$ versus `v6`, unsubmitted). However, this gain required `os_min_obs=20` chosen after inspecting training runs. Under the unbiased default `os_min_obs=0`, early warm-up noise degraded loss by $+0.63\%$ over `V27a`, exposing cold-start selection bias.

**Table B1:** 30-day mean loss across $10$ training scenarios (`b1`–`b8` = `building_train_1`–`8`, distinct from Dev-6) on the exploratory linear-regression branch (`v6` to `V30`).

| Scenario (Building / Climate) | `v6` | `+V23` | `+V27a` | `+V30` (`min_obs=20`) | $\Delta$ (`V30` vs. `v6`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `b1 / fairbanks_1` | 0.008515 | 0.008256 | 0.008161 | 0.007977 | $-6.32\%$ |
| `b2 / denver_8` | 0.006127 | 0.006020 | 0.005600 | 0.005579 | $-8.94\%$ |
| `b2 / fairbanks_2` | 0.008568 | 0.008635 | 0.008378 | 0.008368 | $-2.33\%$ |
| `b4 / fairbanks_4` | 0.011035 | 0.010839 | 0.010485 | 0.010256 | $-7.06\%$ |
| `b5 / denver_3` | 0.007072 | 0.006853 | 0.006435 | 0.006401 | $-9.49\%$ |
| `b5 / phoenix_2` | 0.013561 | 0.012877 | 0.012798 | 0.012798 | $-5.63\%$ |
| `b7 / fairbanks_7` | 0.009184 | 0.009080 | 0.008814 | 0.008776 | $-4.44\%$ |
| `b7 / phoenix_3` | 0.016060 | 0.015800 | 0.015826 | 0.015826 | $-1.46\%$ |
| `b8 / atlanta_1` | 0.008657 | 0.008578 | 0.008318 | 0.008180 | $-5.51\%$ |
| `b8 / fairbanks_8` | 0.008488 | 0.008537 | 0.008586 | 0.008527 | $+0.46\%$ |
| **10-scenario mean** | **0.009727** | **0.009548** | **0.009340** | **0.009269** | **$-4.71\%$** |

### B.2 Morning Recovery Saturation Trap and Early Scheduler Autopsy

Early morning recovery prototypes exposed three failure modes that directly shaped Module 3 (C3) in Section 4.4. Table B2 compares key prototypes on `building_0502/fairbanks_1` and the development suite.

**Bisection recovery saturation trap.** A per-AHU two-state bisection scheduler enforcing comfort arrival at opening cut comfort penalty by $88.53\%$ to $91.06\%$ on the capacity-saturated Fairbanks diagnostic building (`building_0502/fairbanks_1`). It pulled worst occupied shortfall from $-14.20\text{ K}$ to $-6.98\text{ K}$. However, prolonged saturated boiler burn ($122$ saturated AHU starts) raised total loss by $+6.67\%$ to $+8.86\%$ ($+0.67\%$ on Dev-6 versus fair base `0.015545`). Worst-case latency also spiked to $438.80$–$450.51\text{ ms/step}$.

**Instant-boiler late-start prototype.** Omitting boiler warm-up lag and allowing $\ell = 0$ on cold mornings underestimated heating time. Relative to base [10], this raised total loss by $+7.89\%$ on the development suite ($+10.62\text{ pp}$ comfort) and $+19.60\%$ on `building_0502/fairbanks_1` (Public LB $0.00994$).

**Unguarded cooling-day scheduling.** Adding boiler tank inertia and $C_0 = 30{,}000\text{ W/K}$ fixed cold climates ($-2.36\%$ on `building_0502/fairbanks_1`). Yet leaving the scheduler active on warm climates degraded development-suite Phoenix by $+1.85\%$ and Singapore by $+2.42\%$ relative to Modules 1+2 + Hygiene. Adding the explicit cooling fallback ($T_{\text{oat},t} \ge 288.15\text{ K}$ or heat gap $\le 0.25\text{ K}$) eliminated every hot-climate regression and produced locked Module 3.

**Table B2:** Early morning recovery diagnostics on `building_0502/fairbanks_1` (`0502`) and the development suite (`Dev-6`, $n = 6$), relative to fair base [10] (`0.015545`). All `0502` comfort changes are relative percentages and all peak latencies are measured on `0502`.

| Prototype (Base Stack + Scheduler) | Dev-6 $\Delta$Loss | `0502` Loss ($\Delta$Loss) | `0502` $\Delta$Comfort | `0502` Peak ms | Failure Root Cause |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Base [10] | $+0.00\%$ | 0.05551 ($+0.00\%$) | $+0.00\%$ | 20.75 | Reference baseline |
| Base + Bisection recovery | -- | 0.05922 ($+6.67\%$) | $-91.06\%$ | 450.51 | Coil saturation ($122$ AHU starts); gas outweighs comfort |
| Early BMA + Bisection recovery | $+0.67\%$ | 0.06043 ($+8.86\%$) | $-88.53\%$ | 438.80 | Same saturation trap plus latency violation |
| Gated Mod. 1 + Instant-boiler Mod. 3 | $+7.89\%$ | 0.06639 ($+19.60\%$) | $+261.31\%$ | 49.79 | Missing boiler warm-up lag plus $\ell = 0$ cold starts |
| Mod. 1+2 + Hyg. + Locked Mod. 3 (shadow $0.50$) | **$-2.88\%$** | **0.05420 ($-2.36\%$)** | **$-45.65\%$** | **63.04** | Fixed via tank inertia, cold guard, and cooling fallback |

### B.3 Complete Negative Results Ledger

Table B3 compiles $19$ rejected hypotheses across exploratory linear-regression, RL and evolution strategies (ES), early multi-model, and final three-module campaigns (in addition to `os_min_obs=0` and unguarded cooling-day scheduling analyzed above).

**Table B3:** Negative results ledger ($19$ rejected hypotheses with quantitative evidence and physical or statistical root causes). Acronyms: AUC (area under the ROC curve), PPO (Proximal Policy Optimization).

| Experiment | Hypothesis / Mechanism | Quantitative Result | Physical / Statistical Root Cause |
| :--- | :--- | :--- | :--- |
| Passive Occ. Probe | Infer zone occupancy from passive PI telemetry | AUC $0.479$–$0.587$; top-1 zone acc. $3.1\%$–$3.4\%$ | Unexcited drift indistinguishable from ambient load |
| `V7–V9` Sweeps | Univariate sweeps of `v6` constants on training scenarios | `water=315 K`: $+20.08\%$; `recirc=1.0`: $+127.6\%$ | Starves reheat capacity or distorts flow/clamp balance |
| `V16/V24` ES | Evolution strategies on 3-scenario train subset | `V24`: train $-0.28\%$, held-out $+0.62\%$ (worst $+3.84\%$); `V16`: LB $0.00998$ | Severe climate overfitting to training subset |
| PPO / Residual RL | Direct or residual RL over hybrid HVAC actions | Base physics wins by $10.6\%$–$34.8\%$ locally; Round 2 Residual-PPO LB $0.01109$ [22] | High variance from 24 h lag, CPU rollout bottleneck, topology shift |
| `V25` Soft Release | Probabilistic setback scaled by occupancy prob. | $+3.31\%$ local (at $94\%$ precision); LB $0.01036$ | Quadratic $>5\text{ K}$ cliff makes 1 false release cost $15$–$20\times$ 1 true release |
| Plackett-Burman | 12-run linear screening of 8 controller knobs | $0/12$ beat `V23`; screening pass 2 $+0.93\%$ to $+5.66\%$ | Nonlinear climate-by-parameter interactions |
| `ret_flow` feature | Add return-air flow regressor to `v6` RLS | $+0.635\%$ vs. `v6` on `denver_5`; higher OOD RMSE | Multicollinearity with supply flow inflates early variance |
| `rls_ff` tuning | Longer RLS memory ($0.998$ / $0.999$) on `v6` | $+0.62\%$ / $+0.12\%$ vs. `v6` across 3 eval windows | Slower load tracking; no benefit |
| `bias_res_clip` | Widen residual clip on `v6` RLS bias update | $+1.43\%$ to $+3.75\%$ vs. `v6`; morning overshoot | Transient sensor spikes corrupt baseline thermal bias |
| `V21` 2-Step Lookahead | 2-step lookahead grid planner on `v6` | $+0.01\%$ to $+0.22\%$ vs. `v6`; higher CPU | 10-min horizon still shorter than slab inertia |
| Large-Bldg Policy | Zone policy tuned on large unseen building (`0504`) | $-7.31\%$ train (`0504`) $\to +4.65\%$ OOD (`0500`) | Overfits building-specific duct and zone geometry |
| Mod. 1: Raw 2-State RLS | Unregularized 2-state RLS without area scaling | `0502`: $+0.64\%$ vs. no-occ base; RMSE $0.0806\text{ K}$ | Unregularized drift on large zones and unseen building `0502` |
| Mod. 2: Coupled $j=2$ Occ. | Coupled $j = 2$ Kalman residual for occupancy | $0/0/9$ ($p_{\text{sign}} = 0.0039$); SNR $-54\%$ ($14.24 \to 6.60$) | State absorption masks $70\text{ W}$ occupant step |
| Mod. 3: Bisection v1 | Two-state bisection enforcing opening comfort | $+0.67\%$ Dev-6; $+8.86\%$ `0502`; $438.8\text{ ms}$ | Saturation trap: peak gas outweighs comfort savings |
| Mod. 1: Exog. Heat Lag | Orthogonalized lagged heating power in $j = 2$ | `0502` RMSE $+1.14\%$; Dev-6 $-0.01\%$ (vs. Joseph gating) | Filtered $T_{m,z,t}$ already captures thermal lag |
| Mod. 3: Instant-Boiler | Instant-boiler scheduler allowing $\ell = 0$ | $+7.89\%$ Dev-6; $+19.60\%$ `0502`; LB $0.00994$ | Underestimated warm-up lag triggers comfort cliff |
| Mod. 2: $7.0\text{ K}$ Cold Cap | Deeper $7.0\text{ K}$ cold-side occupancy release | Dev-6 $-0.008\%$ vs. $5.0\text{ K}$; lower precision | Negligible gain past $5.0\text{ K}$ quadratic penalty knee |
| Mod. 1: Looser ACI $0.07$ | $\alpha_{\text{aci}} = 0.07$ without $\sigma_{\text{BMA}}$ floor | $-0.03\%$ Dev-6; $+0.06\%$ `0502` (vs. Mod. 1+2+Hyg.) | Inside switching noise; weaker tail protection |
| Boiler OAR Curve | Outdoor-air reset curve on active boiler temp. | $-0.04\%$ Dev-6; $-0.001\%$ `0502` (vs. Mod. 1+2+Hyg.) | Inside switching noise; unnecessary complexity |
