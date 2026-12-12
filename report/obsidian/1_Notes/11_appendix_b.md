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

Complementing the problem anatomy and offline-tuning audit in Appendix A, this appendix documents our exploratory progression on the linear-regression baseline, early morning-recovery saturation diagnostics, and the complete ledger of all $19$ rejected hypotheses across the project.

### B.1 Exploratory Progression on the Linear-Regression Branch (`v6` to `V30`)

Before migrating to the semi-implicit heat-balance backbone [10], we ran controlled ablations on the open-source online RLS linear-regression controller [11] (`v6`, Public LB $0.00994$). Every modification was wrapped via inheritance and verified bit-exact (`np.array_equal` and trajectory SHA-256) against `v6` over all $8{,}640$ steps with all flags disabled. Table B1 reports per-scenario 30-day losses across all ten training scenarios.

1. **`v6` baseline:** Online RLS (forgetting factor $0.997$) over six features per zone with one-step grid dispatch; 10-scenario mean loss $0.009727$ (Public LB $0.00994$).
2. **`+H2` (`V23`):** Added night free-cooling flush, 18:55 evening boundary trim, and a $268\text{ K}$ weekend floor, reducing 10-scenario mean to $0.009548$ ($-1.84\%$; Public LB $0.00983$). Raising the weekend floor to a freeze-safe $274\text{ K}$ retained $-1.52\%$ of the gain, confirming most benefit came from night flush and evening trimming.
3. **`+V27a` (occupancy gating port):** Ported strict per-zone departure gating from [10], lowering 10-scenario mean to $0.009340$ ($-3.98\%$ vs. `v6`; Public LB $0.00975$).
4. **`+V30` (`OptStart`):** Replaced fixed 2-hour preheating with an online per-AHU warm-up rate estimator, lowering 10-scenario mean to $0.009269$ ($-4.71\%$ vs. `v6`, unsubmitted). However, this gain required `os_min_obs=20` chosen after inspecting training runs; under the unbiased default `os_min_obs=0`, early warm-up noise degraded loss by $+0.63\%$ over `V27a`, exposing cold-start selection bias.

**Table B1:** 30-day mean loss across $10$ training scenarios on the exploratory linear-regression branch (`v6` to `V30`).

| Scenario (Building / Climate) | `v6` | `+H2` (`V23`) | `+V27a` | `+V30` (`min_obs=20`) | $\Delta$ (`V30` vs. `v6`) |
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

Early morning recovery prototypes exposed three failure modes that directly shaped Module 3 in Section 4.4; Table B2 compares all variants on `building_0502/fairbanks_1` and the development suite.

1. **Bisection recovery saturation trap (`Module 3 bisection v1`):** A per-AHU two-state bisection scheduler enforcing comfort arrival at opening reduced comfort penalty by $88.53\%$ to $91.06\%$ on the capacity-saturated Fairbanks diagnostic building (`building_0502/fairbanks_1`), pulling worst occupied shortfall from $-14.20\text{ K}$ to $-6.98\text{ K}$. However, prolonged saturated boiler burn (`122` saturated starts) raised total loss by $+6.67\%$ to $+8.86\%$ ($+0.33\%$ on the development suite) and spiked worst-case latency to $438.80\text{ ms/step}$.
2. **Instant-boiler late-start prototype (`L3a_v2`):** Omitting boiler warm-up lag and allowing $\ell = 0$ on cold mornings underestimated heating time, raising total loss relative to base [10] by $+7.89\%$ on the development suite ($+10.62\text{ pp}$ comfort) and $+19.60\%$ on `building_0502/fairbanks_1` (Public LB $0.00994$).
3. **Unguarded cooling-day scheduling (`L3a_v3` before fallback fix):** Adding boiler tank inertia and $C_0 = 30{,}000\text{ W/K}$ fixed cold climates ($-2.36\%$ on `building_0502/fairbanks_1`), but leaving the scheduler active on warm climates degraded Phoenix by $+1.85\%$ and Singapore by $+2.42\%$ relative to Modules 1+2 with Hygiene. Adding the explicit cooling fallback ($T_{\text{oat},t} \ge 288.15\text{ K}$ or heat gap $\le 0.25\text{ K}$) eliminated all hot-climate regressions and produced locked Module 3.

**Table B2:** Early morning recovery diagnostics on `building_0502/fairbanks_1` (`0502`) and the development suite (`Dev-6`, $n = 6$), relative to base [10]. All `0502` comfort changes are relative percentages and all peak latencies are measured on `0502`.

| Early Prototype | Dev-6 $\Delta$Loss | `0502` Loss ($\Delta$Loss) | `0502` $\Delta$Comfort | `0502` Peak ms | Failure Root Cause |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Base [10] | $+0.00\%$ | 0.05551 ($+0.00\%$) | $+0.00\%$ | 20.75 | Reference baseline |
| Bisection recovery (`base+bisect`) | -- | 0.05922 ($+6.67\%$) | $-91.06\%$ | 438.80 | Coil saturation (`122` starts); gas/carbon outweigh comfort |
| Bisection recovery (`bma+bisect`) | $+0.33\%$ | 0.06043 ($+8.86\%$) | $-88.53\%$ | 438.80 | Same saturation trap plus latency violation |
| Instant-boiler `L3a_v2` | $+7.89\%$ | 0.06639 ($+19.60\%$) | $+261.31\%$ | 49.79 | Missing boiler warm-up lag plus $\ell = 0$ cold starts |
| Locked Module 3 (`20_l3a_v3_fix`) | **$-2.88\%$** | **0.05420 ($-2.36\%$)** | **$-45.65\%$** | **63.04** | Fixed via tank inertia, cold guard, and cooling fallback |

### B.3 Complete Negative Results Ledger

Table B3 compiles all $19$ rejected experiments across exploratory linear-regression, RL/ES, early multi-model, and final three-module campaigns.

**Table B3:** Complete negative results ledger ($19$ rejected hypotheses with quantitative evidence and physical or statistical root causes).

| Experiment | Hypothesis / Mechanism | Quantitative Result | Physical / Statistical Root Cause |
| :--- | :--- | :--- | :--- |
| `E0` Passive Occ. | Infer zone occupancy from passive PI telemetry | AUC $0.479$–$0.587$; top-1 $3.1\%$–$3.4\%$ | Unexcited drift indistinguishable from ambient load |
| `V7–V9` Sweeps | Univariate/grid sweeps of `v6` constants | `water=315 K`: $+20.08\%$; `recirc=1.0`: $+127.6\%$ | Starves reheat capacity or hits simulator clamps |
| `V16/V20/V24` ES | Evolution Strategies on 3-scenario train subset | Train $-0.28\%$, held-out $+0.62\%$ (worst $+3.84\%$); LB $0.00998$ | Severe climate overfitting to training subset |
| `PPO` / Residual RL | Direct or residual RL over hybrid HVAC actions | Base physics wins by $10.6\%$–$34.8\%$; Round 2 RL ref $0.01109$ [2] | High variance from 24 h lag, CPU rollout bottleneck, topology shift |
| `V25` Soft Release | Probabilistic setback scaled by occupancy prob. | $+3.31\%$ local; LB $0.01036$ (at $94\%$ precision) | Quadratic $>5\text{ K}$ cliff makes 1 false release cost $15$–$20\times$ 1 true release |
| Plackett-Burman | 12-run linear screening of 8 controller knobs | $0/12$ beat `H2`; round 2 $+0.93\%$ to $+5.66\%$ | Nonlinear climate-by-parameter interactions |
| `ret_flow` feature | Add return-air flow regressor to `v6` RLS | $+0.635\%$ on `denver_5`; higher OOD RMSE | Multicollinearity with supply flow inflates early variance |
| `rls_ff` tuning | Longer RLS memory ($0.998$ / $0.999$) | $+0.62\%$ / $+0.12\%$ across 3 windows | Slower load tracking; no benefit |
| `bias_res_clip` | Widen residual clip on RLS bias update | $+1.43\%$ to $+3.75\%$; morning overshoot | Transient sensor spikes corrupt baseline thermal bias |
| `V21` $H = 2$ | 2-step lookahead grid planner on `v6` | $+0.01\%$ to $+0.22\%$; higher CPU | 10-min horizon still shorter than slab inertia |
| `05_large_bldg` | Zone policy tuned on large buildings (`0504`) | $-7.31\%$ train $\to +4.65\%$ OOD (`0500`) | Overfits building-specific duct and zone geometry |
| `p1_rls2_raw` | Unregularized 2-state RLS without area scaling | `0502`: $+0.64\%$ loss; RMSE $0.0806\text{ K}$ | High parameter variance in small low-inertia zones |
| `p2_kalman_occ` | Coupled $j = 2$ Kalman residual for occupancy | $0/0/9$ ($p = 0.0039$); SNR $-54\%$ ($14.24 \to 6.60$) | State absorption masks $70\text{ W}$ occupant step |
| `Module 3 bisection v1` | Two-state bisection enforcing opening comfort | $+0.33\%$ Dev-6; $+8.86\%$ `0502`; $438.8\text{ ms}$ | Saturation trap: peak gas outweighs comfort savings |
| `L1a` Exog. Lag | Orthogonalized lagged heating power in $j = 2$ | `0502` RMSE $+1.14\%$; Dev-6 closed-loop $-0.01\%$ | Filtered $T_{m,z,t}$ already captures thermal lag |
| `L3a_v2` Late-Start | Instant-boiler scheduler allowing $\ell = 0$ | $+7.89\%$ Dev-6; $+19.60\%$ `0502`; LB $0.00994$ | Underestimated warm-up lag triggers comfort cliff |
| `L2b` $7.0\text{ K}$ Cap | Deeper $7.0\text{ K}$ cold-side occupancy release | $-0.008\%$ vs. $5.0\text{ K}$; lower precision | Negligible gain past $5.0\text{ K}$ quadratic penalty knee |
| Looser `ACI 0.07` | $\alpha_{\text{aci}} = 0.07$ without $\sigma_{\text{BMA}}$ floor | $-0.03\%$ Dev-6; $+0.06\%$ `0502` (vs. Mod. 1+2+Hyg.) | Inside switching noise; weaker tail protection |
| `OAR` Water Curve | Outdoor-air reset curve on active boiler temp. | $-0.04\%$ Dev-6; $-0.001\%$ `0502` (vs. Mod. 1+2+Hyg.) | Inside switching noise; unnecessary complexity |
