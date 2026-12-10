# Appendices: Scale-Adaptive Decoupled Dual-Observer Control for Zero-Shot Multi-Building HVAC

Companion technical appendices to the main report (repository commit `ec68a62`).

## Appendix A: Implementation Details, Action Mapping, Latency, and Hyperparameters

### A.1 Action Space Ranges and Physical Clamps

All policies interface with the SBSim environment through normalized continuous actions in $[-1, 1]$ and binary discrete AHU enable flags in $\{0, 1\}$, decoded via affine bounds from `action_normalization_metadata`. Table A1 summarizes the control parameters; the native actuator ranges and safety clamps enforced by the physics-inversion dispatcher (`common/nmindui_base.py`) are:

- **AHU Supply Air Temperature (`SAT`):** native $[285, 305]\text{ K}$, discretized over the 10-point grid $\{285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0\}\text{ K}$.
- **AHU Static Pressure (`P`):** native $[0, 2000]\text{ Pa}$, clamped to $P \ge 200\text{ Pa}$ whenever the AHU is enabled, searched over $\{200, 260, 340, 450, 600, 800, 1100, 1500, 2000\}\text{ Pa}$.
- **AHU Recirculation Fraction (`recirc`):** native $[0, 1]$, clamped to $\le 0.70$ to satisfy minimum outdoor-air ventilation requirements, searched over $\{0.70, 0.50, 0.25, 0.0\}$.
- **Boiler Hot-Water Supply Temperature ($T_w$):** native $[310, 350]\text{ K}$ (idle $310\text{ K}$, active $332\text{ K}$, boost $350\text{ K}$).
- **Hot-Water Differential Pressure ($\Delta P_w$):** native $[0, 20]\text{ bar}$ (set for the coil with the largest demand).
- **Zone VAV Damper (`damper`):** native $[0, 1]$, clamped to $\ge 0.10$ on active AHUs to prevent airflow starvation.
- **Zone Reheat Valve (`reheat`):** native $[0, 1]$, continuous closed-form allocation subject to boiler capacity.

### A.2 Sensor Latency Verification

Empirical probing (`research_plan/tools/e0_detect.py`) establishes two distinct telemetry latencies that govern observer alignment:

1. **Building-level occupancy counter (`num_occupants`):** Cross-correlation against the simulator's internal ground-truth occupancy trajectory yields a lag-1 Pearson correlation of $r = 1.0000$ (one 5-minute simulator step). Combined with one step of policy-side buffer alignment before computing innovation deltas, the effective total latency from an occupancy transition to a zone-level attribution decision is **2 steps (10 minutes)**.
2. **Zone air temperature (`zone_air_temperature_sensor`):** Exhibits a **1-action lag**: the temperature observed at step $k$ reflects the thermal response to the HVAC action applied at step $k-1$. All regressors in $M_2$, $M_3$ MAP-RLS, and the $2\times 2$ Kalman filter align $(T_{z,k} - T_{z,k-1})$ against the applied heat flux $\hat{q}_{z,k-1}$.

### A.3 Complete Hyperparameter Specification

Table A1 compiles every hyperparameter across $M_2$, $M_3$ MAP-RLS, the $2\times 2$ Kalman filter, Online Prequential BMA, Joseph Selective-Channel updates, Adaptive Conformal Inference (ACI), L2a/L2b occupancy modules, and H1–H3 hygiene rules.

**Table A1:** Complete hyperparameter specification for `ScaleAdaptive2StatePolicy` and Direction B extensions (commit `ec68a62`).

| Module | Parameter / Symbol | Value / Specification |
| :--- | :--- | :--- |
| M2 Canonical | `ZONE_J_PER_M2K`, `MASS_W_PER_M2K` | $3620\text{ J/(m}^2\text{K)}$, $8.0\text{ W/(m}^2\text{K)}$ |
| M2 Canonical | `MASS_RATE`, `DISTURBANCE_RATE`, `GAIN_RATE` | $0.022$, $0.50$, $0.04$ |
| M2 Canonical | `BASE_MARGIN`, `MARGIN_SIGMA`, `MAX_MARGIN` | $0.06\text{ K}$, $2.5$, $0.50\text{ K}$ |
| M3 MAP-RLS | Base prior covariance $P_{\text{base}}$ | $\mathrm{diag}(0.12 g_0^2,\, 0.05,\, 0.04,\, 0.05,\, 0.04)$ |
| M3 MAP-RLS | Forgetting factor $\lambda_{\text{rls}}$ | $0.996$ (conditional on active excitation) |
| M3 MAP-RLS | Area-scaled ridge $\rho_{\text{base}}$ | $0.0010$ (OOD default) / $0.0003$ (`NB5a` best) |
| M3 MAP-RLS | Mass-coupling rates $\alpha_m$, $\alpha_{me}$ | $0.018$, $0.0025$ |
| M3 MAP-RLS | Parameter box clips | $g \in [0.25, 3.5] g_0$; $a_m \in [0.005, 0.35]$; $a_e \in [0, 0.08]$ |
| $2\times 2$ Kalman | Process noise $Q_{\text{kf}}$, measurement noise $R_{\text{kf}}$ | $Q_{\text{kf}} = \mathrm{diag}(0.04^2, 0.06^2)$, $R_{\text{kf}} = 0.03^2\text{ K}^2$ |
| $2\times 2$ Kalman | Initial covariance $P_{\text{kf},0}$ | $\mathrm{diag}(0.04, 1.5)\text{ K}^2$ |
| Online BMA | Temperature $T_{\text{bma}}$, EMA decay $\beta_{\text{bma}}$ | $T_{\text{bma}} = 2.0$, $\beta_{\text{bma}} = 0.04$ |
| Online BMA | Posterior weight bounds $[w_{\min}, w_{\max}]$ | $[0.05, 0.95]$ (blended in physical $g\cdot\text{tie}$, $g\cdot\text{pull}$ domain) |
| Joseph Selective | Active channel excitation threshold | $\lvert x_j\rvert > 0.05$ (per regressor channel $j$) |
| Joseph Selective | Mode-transition window, variance cap | $6$ steps ($30\text{ min}$), $P_{jj} < 10.0$ (Joseph PSD form) |
| ACI Margins | Target miscoverage $\alpha_q$, step size $\eta_q$ | $\alpha_q = 0.04$, $\eta_q = 0.015$ |
| ACI Margins | Initial quantile $q_0$, clip range | $q_0 = 0.08\text{ K}$, $q_t \in [0.02, 0.50]\text{ K}$ |
| ACI Margins | Directional weights (heating / cooling) | $(0.25, 0.50)$ / $(0.50, 0.25)$ (warm / cold side) |
| L2a / L2b Occ. | Holiday detection window $k_{\text{holiday}}$ | $k \in [6, 36]$ steps ($0.5$–$3.0\text{ h}$ post-schedule start) |
| L2a / L2b Occ. | Cold-side release setback `OCC_RELEASE_COLD` | $5.0\text{ K}$ (vs. $3.0\text{ K}$ in `nmindui_orig`; $7.0\text{ K}$ rejected) |
| H1–H3 Hygiene | `H1`: Electricity-to-gas ratio `ELECTRIC_WEIGHT` | $2.20$ (true simulator ratio $2.10$–$2.34$) |
| H1–H3 Hygiene | `H2`: End-of-day heating trim | 18:55 local time ($5\text{ min}$ before schedule end) |
| H1–H3 Hygiene | `H3`: Night-flush free cooling | 4 guards: unoccupied, $T_{\text{out}} < \bar{T}_z - 3.22\text{ K}$, warm zone ($T_z > T_{\text{comf,lo}} + 1.0\text{ K}$), damper cap |

### A.4 Unit and Invariant Verification Suites

All architectural invariants are enforced by two automated pytest suites run on commit `ec68a62`:

- `tests/test_pillars_v2.py` (**12 unit tests**): verifies $M_2$-only bit-exact parity with `nmindui_orig`, scale-adaptive MAP-RLS prior scaling across small/large zones, $2\times 2$ Kalman PSD covariance preservation, Online BMA weight monotonicity under synthetic RMSE separation, and Decoupled Dual-Observer isolation (`occ_innov_source="m2_slow"`).
- `tests/test_direction_b.py` (**9 invariant suites, (a)–(i)**): (a) bit-exact OFF parity verified by SHA-256 over full action trajectories; (b) 500-step zero idle drift ($0.0\text{ K}$) and strict positive semi-definiteness of Joseph selective-channel covariance; (c) exogenous lag regressor alignment math; (d) ACI quantile update and scope isolation (active occupied zones only); (e) `m2_slow` bit-invariance under regime switching to $< 10^{-14}$; (f)–(h) L2a holiday confirmation, L2b setback clamping, and H1–H3 guard logic; and (i) parallel worker pool `run_jobs` drain and deterministic manifest ordering.

### A.5 Selective-Channel MAP-RLS Update (main text Section 4.2)

Let $m_z \in \{0,1\}^5$ mark the regressors updated at step $t$, $\tilde x_z = m_z \odot x_z$ and $\hat\theta_z = \theta_z + K_z e^{(3)}_{z,t}$:

$$
\begin{aligned}
m_{z,j} &= \mathbb{I}(\lvert x_{z,j}\rvert > 0.05)\ (j \le 2), \qquad m_{z,3} = 1\ (\rho_{z,3} = 0), \qquad m_{z,4} = \mathbb{I}(\Delta t_{\text{trans}} \le 6), \\
\tilde p_z &= m_z \odot (P_z \tilde x_z), \qquad K_z = \frac{\tilde p_z}{1 + \tilde x_z^\top \tilde p_z}, \qquad \theta_z^{+} = \hat\theta_z - (m_z \odot \rho_z) \odot (\hat\theta_z - \theta_{0,z}).
\end{aligned} \tag{A1}
$$

The covariance uses the symmetrized Joseph form with $L_z = I - K_z \tilde x_z^\top$ and $M_z = L_z P_z L_z^\top + K_z K_z^\top$, followed by capped forgetting on active diagonal entries only ($P^{+}_{z,ij} = P^{\text{post}}_{z,ij}$ for $i \ne j$):

$$
P^{\text{post}}_z = \tfrac{1}{2}\big(M_z + M_z^\top\big), \qquad P^{+}_{z,jj} = \min\Big(10,\ P^{\text{post}}_{z,jj} + m_{z,j}\,\tfrac{1-\lambda}{\lambda}\,P^{\text{post}}_{z,jj}\Big). \tag{A2}
$$

Inactive parameters and their variances are left unchanged ($\Delta\theta_{z,j} = 0$, $\Delta P_{z,jj} = 0$), and $P_z$ stays exactly symmetric and positive semi-definite.

### A.6 Per-Step Algorithm

**Algorithm 1** (per step). *Input:* observation $o_t$, last applied $(G, Q)$, eligibility $\mathcal{E}_{t-1}$. *Output:* action $a_t$.

```text
1: Compute innovations of M2, M3, BMA and of the shadow observer
2: Update the M2 mass filter and the shadow M2 observer independently
3: Form channel mask m_z; update M3 by selective-channel MAP-RLS (Eqs. A1-A2)
4: Kalman predict/update of (T_a, T_m) for M3
5: Update prequential MSEs, BMA weights (main Eq. 3) and blended (g, tie, pull) (main Eq. 4)
6: If E_{t-1,z} = 1 (occupied, not released, not holiday, not preheat): update ACI quantiles (main Eq. 6)
7: Update holiday test (main Eq. 5) and departure crediting from shadow innovations only
8: Compute margins (main Eq. 6) and target bands, with the 5 K setback cap and H1-H3
9: For each AHU: closed-form dispatch over the 360-point grid + off
10: Store eligibility E_t and the applied (G_t, Q_t) for step t+1
```

## Appendix B: Audit of 23 CMA-ES Constants (`RegimeHBD`) and Proof of Mild-Regime Lock

### B.1 Five-Group Decomposition of `alifeofavibecoder` (`RegimeHBD`)

The public leaderboard checkpoint `alifeofavibecoder` (Public LB $0.00946$, Apache-2.0 fork of `elreyleon` V10) preserves the exact control algorithm of `nmindui_orig` ($0.00953$) while applying offline CMA-ES optimization to 23 scalar class constants, split into a `mild` and `cold` parameter set switched by a 24-hour exponential moving average (EMA) of outdoor air temperature at threshold $-16^\circ\text{C}$ ($257.15\text{ K}$) with $4\text{ K}$ hysteresis ($\pm 2\text{ K}$). Table A2 partitions all 23 constants into five physical groups (G1–G5). Notably, 19 constants are identical between `mild` and `cold`, only the 4 `LEAD_*` pre-conditioning constants differ across regimes, and 2 constants in G4 (`SETBACK_COLD`, `SETBACK_WARM`) are **dead code** in unoccupied night-float operation because AHUs shut down entirely when idle.

**Table A2:** Complete audit of all 23 CMA-ES constants in `RegimeHBD` (`alifeofavibecoder`) vs. `nmindui_orig`, partitioned into five physical groups (G1–G5). Regime switching uses a 24 h outdoor EMA at $-16^\circ\text{C}$ with $4\text{ K}$ hysteresis.

| Grp | Constant Name | `nmindui` | `mild` | `cold` | Physical Role / Audit Note |
| :---: | :--- | ---: | ---: | ---: | :--- |
| G1 | `BASE_MARGIN` | 0.060 | 0.000 | 0.000 | Zeroed static comfort buffer (OOD risk) |
| G1 | `MARGIN_SIGMA` | 2.500 | 1.373 | 1.373 | Halved innovation-scaled safety margin |
| G1 | `MAX_MARGIN` | 0.500 | 0.366 | 0.366 | Tightened upper comfort margin cap |
| G1 | `ELECTRIC_WEIGHT` | 1.900 | 2.232 | 2.232 | Closer to true elec./gas ratio ($2.10$–$2.34$) |
| G1 | `COMFORT_W_PER_K` | 30000 | 34146 | 34146 | Marginal comfort-vs-energy trade-off |
| G2 | `ZONE_J_PER_M2K` | 3620.0 | 3892.3 | 3892.3 | Air thermal capacity prior |
| G2 | `MASS_W_PER_M2K` | 8.000 | 12.469 | 12.469 | Air-to-slab coupling prior |
| G2 | `MASS_RATE` | 0.022 | 0.0260 | 0.0260 | Slab state decay rate |
| G2 | `DISTURBANCE_RATE` | 0.500 | 0.8471 | 0.8471 | Aggressive disturbance tracking (hurts occ. SNR) |
| G2 | `GAIN_RATE` | 0.040 | 0.0434 | 0.0434 | Online gain adaptation step size |
| G2 | `GAIN_STEP_W_PER_M2` | 8.000 | 6.290 | 6.290 | Schedule-step internal gain prior |
| G3 | `EMPTY_CONFIRM_HOURS` | 1.000 | 0.250 | 0.250 | Faster empty-zone release ($15\text{ min}$ vs. $60\text{ min}$) |
| G3 | `OCC_RELEASE_COLD` | 3.000 | 7.150 | 7.150 | Deeper heating setback on released zones |
| G3 | `OCC_RELEASE_WARM` | 10.000 | 10.464 | 10.464 | Cooling setback on released zones |
| G4 | `HOT_WATER_ACTIVE` | 332.0 | 319.85 | 319.85 | Lower active boiler supply temperature |
| G4 | `HOT_WATER_IDLE` | 310.0 | 313.51 | 313.51 | Slightly elevated idle boiler temperature |
| G4 | `HOT_WATER_BOOST` | 350.0 | 350.00 | 350.00 | Unchanged peak boiler boost ceiling |
| G4 | `SETBACK_COLD`† | 12.00 | 13.20 | 13.20 | *Dead parameter* (idle AHUs float freely) |
| G4 | `SETBACK_WARM`† | 10.00 | 12.41 | 12.41 | *Dead parameter* (idle AHUs float freely) |
| G5 | `LEAD_BASE_HOURS` | 0.200 | 0.1378 | 0.200 | Regime-split base morning pre-heat lead |
| G5 | `LEAD_HOURS_PER_K` | 0.110 | 0.0000 | 0.110 | Zeroed temperature-gap slope in `mild` |
| G5 | `LEAD_MIN_HOURS` | 0.500 | 0.7458 | 0.500 | Lower clip ($44.75\text{ min}$ lock in `mild`) |
| G5 | `LEAD_MAX_HOURS` | 3.000 | 4.1279 | 3.000 | Upper clip (unreachable in `mild`) |

*†Dead code in default free-float night mode; 2 of 23 CMA-ES dimensions have zero effect on trajectory.*

### B.2 Mathematical Proof of the 44.75-Minute Mild-Regime Pre-Heat Lock

In `HeatBalanceDispatchPolicy`, the morning pre-conditioning lead time $L$ (in hours) is computed from the worst-case zone temperature deficit $\text{gap} \ge 0$ and the online adaptive lead multiplier $s_{\text{lead}} \in [0.5, 4.0]$ via:

$$
L = \operatorname{clip}\Bigl(\bigl(\text{LEAD\_BASE\_HOURS} + \text{LEAD\_HOURS\_PER\_K}\cdot\max(\text{gap}, 0)\bigr)\cdot s_{\text{lead}},\; \text{LEAD\_MIN\_HOURS},\; \text{LEAD\_MAX\_HOURS}\Bigr).
$$

Under the CMA-ES `mild` constants ($\text{LEAD\_BASE\_HOURS} = 0.13784$, $\text{LEAD\_HOURS\_PER\_K} = 0.0$, $\text{LEAD\_MIN\_HOURS} = 0.74577\text{ h}$) and the hard upper bound $s_{\text{lead}} \le 4.0$:

$$
\begin{aligned}
(0.13784 + 0\cdot\max(\text{gap}, 0))\cdot s_{\text{lead}} &\le 0.13784 \times 4.0 = 0.55136\text{ h} \\
&< 0.74577\text{ h} = \text{LEAD\_MIN\_HOURS}.
\end{aligned}
$$

Consequently, the clip operator binds identically at its lower bound for *every* temperature gap and *every* building thermal mass whenever the outdoor EMA exceeds $-16^\circ\text{C}$, locking morning pre-heating to a rigid constant $L \equiv 0.74577\text{ h} = 44.75\text{ min}$ and rendering `LEAD_MAX_HOURS` unreachable. On unseen OOD-12 buildings with high thermal inertia in moderate/cold climates (e.g., Minneapolis, Denver), this hard lock causes late morning recovery and drives the $+2.64\%$ comfort-penalty explosion reported in Section 6.1 of the [Main Report](./NEURIPS2026_REPORT.md).

## Appendix C: Pillar 3 Bisection Recovery Scheduler and Saturation Diagnostics

### C.1 Two-State Bisection Recovery Algorithm

To test whether physics-based morning recovery planning can overcome the fixed lead-time heuristic in extreme cold, we implemented a 2-state bisection scheduler (`Pillar 3`, `common/pillars_policy.py`) per AHU. Given the current air-and-mass state $(\hat{T}_{z}, \hat{T}_{m,z})$ from the $2\times 2$ Kalman filter and the learned MAP-RLS dynamics, the scheduler searches for the latest start step $k_{\text{start}}$ prior to occupancy onset $k_{\text{occ}}$ such that forward rollout reaches $T_{\text{low}}$ by $k_{\text{occ}}$ under three trajectory templates:

1. `linear`: linear temperature ramp from $\hat{T}_z(k)$ to $T_{\text{low}}$ over the remaining steps $k_{\text{occ}} - k$.
2. `cap`: immediate step target to $T_{\text{low}}$ at full AHU/boiler heating capacity.
3. `two_stage`: pre-warm to $\min(T_{\text{low}} - 3.5\text{ K},\, \max(T_{\text{floor}} + 4.0\text{ K},\, 287.15\text{ K}))$ for the first $60\%$ of the recovery window, followed by full pull to $T_{\text{low}}$.

Each candidate start time is evaluated via bisection over the pre-occupancy horizon, selecting the lowest estimated energy+comfort rollout cost, with plans cached for 30 minutes (6 steps) to amortize compute.

### C.2 Stage 2 Saturation Trap and Reward Misalignment Diagnostics

Table A3 summarizes Stage 2 evaluation across three extreme-cold scenarios and the unseen synthetic building `building_0502/fairbanks_1`. Although Pillar 3 reduces comfort penalty by $88.53\%$–$91.06\%$, total loss *worsens* by $+6.67\%$ to $+8.86\%$ because boiler and reheat capacity saturate (`sat_starts` $= 122$), forcing prolonged peak gas burn whose energy and carbon penalties outweigh the quadratic comfort savings under the $0.6 / 0.2 / 0.2$ objective. Moreover, worst-case per-step latency spikes to $438.80\text{ ms}$ during uncached bisection calls, violating the $10\text{ ms/step}$ real-time budget. Pillar 3 was therefore excluded from the final submission architecture.

**Table A3:** Stage 2 Pillar 3 bisection recovery diagnostics on extreme-cold scenarios and `building_0502/fairbanks_1`. Despite $\sim 90\%$ comfort reduction, heating saturation drives net total loss degradation.

| Variant | Total Loss ($\downarrow$) | $\Delta$Loss | $\Delta$Comfort | `sat_starts` | Max ms/step | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `05_nmindui_base` | 0.055513 | $+0.00\%$ | $+0.00\%$ | 0 | $<10.0$ | Baseline |
| `08b_nm_plus_p3` | 0.059215 | $+6.67\%$ | $-91.06\%$ | 122 | 438.80 | Rejected (saturation) |
| `08_plus_p3_rec` | 0.060434 | $+8.86\%$ | $-88.53\%$ | 122 | 438.80 | Rejected (saturation) |

## Appendix D: Linear-Regression Evolution (`v6` → `V30`) and Negative Results Ledger

### D.1 Bit-Exact Progression on the Linear-Regression Branch

Prior to adopting the physics-inversion heat-balance backbone, we conducted a controlled ablation series on the open-source online RLS linear-regression controller (`v6`, `AdaptiveHVACPolicy`, Public LB $0.00994$). Every modification was wrapped via inheritance (`KnobPolicy`) and verified bit-exact (`np.array_equal` and trajectory SHA-256) against `v6` with all switches disabled over all $8{,}640$ steps:

- **`v6` (baseline):** 10-scenario local mean loss $0.009727$ (Public LB $0.00994$).
- **`+H2` (`V23`):** adds night-flush free cooling, 18:55 early heating trim, and weekend floor reduction ($268\text{ K}$). Local mean drops to $0.009548$ ($-1.84\%$; Public LB $0.00983$). Raising the weekend floor to a freeze-safe $274\text{ K}$ retains $-1.52\%$ of the gain.
- **`+V27a` (StrictSense port):** ports per-zone occupancy gating from `nmindui`, reducing local mean to $0.009340$ ($-3.98\%$ vs. `v6`; Public LB $0.00975$).
- **`+V30 OptStart`:** adaptive per-AHU warm-up rate estimator lowers local mean to $0.009269$ ($-4.71\%$ vs. `v6`). However, this gain requires `os_min_obs=20`; with the unbiased default `os_min_obs=0`, early warm-up rate noise degrades performance by $+0.63\%$ relative to `V27a`, indicating selection-bias risk on unseen buildings.

### D.2 Complete Negative Results Ledger

Table A4 documents all 17 rejected hypotheses across both the linear-regression branch (`v6`–`V30`) and the heat-balance / Direction B branches, together with quantitative failure evidence and physical root causes.

**Table A4:** Complete Negative Results Ledger: all 17 rejected experiments across exploratory linear-regression, RL/ES, Phase A, and Direction B campaigns.

| Experiment | Hypothesis / Mechanism | Quantitative Result | Physical / Statistical Root Cause |
| :--- | :--- | :--- | :--- |
| `E0` Passive Occ. | Infer occupied zones from passive temp/airflow signatures | AUC $0.479$–$0.587$; top-1 $3.1\%$–$3.4\%$ | Unexcited thermal drift indistinguishable from ambient/solar disturbance |
| `V7–V9` Sweeps | Univariate/grid sweeps of `v6` constants | `water_target=315`: $+20.08\%$; `rec_max=1.0`: $+127.6\%$ | Starves reheat capacity or triggers ventilation/comfort violations |
| `V16/V20/V24 ES` | Evolution Strategies on 3-scenario train subset | Train $-0.28\%$, held-out $+0.62\%$ (worst $+3.84\%$); LB $0.00998$ | Severe climate overfitting to training subset |
| `PPO / Res. RL` | Direct or residual RL over continuous+discrete HVAC | `v6` wins by $+10.6\%$–$34.8\%$ | High gradient variance from 24 h thermal lag & hybrid actions |
| `V25` Soft Release | Probabilistic comfort relaxation by occupancy prob. | $+3.31\%$ local; LB $0.01036$ | Quadratic $>5\text{ K}$ comfort cliff penalizes any false partial release |
| `Plackett-Burman` | 12-run linear screening of 8 controller knobs | No climate-consistent winner | Strong nonlinear climate-by-parameter interactions |
| `ret_flow` | Add return-air flow feature to `v6` RLS | Higher OOD prediction RMSE | Multicollinearity with supply flow inflates early variance |
| `rls_ff` | Longer RLS memory (forgetting factor $0.998$ / $0.999$) | $+0.62\%$ / $+0.12\%$ (3 windows) | Slower tracking of load changes; no gain |
| `bias_res_clip` | Widen residual clipping on RLS bias update | Morning overshoot oscillations | Transient sensor spikes corrupt baseline thermal bias |
| `V21` $H=2$ | 2-step lookahead grid planner on `v6` | No gain over $H=1$; higher CPU | 10-min horizon still shorter than slab time constant |
| `05_large_bldg` | Zone-level policy tuned on large buildings | $-7.31\%$ train $\to +4.65\%$ OOD | Overfits to building-specific duct/zone geometry |
| `p1_rls2_raw` | Unregularized 2-state RLS without area scaling | `0502`: $+0.64\%$ loss | High parameter variance in small low-inertia zones |
| `p2_kalman_occ` | Coupled $M_3$ Kalman innovation for occupancy | 0W/9L ($p=0.0039$); SNR $-54\%$ | State-absorption masks $70\text{ W}$ human heat step |
| `L1a` Exog. Lag | Lagged outdoor/solar terms in $M_3$ regressor | 1/3 Wave 0; $-0.011\%$ Wave 1 | Negligible signal relative to $A_0$ switching floor |
| `L3a_v2` Late-Start | Delayed morning start on cold shelf | $+8.52\%$ / $+19.73\%$ loss | Insufficient boiler headroom triggers comfort cliff |
| `L2b` $7\text{ K}$ | Deeper $7\text{ K}$ cold-side occupancy release | $-0.008\%$ vs. $5\text{ K}$; lower precision | Marginal gain with higher re-entry recovery risk |
| $\ge 277\text{ K}$ Floor | Hard freeze-protection standby floor ($277.15\text{ K}$) | $+2.35\%$ to $+6.56\%$ loss (cold) | Prevents free-float night savings already used by `nmindui` |

## Appendix E: Per-Scenario Breakdowns, OOD-12 Manifest, Ridge Ladder, and Public LB Checkpoints

### E.1 OOD-12 Building Manifest and Per-Building Losses

The `OOD-12` benchmark comprises 12 newly synthesized buildings (`building_0702` through `building_0724`, zero overlap with `building_train_*`) spanning 6 climate stations $\times$ 2 buildings each, with zone counts $n_z \in [22, 64]$ and $4$–$7$ AHUs. Manifest integrity was verified by identical `ood12_manifest.json` YAML SHA-256 hashes across all four independent Kaggle kernels (`nb6a`–`nb6d`). Table A5 reports the exact 30-day ($8{,}640$-step) mean loss on every building.

**Table A5:** Complete `OOD-12` manifest and per-building 30-day mean loss ($\downarrow$) across six Phase A arms. Lower is better; **bold** denotes best per building among non-oracle controllers.

| Building / Climate | $n_z$/AHU | YAML SHA | `nmindui` | `A0` | `BMA_v2` | `Stat50` | `CMA-ES` | `Reg+BMA` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0702/fairbanks_1` | 22/5 | `f8a47e02` | **0.054273** | 0.054274 | 0.054375 | 0.054645 | 0.055048 | 0.055058 |
| `0703/minneapolis_1` | 38/4 | `87563693` | 0.032557 | 0.032557 | 0.032304 | 0.032286 | 0.032295 | **0.032241** |
| `0705/denver_2` | 60/7 | `fc073e4a` | 0.013389 | 0.013389 | 0.013205 | 0.013176 | 0.012584 | **0.012539** |
| `0706/atlanta_2` | 64/7 | `f15337d2` | 0.006241 | 0.006241 | 0.006234 | 0.006241 | 0.006218 | **0.006192** |
| `0707/phoenix_5` | 42/5 | `fee02975` | **0.034114** | 0.034114 | 0.034574 | 0.034323 | 0.035963 | 0.035671 |
| `0715/singapore_7` | 31/5 | `86dc0022` | 0.011216 | 0.011150 | 0.011153 | **0.011141** | 0.011162 | 0.011192 |
| `0716/fairbanks_1` | 60/6 | `d1e1076b` | 0.081149 | 0.081149 | 0.081100 | 0.081126 | 0.080631 | **0.080465** |
| `0717/minneapolis_1` | 30/4 | `b55fdf6a` | 0.040386 | 0.040752 | **0.038051** | 0.038417 | 0.040700 | 0.038806 |
| `0719/denver_2` | 51/7 | `be1bdde5` | 0.003708 | 0.003707 | 0.003685 | 0.003691 | 0.003652 | **0.003621** |
| `0722/atlanta_2` | 33/4 | `a86a8a31` | 0.008985 | 0.008985 | 0.008950 | 0.008948 | 0.008731 | **0.008689** |
| `0723/phoenix_5` | 64/7 | `23bb6cea` | 0.014861 | 0.014859 | **0.014779** | 0.014829 | 0.015089 | 0.014980 |
| `0724/singapore_7` | 37/5 | `43593c30` | **0.013512** | 0.013512 | 0.013570 | 0.013521 | 0.013869 | 0.013843 |
| **Mean (12 bldgs)** | — | — | 0.026199 | 0.026224 | **0.025998** | 0.026029 | 0.026329 | 0.026108 |
| **$\Delta$ vs. `nmindui`** | — | — | $+0.00\%$ | $+0.10\%$ | **$-0.77\%$** | $-0.65\%$ | $+0.49\%$ | $-0.35\%$ |

### E.2 6-Climate Bias–Variance & Area-Scaled Ridge Regularization Ladder (`NB5a`)

Table A6 provides the complete 11-arm Phase A ablation ladder on the 6-climate development suite referenced in Section 6.1 of the main report (exact verified outputs from `nb5a_phase_a_summary.csv`, fair `occ=True` baseline `01_nmindui_orig` $= 0.015545$). Area-scaled ridge $\rho_{\text{base}} = 0.0003$ (`10_bma_v2_ridge_0003`) achieves the best zero-shot online trade-off ($-0.43\%$, 5/0/1, 95% CI $[-0.52\%, -0.08\%]$, RMSE $0.0234\text{ K}$, $99.97\%$ precision, zero comfort/energy/carbon regressions), outperforming heavier ridge shrinkage (`04_bma_v2_fixed` at $0.0010$: $-0.10\%$; `11_bma_v2_ridge_0030` at $0.0030$: $-0.21\%$) and all static weighting heuristics (`07_static_50_50`, `08_static_scaleprior`, `09_hard_size_switch`: $-0.23\%$ to $-0.27\%$). Although offline `02_alifeofavibecoder` attains $-0.72\%$ in-distribution (already degrading comfort by $+1.05\%$), it collapses to $+0.49\%$ on OOD-12 (Table A5).

**Table A6:** Complete 11-row 6-climate bias–variance & ridge regularization ablation ladder (`NB5a`, $n=6$ stations, deltas vs. `01_nmindui_orig` $0.015545$). Best zero-shot online arm in **bold**.

| Variant | Score ($\downarrow$) | $\Delta\text{Score}$ | Mean Rel. | W/T/L | 95% CI (%) | $\Delta\text{Comf}/\text{Ener}/\text{Carb}$ (%) | RMSE (K) | $w_3$ (S/L) | gtP / gtR / SNR | ms/step |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `01_nmindui_orig` | 0.015545 | $+0.00\%$ | $+0.00\%$ | 0/6/0 | $[+0.00, +0.00]$ | $+0.00 / +0.00 / +0.00$ | — | — | 100.00% / 21.6% / 14.85 | 3.52 |
| `02_alifeofavibecoder`† | 0.015432 | $-0.72\%$ | $-1.11\%$ | 5/0/1 | $[-2.12, -0.12]$ | $+1.05 / -0.60 / -1.18$ | — | — | 99.91% / 36.7% / 18.28 | 3.52 |
| `03_bma_v1_old` | 0.015498 | $-0.30\%$ | $-0.15\%$ | 4/0/2 | $[-0.34, +0.04]$ | $-0.16 / -0.04 / -0.10$ | 0.0270 | 0.52/0.44 | 99.99% / 19.6% / 15.77 | 4.71 |
| `04_bma_v2_fixed` ($\rho=0.0010$) | 0.015529 | $-0.10\%$ | $-0.09\%$ | 3/0/3 | $[-0.32, +0.07]$ | $+0.01 / -0.01 / -0.10$ | 0.0275 | 0.37/0.23 | 99.84% / 21.8% / 17.57 | 4.87 |
| `05_m3_raw_v2` (unreg. $M_3$) | 0.015493 | $-0.34\%$ | $-0.21\%$ | 5/0/1 | $[-0.50, +0.08]$ | $-0.27 / +0.01 / -0.08$ | 0.0215 | 1.00/1.00 | 99.87% / 24.1% / 19.35 | 4.85 |
| `06_m3_adapt_v2` | 0.015493 | $-0.33\%$ | $-0.17\%$ | 4/0/2 | $[-0.45, +0.09]$ | $-0.16 / +0.00 / -0.18$ | 0.0275 | 1.00/1.00 | 100.00% / 25.5% / 20.41 | 4.88 |
| `07_static_50_50` | 0.015506 | $-0.25\%$ | $-0.15\%$ | 4/0/2 | $[-0.32, +0.02]$ | $-0.10 / -0.02 / -0.12$ | 0.0266 | 0.50/0.50 | 99.96% / 22.1% / 18.54 | 4.87 |
| `08_static_scaleprior` | 0.015502 | $-0.27\%$ | $-0.17\%$ | 4/0/2 | $[-0.35, +0.01]$ | $-0.09 / -0.04 / -0.14$ | 0.0264 | 0.56/0.34 | 100.00% / 22.6% / 17.85 | 4.80 |
| `09_hard_size_switch` | 0.015510 | $-0.23\%$ | $-0.16\%$ | 4/0/2 | $[-0.36, +0.02]$ | $-0.06 / -0.03 / -0.14$ | 0.0277 | 1.00/0.00 | 100.00% / 23.6% / 17.30 | 5.42 |
| **`10_bma_v2_ridge_0003` ($\rho=0.0003$)** | **0.015479** | **$-0.43\%$** | **$-0.30\%$** | **5/0/1** | **$[-0.52, -0.08]$** | **$-0.22 / -0.05 / -0.16$** | **0.0234** | **0.48/0.26** | **99.97% / 22.8% / 17.68** | **4.75** |
| `11_bma_v2_ridge_0030` ($\rho=0.0030$) | 0.015513 | $-0.21\%$ | $-0.10\%$ | 3/0/3 | $[-0.31, +0.04]$ | $-0.14 / +0.00 / -0.07$ | 0.0289 | 0.30/0.21 | 99.90% / 22.0% / 17.46 | 4.65 |

*†Offline 23-constant CMA-ES oracle; despite $-0.72\%$ in-distribution (with $+1.05\%$ comfort penalty), it degrades $+0.49\%$ on OOD-12 (Table A5). Effective 1-step RMSE and BMA weights $w_3$ (small / large zone averages) are tracked only on two-state/BMA arms.*

### E.3 Direction B Per-Station Breakdown (`NB8a` / `NB8c`)

On the full Direction B stack (`15_dirb_full_clean`: Joseph Selective-Channel MAP-RLS + ACI conformal margins + L2a/L2b occupancy + H1–H3 hygiene), relative loss reductions against `nmindui_orig` are consistently negative across every climate station: Fairbanks $-1.43\%$, Denver $-1.83\%$, Atlanta $-4.59\%$, Phoenix $-1.26\%$, Singapore $-1.57\%$, Minneapolis $-1.65\%$, and unseen synthetic `building_0502/fairbanks_1` $-0.76\%$.

### E.4 Public Leaderboard Checkpoints and Baseline Transparency Note

Verified Round 2 Public LB scores follow the monotonic local-to-LB ranking: `v6` ($0.00994$) $\to$ `v6+H2` ($0.00983$) $\to$ `V27a` ($0.00975$) $\to$ `nmindui_orig` ($0.00953$) $\approx$ `bma_v2_fixed` ($0.00953$, 0 CMA-ES) $\to$ `alifeofavibecoder` ($0.00946$, 23 CMA-ES constants; degrades $+0.49\%$ on `OOD-12`).

**Transparency note on legacy `NB4` discrepancy.** In an earlier exploratory notebook (`NB4`), the baseline arm `05_nmindui_base` was inadvertently evaluated with occupancy sensing disabled (`occ=False`), yielding a 6-scenario mean loss of $0.015597$, and Cell 7 contained a CSV-export column-alignment bug. All results reported in the [Main Report](./NEURIPS2026_REPORT.md) and Tables A5–A6 come exclusively from the corrected, fair Phase A and Direction B harnesses where `nmindui_orig` runs with `occ=True` ($0.015545$ on the same 6 scenarios) and all outputs are cross-checked against raw episode logs.
