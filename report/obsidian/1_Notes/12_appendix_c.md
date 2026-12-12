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

## Appendix C: Implementation Details, Matrix Equations, Pseudocode, Hyperparameters, and Per-Building Results

This appendix provides detailed module data flows, exact matrix recursions, per-step pseudocode, and locked hyperparameters. It also documents unit-test invariants, leaderboard rank calibration, and per-building results with SHA-256 hashes for reproducibility.

### C.1 Detailed Data-Flow Summary (Modules 1–3 / C1–C3)

Supplementing Figure 2 in Section 4, the compact text diagram below summarizes exact per-step equation dependencies across C1, C2, and C3.

```text
 (a) C1 / MODULE 1: THERMAL ID & ACI  (b) C2 / MODULE 2: DECOUPLED SENSING (c) C3 / MODULE 3: MORNING RECOVERY
 -----------------------------------  ------------------------------------ -----------------------------------
 T_{z,t} -> [j=1 1-State Base Eq.2]   Control path (j=1, 2, BMA)           Pre-morning window (H steps)
         -> [j=2 Gated RLS Eq.C3 +      --> Dispatch & C3 (no C2 link)     Grid: <=6 leads l x 3 profiles mu
             2x2 Kalman Eq.C4]                                             Vectorized rollout (H + W=24):
         -> [Online BMA Eq.4]         T_{z,t} -> [Isolated 1-State           Blended dynamics (from C1)
            |-> eps^eff -> [ACI Eq.6]             Shadow: alpha_hp=0.80]     + boiler tank lag T_{w,t}
            |-> Eq.5 (g_eff,U,psi)            -> [Lag-aligned credit]        + arrival risk P_any(u)
         -> + sigma_BMA + 70W Eq.7            -> [Binomial holiday L_hol]  -> min J(l,mu) Eq.9 (<=1 AHU/step)
         -> [T^lo+B^lo, T^hi-B^hi]            -> [Release cap -5.0 K]      -> optimal (l*, mu*) & pressure cap
```

### C.2 Exact Joseph-Form Selective-Channel MAP-RLS and $2 \times 2$ Kalman Equations

**Scaled physical regressors and priors.** For each zone $z$ with area $A_z$, define area scale $\tilde{A}_z = \operatorname{clip}(A_z / 100,\ 0.25,\ 4.0)$, gain prior $g_{0,z} = 300 / (3620\,A_z)$, and exterior-edge conductance proxy $U_{\text{ext},z} = \max(0.5,\ 0.78\,E_{\text{ext},z})$. Here, $E_{\text{ext},z}$ counts exposed exterior floor-map cell edges (fallback $1.5\sqrt{A_z}$). The five-dimensional maximum a posteriori (MAP) RLS vector $\theta_z \in \mathbb{R}^5$ maps into Eq. (3) via $g^{(2)}_z = \operatorname{clip}(\theta_{z,0}/1000,\ 0.25\,g_{0,z},\ 3.5\,g_{0,z})$, $\kappa_{\text{ext},z} = \theta_{z,1}/20$, $\kappa_{\text{am},z} = \theta_{z,2}/5$, $q_{0,z} = \theta_{z,3}$, and $q_{\text{sch},z} = \theta_{z,4}$. Its prior $\theta_{0,z}$ and initial covariance $P_{z,0}$ are:

$$
\begin{aligned}
\theta_{0,z} &= \bigl[1000\,g_{0,z},\ \operatorname{clip}(22\,g_{0,z}U_{\text{ext},z}, 0.005, 2.0),\ \operatorname{clip}(30\,g_{0,z}A_z, 0.08, 6.0),\ 0,\ \operatorname{clip}(8\,g_{0,z}A_z, 0.01, 1.0)\bigr]^\top, \\
P_{z,0} &= \tilde{A}_z^{-1/2}\operatorname{diag}(0.80,\ 0.40,\ 1.00,\ 0.25,\ 0.30).
\end{aligned} \tag{C1}
$$

Whenever all entries are finite and $|\Delta y_{z,t}| \le 4.0\text{ K}$ (with $\Delta y_{z,t} = T_{z,t} - T_{z,t-1}$), the implicit-temperature regressor matching action $a_{t-2}$ is:

$$
x_{z,t} = \left[\frac{G_{z,t-2}(T_{\text{sa},k,t-2} - T_{z,t}) + Q_{z,t-2}}{1000},\ \operatorname{clip}\!\left(\frac{T_{\text{oat},t-2} - T_{z,t}}{20}, -5, 5\right),\ \operatorname{clip}\!\left(\frac{T_{m,z,t-1} - T_{z,t}}{5}, -5, 5\right),\ 1,\ h_{t-2}\right]^\top. \tag{C2}
$$

**Per-channel excitation gating and Joseph update.** Index regressor channels by $d \in \{0, 1, 2, 3, 4\}$ and define binary mask $\chi_{z,t} \in \{0, 1\}^5$. Set $\chi_{z,t,d} = \mathbb{I}[|x_{z,t,d}| > 0.05]$ for $d \in \{0, 1, 2\}$, $\chi_{z,t,3} = 1$, and $\chi_{z,t,4} = \mathbb{I}[c_{\text{trans},t} > 0 \wedge h_{t-2} = 1]$. The countdown $c_{\text{trans},t}$ resets to $6$ on schedule transitions and decrements each step. Omitting zone index $z$ for brevity, let $\tilde{x} = \chi \odot x$, $\tilde{\xi} = \chi \odot (P_{t-1}\tilde{x})$, $\lambda_{\text{ridge},z} = 0.0010\,\tilde{A}_z$, and $\chi^{\text{ridge}} = \chi$ except $\chi^{\text{ridge}}_3 = 0$:

$$
\begin{aligned}
K^{\text{rls}} &= \frac{\tilde{\xi}}{\max(1 + \tilde{x}^\top\tilde{\xi},\ 10^{-9})}, \qquad \tilde{\epsilon} = \operatorname{clip}(\Delta y - b_{t-1} - x^\top\theta_{t-1},\ -2.5,\ 2.5), \\
\theta^{\text{prop}} &= \theta_{t-1} + K^{\text{rls}}\tilde{\epsilon}, \qquad \theta_t = \operatorname{clip}\!\bigl(\theta^{\text{prop}} - \lambda_{\text{ridge},z}\,\chi^{\text{ridge}} \odot (\theta^{\text{prop}} - \theta_0),\ \theta^{\text{lo}}_z,\ \theta^{\text{hi}}_z\bigr), \\
L &= I_5 - K^{\text{rls}}\tilde{x}^\top, \qquad P^{\text{jos}} = \tfrac{1}{2}\!\bigl(L P_{t-1} L^\top + K^{\text{rls}}(K^{\text{rls}})^\top + (L P_{t-1} L^\top + K^{\text{rls}}(K^{\text{rls}})^\top)^\top\bigr), \\
P_t &= P^{\text{jos}} + \operatorname{diag}\!\left(\frac{1 - \lambda_{\text{rls}}}{\lambda_{\text{rls}}}\,\mathbb{I}\!\left[\chi_d = 1 \wedge P^{\text{jos}}_{dd} < 10.0\right] P^{\text{jos}}_{dd}\right).
\end{aligned} \tag{C3}
$$

Here, bounds are $\theta^{\text{lo}}_z = [250\,g_{0,z}, 0, 0.02, -2.0, 0]^\top$, $\theta^{\text{hi}}_z = [3500\,g_{0,z}, 4.0, 15.0, 2.0, 3.0]^\top$, and $\lambda_{\text{rls}} = 0.996$. Whenever $\chi_d = 0$, we have $K^{\text{rls}}_d = 0$, $L_{dd} = 1$, and $L_{dd'} = 0$ ($d' \ne d$). Every frozen channel therefore satisfies $\Delta\theta_{z,d} \equiv 0$ and $\Delta P_{z,dd} \equiv 0$ identically while preserving symmetry and positive semi-definiteness (PSD). The fast residual bias updates as $b_t = \operatorname{clip}(0.80\,b_{t-1} + 0.20\operatorname{clip}(\Delta y - x^\top\theta_t, -3.0, 3.0), -2.0, 2.0)$.

**$2 \times 2$ Kalman filter.** Initialize $x^{\text{kf}}_0 = (T_{z,0}, T_{z,0})^\top$, $P^{\text{kf}}_0 = \operatorname{diag}(0.04, 1.5)$, $Q_{\text{kf}} = \operatorname{diag}(0.04^2, 0.06^2)$, and $R_{\text{kf}} = 0.03^2$ with observation matrix $[1, 0]$. Let $D = 1 + g^{(2)}_z G_{z,t-2} + \kappa_{\text{ext},z} + \kappa_{\text{am},z}$, and compute one-step predictions $(\hat{T}_{z,t|t-1}, \hat{T}_{m,z,t|t-1})$ from Eq. (3) using updated $\theta_t$ and prior state $x^{\text{kf}}_{t-1|t-1}$. The Jacobian $F$ and Kalman recursion are:

$$
\begin{aligned}
F &= \begin{bmatrix} 1/D & \kappa_{\text{am},z}/D \\ \alpha_m & 1 - \alpha_m - \alpha_{me} \end{bmatrix}, \qquad P^{\text{kf}}_{t|t-1} = F P^{\text{kf}}_{t-1|t-1} F^\top + Q_{\text{kf}}, \\
S &= (P^{\text{kf}}_{t|t-1})_{00} + R_{\text{kf}}, \qquad K^{\text{kf}} = \frac{1}{S}\begin{bmatrix} (P^{\text{kf}}_{t|t-1})_{00} \\ (P^{\text{kf}}_{t|t-1})_{01} \end{bmatrix}, \qquad y^{\text{err}} = \operatorname{clip}(T_{z,t} - \hat{T}_{z,t|t-1},\ -4.0,\ 4.0), \\
\hat{T}_{z,t|t} &= \hat{T}_{z,t|t-1} + K^{\text{kf}}_0 y^{\text{err}}, \qquad T_{m,z,t} = \operatorname{clip}(\hat{T}_{m,z,t|t-1} + K^{\text{kf}}_1 y^{\text{err}},\ 240.0,\ 330.0).
\end{aligned} \tag{C4}
$$

Posterior covariance floors enforce $(P^{\text{kf}}_{t|t})_{00} = \max((1 - K^{\text{kf}}_0)(P^{\text{kf}}_{t|t-1})_{00}, 10^{-6})$, $(P^{\text{kf}}_{t|t})_{01} = (P^{\text{kf}}_{t|t})_{10} = (1 - K^{\text{kf}}_0)(P^{\text{kf}}_{t|t-1})_{01}$, and $(P^{\text{kf}}_{t|t})_{11} = \max((P^{\text{kf}}_{t|t-1})_{11} - K^{\text{kf}}_1(P^{\text{kf}}_{t|t-1})_{01}, 10^{-5})$.

### C.3 Dispatcher, Morning Recovery Rollout, and Hygiene Guards

**Blended lag roll-forward and 360-point dispatcher.** At step $t$, both Eq. (2) and Eq. (3) roll $T_{z,t}$ forward with $a_{t-1}$ (each clipped to $T_{z,t} \pm 6\text{ K}$) and blend by $(w_{1,z,t}, w_{2,z,t})$ while advancing $T_{m,z,t}$ and $\bar{T}_{m,z,t}$. Each AHU searches $9$ static pressures $\{200, 260, 340, 450, 600, 800, 1100, 1500, 2000\}\text{ Pa}$, $10$ supply temperatures $\{285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0\}\text{ K}$, and $4$ recirculation fractions $\{0.70, 0.50, 0.25, 0.0\}$ ($360$ points) plus OFF. Boiler supply temperature uses $310\text{ K}$ (idle after $24$ zero-demand steps), $332\text{ K}$ (active), and $350\text{ K}$ (boost for $36$ steps when pump pressure exceeds $9\text{ bar}$).

**Module 3 rollout and staggered replanning.** Let $\text{wait}$ denote hours remaining until scheduled opening. Lookahead opens at $\text{wait} \le 3.5\text{ h}$ ($4.5\text{ h}$ if global heat gap $> 10\text{ K}$). AHUs with heat gap $\le 0.25\text{ K}$ or $T_{\text{oat},t} \ge 288.15\text{ K}$ fall back to the base ramp. Rollouts subtract an outdoor guard ($-0.5\text{ K}$) and exclude $\ell = 0$ ($\ell_{\min} = \min(3, H)$) if free-floating leaves any zone $> 0.5\text{ K}$ cold at opening. Boiler water temperature updates as $T_{w,t+1} = T_{w,t} + 0.25(340 - T_{w,t})$ when AHU coil power exceeds $100\text{ W}$, and otherwise cools as $\max(310, T_{w,t} - 0.03(T_{w,t} - 310))$. Under 1-indexed AHUs $k \in \{1, \dots, K\}$, regular replanning follows $(t \bmod \max(K, 6)) = k - 1$. Early refreshes occur only when an AHU lacks a plan at $\text{wait} \le 1.0\text{ h}$ or $|\Delta T_{\text{oat},t}| > 3.0\text{ K}$.

**Physics hygiene guards.** Electric-to-gas weight is set to $2.20$ (versus $1.90$ in [10]). Let $t_{\text{end}}$ denote the scheduled closing hour and $\bar{T}_{\mathcal{G}_k}$ denote the mean rolled-forward zone temperature under AHU $k$. Evening boundary trim fires when scheduled comfort is active and clock hour $t_{\text{hr}}$ satisfies $0 < t_{\text{end}} - t_{\text{hr}} \le 1/12 + 10^{-3}$. Guarded night flush activates on an idle unoccupied AHU only if prior-day chiller energy exceeds reheat energy, $0 < \text{wait} \le 4.0\text{ h}$, and $T_{\text{oat},t} < 304\text{ K}$. Rolled-forward estimates $\hat{T}_{z,\text{now}}$ must also satisfy $\min_{z\in\mathcal{G}_k} \hat{T}_{z,\text{now}} > T^{\text{lo}} + 0.5\text{ K}$, $\bar{T}_{\mathcal{G}_k} - T_{\text{oat},t} > 3.22\text{ K}$, and $\exists z \in \mathcal{G}_k: \hat{T}_{z,\text{now}} > T^{\text{lo}} + 1.0\text{ K}$. When active, flush commands $200\text{ Pa}$ static pressure, $305\text{ K}$ supply setpoint, zero recirculation, zero reheat, and damper $1.0$ on zones above $T^{\text{lo}} + 1.0\text{ K}$ ($0.10$ otherwise). Exact flush airflow is logged into action history.

### C.4 Per-Step Control Algorithm

**Algorithm 1:** Closed-loop per-step execution of our locked three-module controller (`DirectionBPolicy`).

```text
Input:  observation o_t, action history (a_{t-2}, a_{t-1}), ACI eligibility buffer E
Output: hybrid action a_t = (a_t^disc, a_t^cont)
 1: Compute pre-update 1-step residuals eps^(1), eps^(2) and shadow residual (from a_{t-2})
 2: Update base 1-state model (j=1) and isolated high-pass shadow observer (alpha_hp = 0.80)
 3: Form excitation mask chi_{z,t}; run Joseph-form MAP-RLS (Eq. C3) and 2x2 Kalman (Eq. C4)
 4: Update MSE_{j,z,t} and BMA weight w_{2,z,t} (Eq. 4)
 5: If lagged eligibility E_{t-2,z} = 1: update asymmetric ACI quantiles (Eq. 6)
 6: Run lag-aligned departure attribution on shadow residuals only
 7: Roll T_{z,t} forward with a_{t-1} via BMA-blended Eqs. (2)-(3); advance T_{m,z,t} and Tbar_{m,z,t}
 8: Compute blended (g_eff, U_eff, psi_eff) (Eq. 5) from rolled-forward states
 9: Compute margins B^lo, B^hi (Eq. 7), binomial holiday L_hol (Eq. 8), target bounds (-5 K, trim), and record E_t
10: If pre-morning heating AHU and replan due: solve staggered vectorized rollout (Eq. 9)
11: For each AHU k: run guarded night flush if triggered, else closed-form 360-point dispatch (+ cap)
12: Compute boiler water temperature and pump differential pressure; log exact applied flux
```

### C.5 Complete Locked Hyperparameter Specification

**Table C1:** Complete locked hyperparameters and plant constants extracted directly from `common/nmindui_base.py`, `common/pillars_policy.py`, and `common/direction_b_policy.py` (`25_dirb_v3_combo`). COP denotes coefficient of performance.

| Component | Parameter / Symbol | Locked Value |
| :--- | :--- | :--- |
| Plant constants [2, 3] | $\Delta t$, `AIR_WK`, `COIL_WK` | $300\text{ s}$, $1207.2\text{ W/(K}\cdot\text{m}^3/\text{s)}$, $125.4\text{ W/K}$ (@$1\text{ bar}$) |
| Plant limits [2, 3] | Static pressure, damper, recirc., $T_{\text{dis,max}}$, $\eta_{\text{fan}}$, COP, occupant | $[200, 2000]\text{ Pa}$, $\ge 0.10$, $\le 0.70$, $308.15\text{ K}$, $0.90$, $3.5$, $70\text{ W}$ |
| Base model ($j=1$) | $C_{\text{air}}$, $U_z$, $\bar{T}_m$ rate, load rate, gain rate | $3620\text{ J/(m}^2\text{K)}$, $8.0\,A_z\text{ W/K}$, $0.022$, $0.50$, $0.04$ |
| Base dispatch [10] | `COMFORT_W_PER_K`, boiler idle/active/boost | $30{,}000\text{ W/K}$, $310 / 332 / 350\text{ K}$ |
| Mod. 1: Gated RLS | $\alpha_m$, $\alpha_{me}$, $\lambda_{\text{rls}}$, $\lambda_{\text{ridge},z}$ | $0.018$, $0.0025$, $0.996$, $0.0010\,\tilde{A}_z$ |
| Mod. 1: Gated RLS | Excitation threshold, $c_{\text{trans}}$, $P^{\text{jos}}_{dd}$ cap | $|x_d| > 0.05$, $6$ steps, $10.0$ |
| Mod. 1: $2\times 2$ Kalman | $P^{\text{kf}}_0$, $Q_{\text{kf}}$, $R_{\text{kf}}$ | $\operatorname{diag}(0.04, 1.5)$, $\operatorname{diag}(0.04^2, 0.06^2)$, $0.03^2\text{ K}^2$ |
| Mod. 1: Online BMA | $\beta$, $\gamma$, $\tau$, $\varepsilon_0$, $[w_{\min}, w_{\max}]$, init $w_{2,0}$ / $\text{MSE}_0$ | $0.04$, $0.10$, $2.0$, $10^{-8}$, $[0.05, 0.95]$, $1/(1+\tilde{A}_z)$ / $0.003\text{ K}^2$ |
| Mod. 1: Online ACI | $\alpha_{\text{aci}}$, $\eta_{\text{aci}}$, $\zeta_0$, $[B_{\min}, B_{\max}]$ | $0.04$, $0.015\text{ K}$, $0.08\text{ K}$, $[0.02, 0.50]\text{ K}$ |
| Mod. 1: Directional $70\text{ W}$ | $(\rho_{\text{lo}}, \rho_{\text{hi}})$ AM / PM (split at workday midpoint) | $(0.25, 0.50)$ / $(0.50, 0.25)$ |
| Mod. 2: Shadow & Gate | $\alpha_{\text{hp}}$, MAD ceiling, `OCC_ONE`, `OCC_GRAY`, inherited [10] | $0.80$, $0.30$, $[0.62, 1.50]$, $0.45$; min samples $8$, two-tol $0.42$, sig $[0.3, 3.0]$ |
| Mod. 2: Safeguards | Holiday risk, $L_{\text{hol}}$, Day-1 floor, cold/warm release | $10^{-3}$, $[6, 36]$ steps, $0.7\,V$, $-5.0\text{ K} / +10.0\text{ K}$ |
| Mod. 3: Recovery | Lookahead (ext. if gap $>10\text{ K}$), fallback, $T_{\text{oat}}$ guard | $3.5\text{ h}$ ($4.5\text{ h}$), gap $\le 0.25\text{ K}$ or $T_{\text{oat},t} \ge 288.15\text{ K}$, $-0.5\text{ K}$ |
| Mod. 3: Rollout | Leads $\times$ modes, `mid_cap`, $W$, $C_0$, stagger | $\le 6 \times 3$, $800\text{ Pa}$, $24$ steps, $30{,}000\text{ W/K}$, $(t \bmod \max(K, 6)) = k - 1$ |
| Physics Hygiene | Electric weight, evening trim, night-flush guards | $2.20$, $5\text{ min}$ pre-close, $T_{\text{oat},t}<304\text{ K}$ / $\bar{T}_{\mathcal{G}_k}-T_{\text{oat},t}>3.22\text{ K}$ / $\min\hat{T}>T^{\text{lo}}+0.5\text{ K}$ |

### C.6 Automated Unit-Test and Invariant Verification

All algorithmic invariants are verified by two pure-NumPy pytest suites. First, `tests/test_pillars_v2.py` runs $12$ unit tests covering $j = 1$ bit-exact parity with [10], BMA scale invariance, zero cross-term blending, area-scaled priors, NaN zone isolation, shadow isolation, and the $+0.01\text{ Pa}$ null wrapper. Second, `tests/test_direction_b.py` runs $9$ invariant tests covering 200-step SHA-256 OFF parity, 500-step zero idle-night drift with strict RLS PSD, and 100-step daytime $h_t$ freezing. It also verifies ACI scope isolation, shadow invariance to $< 10^{-14}$, capacity-saturation preheat checks, exact hygiene airflow logging, and lightweight synthetic NumPy 120-zone / 8-AHU latency ($\le 5\text{ ms}$ average, $\le 10\text{ ms}$ peak).

### C.7 Nine-Checkpoint Leaderboard Rank Alignment

**Table C2:** Monotonic alignment between the six-scenario development suite and Round 2 public leaderboard across all nine verified checkpoints (eight strict orderings plus one five-decimal tie).

| Checkpoint | Dev Suite ($\downarrow$) | Public LB ($\downarrow$) | Notes |
| :--- | ---: | ---: | :--- |
| Starter-kit PI [2, 3] | 0.11658 | 0.07414 | Official challenge baseline |
| `v6` + evolution strategies residual (`V16`) | 0.01591 | 0.00998 | Overfits training subset; detailed in Appendix B |
| Causal adaptive physics (`v6`) [11] | 0.01585 | 0.00994 | Linear-regression RLS baseline |
| `v6` + evening trim, night flush & occ. (`V27a`) | 0.01564 | 0.00975 | Best linear-regression submission |
| Base controller [10] | 0.01555 | 0.00953 | One-state heat-balance baseline |
| Early BMA + shadow (no gating/ACI) | 0.01553 | 0.00953 | Ties base at 5 decimals; $-0.77\%$ OOD-12 |
| Offline CMA-ES baseline [12] | 0.01543 | 0.00946 | 23 tuned constants; $+0.49\%$ OOD-12 |
| Modules 1+2 + Hygiene (ours) | 0.01530 | 0.00941 | Zero offline tuning; $-1.97\%$ OOD-12 |
| **Full Controller (Modules 1–3 + Hygiene)** | **0.01509** | **0.00920** | **Zero offline tuning; $-5.50\%$ OOD-12** |

### C.8 Complete Per-Building Results and Cryptographic Manifests

**Table C3:** Complete OOD-12 manifest ($V / K$, YAML SHA-256 prefix) and 30-day mean losses ($\downarrow$) across ten arms; bold values mark the lowest loss per row. Arms: `Stat50` (50/50 blend), `AreaPr` (area-prior blend), `Early` (early BMA + shadow), `Mod.1+2` (no Hygiene), `+Hyg.` (Mod. 1+2 + Hygiene), `+Mod.3` (adds Module 3, shadow $0.50$), and `Full` ($\alpha_{\text{hp}} = 0.80$; mean $6.44\text{ ms/step}$, max peak $53.94\text{ ms}$ on `0703/minneapolis_1`). W/T/L uses a $0.01\%$ tie band.

| Building / Climate | $V/K$ | SHA-256 | Base | $A_0$ | CMA-ES | Stat50 | AreaPr | Early | Mod.1+2 | +Hyg. | +Mod.3 | Full | $\Delta$Full |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0702/fairbanks_1` | 22/5 | `f8a47e02` | 0.05427 | 0.05427 | 0.05505 | 0.05465 | 0.05442 | 0.05438 | 0.05416 | 0.05416 | **0.04779** | 0.04785 | $-11.83\%$ |
| `0703/minneapolis_1` | 38/4 | `87563693` | 0.03256 | 0.03256 | 0.03229 | 0.03229 | 0.03240 | 0.03230 | 0.03208 | 0.03196 | 0.03135 | **0.03120** | $-4.17\%$ |
| `0705/denver_2` | 60/7 | `fc073e4a` | 0.01339 | 0.01339 | 0.01258 | 0.01318 | 0.01329 | 0.01321 | 0.01301 | 0.01301 | 0.01223 | **0.01218** | $-9.05\%$ |
| `0706/atlanta_2` | 64/7 | `f15337d2` | 0.00624 | 0.00624 | 0.00622 | 0.00624 | 0.00624 | 0.00623 | 0.00619 | 0.00547 | 0.00544 | **0.00536** | $-14.14\%$ |
| `0707/phoenix_5` | 42/5 | `fee02975` | 0.03411 | 0.03411 | 0.03596 | 0.03432 | 0.03421 | 0.03457 | 0.03463 | 0.03404 | 0.03400 | **0.03384** | $-0.80\%$ |
| `0715/singapore_7` | 31/5 | `86dc0022` | 0.01122 | 0.01115 | 0.01116 | 0.01114 | 0.01119 | 0.01115 | 0.01110 | 0.01088 | 0.01088 | **0.01082** | $-3.55\%$ |
| `0716/fairbanks_1` | 60/6 | `d1e1076b` | 0.08115 | 0.08115 | 0.08063 | 0.08113 | 0.08110 | 0.08110 | 0.08060 | 0.08053 | **0.07908** | 0.07919 | $-2.41\%$ |
| `0717/minneapolis_1` | 30/4 | `b55fdf6a` | 0.04039 | 0.04075 | 0.04070 | 0.03842 | 0.03940 | 0.03805 | 0.03826 | 0.03784 | 0.03755 | **0.03687** | $-8.70\%$ |
| `0719/denver_2` | 51/7 | `be1bdde5` | 0.00371 | 0.00371 | 0.00365 | 0.00369 | 0.00369 | 0.00369 | 0.00362 | 0.00361 | 0.00356 | **0.00354** | $-4.54\%$ |
| `0722/atlanta_2` | 33/4 | `a86a8a31` | 0.00899 | 0.00899 | 0.00873 | 0.00895 | 0.00897 | 0.00895 | 0.00881 | 0.00873 | 0.00845 | **0.00840** | $-6.54\%$ |
| `0723/phoenix_5` | 64/7 | `23bb6cea` | 0.01486 | 0.01486 | 0.01509 | 0.01483 | 0.01485 | 0.01478 | 0.01470 | 0.01457 | 0.01458 | **0.01448** | $-2.59\%$ |
| `0724/singapore_7` | 37/5 | `43593c30` | 0.01351 | 0.01351 | 0.01387 | 0.01352 | 0.01351 | 0.01357 | 0.01349 | 0.01339 | 0.01340 | **0.01338** | $-0.95\%$ |
| **Mean (12 bldgs)** | -- | -- | 0.02620 | 0.02622 | 0.02633 | 0.02603 | 0.02611 | 0.02600 | 0.02589 | 0.02568 | 0.02486 | **0.02476** | **$-5.50\%$** |
| **W/T/L vs. Base** | -- | -- | 0/12/0 | 1/9/2 | 7/0/5 | 8/1/3 | 9/1/2 | 9/0/3 | 11/0/1 | 12/0/0 | 12/0/0 | **12/0/0** | $p_{\text{sign}}=0.0005$ |

**Table C4:** Complete Stress-6 manifest ($V / K$, scale bucket, SHA-256), 30-day losses ($\downarrow$; bold marks lowest loss per row), false-positive over total released zone-steps (FP/Tot), and peak per-step latency. The summary row shows mean loss, summed FP/Tot, and maximum peak latency across all six buildings.

| Building / Climate | Bucket | $V/K$ | SHA-256 | Base | CMA-ES ($\Delta\%$) | Mod.1+2+Hyg. | Full ($\Delta\%$) | Full FP/Tot | Peak ms |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `0814/fairbanks_1` | small | 25/4 | `f6829887` | 0.02429 | 0.02355 ($-3.06\%$) | 0.02350 | **0.02305 ($-5.11\%$)** | 53 / 2,490 | 62.36 |
| `0818/minneapolis_1` | large | 65/7 | `14bdb34b` | 0.02346 | 0.02324 ($-0.94\%$) | 0.02230 | **0.02193 ($-6.53\%$)** | 13 / 2,987 | 90.53 |
| `0815/denver_2` | small | 21/7 | `933a75ad` | 0.00667 | 0.00751 ($+12.52\%$) | 0.00655 | **0.00633 ($-5.15\%$)** | 0 / 4,231 | 54.21 |
| `0819/atlanta_2` | large | 65/7 | `e9ba31f7` | 0.00305 | 0.00302 ($-0.95\%$) | 0.00277 | **0.00268 ($-12.36\%$)** | 0 / 18,624 | 75.05 |
| `0816/phoenix_5` | small | 23/5 | `78fce602` | **0.02411** | 0.02613 ($+8.36\%$) | 0.02439 | 0.02488 ($+3.20\%$) | 46 / 896 | 23.23 |
| `0820/singapore_7` | large | 78/8 | `85dd0794` | 0.01302 | 0.01300 ($-0.19\%$) | **0.01290** | 0.01294 ($-0.60\%$) | 54 / 2,568 | 38.16 |
| **Mean / Sum / Max** | -- | -- | -- | 0.01577 | 0.01607 ($+1.94\%$) | 0.01540 | **0.01530 ($-2.96\%$)** | 166 / 31,796 | 90.53 |

**Table C5:** Development suite ($n = 6$) and Fairbanks diagnostic (`0502`) per-scenario losses ($\downarrow$); bold marks the lowest Track 1 loss per row. Track 1 allows free-float unoccupied nights; Track 2 enforces a $277.15\text{ K}$ unoccupied setpoint floor. As in Table C3, `+Mod.3` uses canonical shadow rate $0.50$, while `Full` activates $\alpha_{\text{hp}} = 0.80$.

| Scenario | Base [10] | Mod.1+2+Hyg. | +Mod.3 ($C_0=30\text{k}$) | Full (Track 1) | Full Track 2 ($277.15\text{ K}$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.04241 | 0.04180 | **0.04105** | 0.04111 ($-3.07\%$) | 0.04245 ($+0.10\%$) |
| `building_train_4/denver_2` | 0.00464 | 0.00455 | 0.00442 | **0.00438 ($-5.55\%$)** | 0.00440 ($-5.01\%$) |
| `building_train_1/atlanta_2` | 0.00270 | 0.00257 | 0.00256 | **0.00252 ($-6.56\%$)** | 0.00252 ($-6.56\%$) |
| `building_train_1/phoenix_5` | 0.01411 | 0.01394 | 0.01393 | **0.01389 ($-1.55\%$)** | 0.01389 ($-1.55\%$) |
| `building_train_8/singapore_7` | 0.00518 | 0.00509 | 0.00509 | **0.00508 ($-1.90\%$)** | 0.00508 ($-1.90\%$) |
| `building_train_1/minneapolis_1` | 0.02424 | 0.02384 | **0.02353** | 0.02355 ($-2.83\%$) | 0.02407 ($-0.70\%$) |
| **Dev-6 Mean** | 0.01555 | 0.01530 | 0.01510 | **0.01509 ($-2.94\%$)** | **0.01540 ($-0.92\%$)** |
| `building_0502/fairbanks_1` (diag.) | 0.05551 | 0.05509 | **0.05420** | 0.05430 ($-2.19\%$) | 0.05688 ($+2.46\%$) |

**Table C6:** Complete 8-row multi-seed occupancy coupling matrix ($3$ scenarios $\times 3$ seeds, $n = 9$), complementing Table 3 of the main paper. Precision reports true-positive over total released zone-steps (TP/Tot), and SNR denotes residual signal-to-noise ratio.

| Control $\to$ Detector | Score | $\Delta\%$ vs. Base | W/T/L ($p_{\text{sign}}$) | Precision (TP / Tot) | Recall | SNR |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| $j = 1 \to j = 1$ (base [10]) | 0.01738 | $+0.00\%$ | 0/9/0 (1.0000) | 100.00% (76,239 / 76,239) | 26.7% | 14.24 |
| $j = 2 \to j = 2$ (coupled) | 0.01743 | $+0.28\%$ | 0/0/9 (0.0039) | 99.59% (31,923 / 32,056) | 11.2% | 6.60 |
| $\text{BMA} \to j = 2$ (coupled) | 0.01740 | $+0.11\%$ | 1/1/7 (0.0703) | 99.55% (32,272 / 32,419) | 11.3% | 6.56 |
| $\text{BMA} \to \text{BMA}$ (coupled) | 0.01738 | $0.00\%$ | 4/0/5 (1.0000) | 99.90% (62,934 / 62,998) | 22.0% | 10.89 |
| Early BMA $\to$ shadow | 0.01740 | $+0.08\%$ | 2/0/7 (0.1797) | 99.67% (74,789 / 75,039) | 26.2% | 16.04 |
| Gated BMA $\to$ shadow | 0.01728 | $-0.59\%$ | 6/1/2 (0.2891) | 99.84% (84,858 / 84,992) | 29.8% | 18.30 |
| Mod. 1+2 + Hygiene $\to$ shadow | 0.01713 | $-1.44\%$ | 9/0/0 (0.0039) | 99.94% (79,496 / 79,546) | 28.6% | 16.15 |
| **Full $\to$ high-pass shadow ($\alpha_{\text{hp}} = 0.80$)** | **0.01683** | **$-3.19\%$** | **9/0/0 (0.0039)** | **99.94% (111,847 / 111,912)** | **40.2%** | **21.97** |

On the unseen three-seed Minneapolis building (`building_0604/minneapolis_1`, $n = 3$), coupled $\text{BMA} \to \text{BMA}$ drops to $80.4\%$ precision ($0.01737$). Decoupling to the shadow observer eliminates false alarms ($0$ FP) and lowers loss by $-0.16\%$ ($0.01734$). On the earlier 11-arm observer and ridge ladder (`NB5a`, $n = 6$), reducing un-gated ridge from $0.0010$ ($-0.10\%$) to $0.0003$ improved development loss to $-0.43\%$ ($5/0/1$, RMSE $0.0234\text{ K}$). That beat static 50/50 ($-0.25\%$), static area-prior ($-0.27\%$), and hard size-switching ($-0.23\%$) before Joseph gating removed overnight shrinkage drift completely.

*Baseline transparency note:* An early exploratory notebook (`NB4`) accidentally evaluated the base arm with occupancy sensing disabled ($0.015597$). All development-suite numbers in this paper and Tables C2–C6 use exclusively the corrected, fair baseline (`occ=True`, $0.015545$) verified directly from raw episode logs.
