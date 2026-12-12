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

## 4. Method

### 4.1 Overview and Base Controller

Figure 2 shows how our three contributions extend the heat-balance controller of [10]. We retain its one-state zone model, departure attribution rule, and closed-form dispatcher. Module 1 (C1) adapts the zone dynamics used by both the dispatcher and the preheating scheduler. Module 2 (C2) supplies departure evidence from an independent shadow observer. Module 3 (C3) uses the adapted dynamics to plan morning heating for each AHU. Section 4.5 describes three separately evaluated physics hygiene refinements.

![[3_Assets/neurips2026_hvac_fig2_architecture.png]]

**Figure 2. Three contributions to heat-balance control.** **C1** gates RLS gain $K^{\mathrm{rls}}_d$ by channel activity $\chi_d$, smooths two-state weight $\tilde w_2$ into $w_2$, and calibrates asymmetric margins $(B^{\mathrm{lo}}, B^{\mathrm{hi}})$. **C2** scores departures using an isolated high-pass shadow observer ($\alpha_{\mathrm{hp}} = 0.80$). The empty-day test sets a wait of $L_{\mathrm{hol}}$ steps (clipped to 6–36), and vacated zones use a $5\text{ K}$ setback. **C3** minimizes rollout energy $\hat E$ plus arrival-weighted discomfort $L_u$ over feasible leads $\ell$ and profiles $\mu$.

In the simulator [2, 3], active AHUs provide cooling only, recirculate at most $70\%$ of return air, and run fans between $200$ and $2{,}000\text{ Pa}$. All space heating therefore comes from zone reheat coils fed by the central boiler. In the base controller [10], each zone $z \in \mathcal{G}_k$ follows a semi-implicit one-state balance:

$$
\hat{T}_{z,t+1} = \frac{T_{z,t} + g_z \left( G_{z,t} T_{\text{sa},k,t} + Q_{z,t} + \psi_{z,t} \right)}{1 + g_z \left( G_{z,t} + U_z \right)}. \tag{2}
$$

Here, $g_z$ is thermal gain in Kelvin per watt, initialized as $g_{0,z} = \Delta t / (C_{\text{air}} A_z)$ from areal air heat capacity $C_{\text{air}}$. Inputs are airflow heat-transfer rate $G_{z,t}$ (in $\text{W/K}$), supply temperature $T_{\text{sa},k,t}$, and reheat power $Q_{z,t}$. Fixed conductance $U_z$, proportional to $A_z$, models structural heat exchange. Passive forcing $\psi_{z,t} = q_{z,t} + U_z \bar{T}_{m,z,t}$ sums disturbance load $q_{z,t}$ and an exogenous moving average $\bar{T}_{m,z,t}$ of past air readings. Before dispatch, the base controller rolls $T_{z,t}$ forward once using Eq. (2) and action $a_{t-1}$. Each AHU then searches a compact grid plus an off mode, inverting Eq. (2) in closed form for zone dampers and reheat. Grid sizes and boiler rules appear in Appendix C.

### 4.2 Module 1 (C1): Scale-Adaptive Thermal Identification and Conformal Margins

To approximate Section 3's unobserved 2D wall- and floor-temperature field, we define a scalar latent mass temperature $T_{m,z,t}$ per zone. Unlike the base model's exogenous $\bar{T}_{m,z,t}$, $T_{m,z,t}$ is a filtered state coupled to room and outdoor air. Indexing the base model by $j = 1$ and our two-state model by $j = 2$, the semi-implicit dynamics are:

$$
\begin{aligned}
\hat{T}^{(2)}_{z,t+1} &= \frac{T_{z,t} + g^{(2)}_z \left(G_{z,t} T_{\text{sa},k,t} + Q_{z,t}\right) + \kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}}{1 + g^{(2)}_z G_{z,t} + \kappa_{\text{ext},z} + \kappa_{\text{am},z}}, \\
T_{m,z,t+1} &= (1 - \alpha_m - \alpha_{me})\, T_{m,z,t} + \alpha_m T_{z,t} + \alpha_{me} T_{\text{oat},t}.
\end{aligned} \tag{3}
$$

Here, $g^{(2)}_z$ is learned gain, while $\kappa_{\text{ext},z}$ and $\kappa_{\text{am},z}$ are outdoor and mass coupling coefficients. Baseline drift $q_{\text{base},z,t} = q_{0,z} + q_{\text{sch},z} h_t + b_{z,t}$ (in Kelvin per step) sums constant, scheduled comfort-mode ($h_t \in \{0, 1\}$), and fast bias terms. Fixed rates $\alpha_m$ and $\alpha_{me}$ govern $T_{m,z,t}$ tracking. We learn the five parameters $(g^{(2)}_z, \kappa_{\text{ext},z}, \kappa_{\text{am},z}, q_{0,z}, q_{\text{sch},z})$ online via regularized recursive least squares (RLS) [16] with area-scaled priors. Separately, $b_{z,t}$ updates via exponential smoothing, and a $2 \times 2$ Kalman filter [17] tracks $(\hat{T}_{z,t|t}, T_{m,z,t})^\top$.

Plain regularized RLS drifts overnight because the constant regressor stays active when equipment turns off, keeping scalar excitation and ridge shrinkage active and pulling $g^{(2)}_z$ toward $g_{0,z}$. We prevent this with per-channel excitation gating. A binary mask $\chi_{z,t,d}$ zeroes RLS gain $K^{\text{rls}}_d$ and ridge shrinkage on quiet channels, while restricting $h_t$ updates to a brief daytime-entry window. A symmetric quadratic (Joseph-form) covariance update preserves positive semi-definiteness by construction, and forgetting applies only to active diagonals. Inactive parameters and variances stay strictly unchanged overnight; full matrix equations appear in Appendix C.

To adapt across room sizes, we blend both models per zone via online Bayesian model averaging (BMA) [18, 19]. Each model $j \in \{1, 2\}$ tracks exponentially weighted mean squared error ($\text{MSE}_{j,z,t}$) from its pre-update residual $\epsilon^{(j)}_{z,t} = \operatorname{clip}(T_{z,t} - \hat{T}^{(j)}_{z,t}, -3, 3)$:

$$
\begin{aligned}
\text{MSE}_{j,z,t} &= (1 - \beta)\,\text{MSE}_{j,z,t-1} + \beta\,\big(\epsilon^{(j)}_{z,t}\big)^2, \\
\tilde{w}_{2,z,t} &= \operatorname{sigmoid}\!\left(\tau \ln \frac{\max(\text{MSE}_{1,z,t}, \varepsilon_0)}{\max(\text{MSE}_{2,z,t}, \varepsilon_0)}\right), \qquad
w_{2,z,t} = (1 - \gamma)\,w_{2,z,t-1} + \gamma\,\operatorname{clip}(\tilde{w}_{2,z,t},\ w_{\min},\ w_{\max}).
\end{aligned} \tag{4}
$$

Here, $\beta$ and $\gamma$ are smoothing rates, $\tau$ sets sharpness, $\varepsilon_0$ prevents zero division, and $w_{1,z,t} = 1 - w_{2,z,t}$. The log-ratio gives scale-invariant weighting, while clipping to $[w_{\min}, w_{\max}]$ prevents lockout across weather shifts. Writing $(g^{(1)}_z, U^{(1)}_z, \psi^{(1)}_{z,t})$ for Eq. (2) and omitting $(z, t)$ indices on $w_1, w_2$, we average heat-balance products directly:

$$
\begin{aligned}
g_{\text{eff},z} &= w_1 g^{(1)}_z + w_2 g^{(2)}_z, \\
U_{\text{eff},z} &= \frac{w_1 g^{(1)}_z U^{(1)}_z + w_2 \left(\kappa_{\text{ext},z} + \kappa_{\text{am},z}\right)}{g_{\text{eff},z}}, \\
\psi_{\text{eff},z,t} &= \frac{w_1 g^{(1)}_z \psi^{(1)}_{z,t} + w_2 \left(\kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}\right)}{g_{\text{eff},z}}.
\end{aligned} \tag{5}
$$

Averaging products with $g_z$ avoids cross-terms and preserves closed-form inversion. During lag roll-forward, our controller blends Eq. (2) and Eq. (3) predictions by $(w_{1,z,t}, w_{2,z,t})$ and advances both $T_{m,z,t}$ and $\bar{T}_{m,z,t}$.

Under heavy-tailed errors, we replace the symmetric error-scaled buffers of [10] with an online direct-quantile update inspired by adaptive conformal inference (ACI) [21]. From blended residual $\epsilon^{\text{eff}}_{z,t} = w_{1,z,t}\epsilon^{(1)}_{z,t} + w_{2,z,t}\epsilon^{(2)}_{z,t}$, one-sided scores are $v^{\text{lo}}_{z,t} = \max(0, -\epsilon^{\text{eff}}_{z,t})$ and $v^{\text{hi}}_{z,t} = \max(0, \epsilon^{\text{eff}}_{z,t})$. A delay-aligned eligibility buffer restricts updates to occupied steps not yet released as vacant so idle periods never inflate margins. Asymmetric quantiles $\zeta^{\text{lo}}_{z,t}$ and $\zeta^{\text{hi}}_{z,t}$ update with miscoverage rate $\alpha_{\text{aci}} = 0.04$ ($96\%$ one-sided target), step $\eta_{\text{aci}}$, and upper bound $B_{\max}$:

$$
\begin{aligned}
\zeta^{\text{lo}}_{z,t} &= \operatorname{clip}\!\left(\zeta^{\text{lo}}_{z,t-1} + \eta_{\text{aci}}\big(\mathbb{I}[v^{\text{lo}}_{z,t} > \zeta^{\text{lo}}_{z,t-1}] - \alpha_{\text{aci}}\big),\ 0,\ B_{\max}\right), \\
\zeta^{\text{hi}}_{z,t} &= \operatorname{clip}\!\left(\zeta^{\text{hi}}_{z,t-1} + \eta_{\text{aci}}\big(\mathbb{I}[v^{\text{hi}}_{z,t} > \zeta^{\text{hi}}_{z,t-1}] - \alpha_{\text{aci}}\big),\ 0,\ B_{\max}\right).
\end{aligned} \tag{6}
$$

We floor each quantile with the BMA predictive standard deviation $\sigma_{\text{BMA},z,t}$, combining within-model error and between-model disagreement. Each occupant emits $70\text{ W}$ of body heat [3]. Dividing $70\text{ W}$ by total zone stiffness gives the single-occupant shift $\Delta T_{\text{occ},z,t} = 70 / (1/g_{\text{eff},z} + U_{\text{eff},z} + G_{z,t-1})$. Combining these terms and clipping to $[B_{\min}, B_{\max}]$ yields:

$$
\begin{aligned}
\sigma_{\text{BMA},z,t} &= \sqrt{w_{1,z,t}\,\text{MSE}_{1,z,t} + w_{2,z,t}\,\text{MSE}_{2,z,t} + w_{1,z,t} w_{2,z,t}\big(\epsilon^{(1)}_{z,t} - \epsilon^{(2)}_{z,t}\big)^2}, \\
B^{\text{lo}}_{z,t} &= \operatorname{clip}\!\left(\max(\zeta^{\text{lo}}_{z,t},\, \sigma_{\text{BMA},z,t}) + \rho_{\text{lo}}(t)\,\Delta T_{\text{occ},z,t},\ B_{\min},\ B_{\max}\right), \\
B^{\text{hi}}_{z,t} &= \operatorname{clip}\!\left(\max(\zeta^{\text{hi}}_{z,t},\, \sigma_{\text{BMA},z,t}) + \rho_{\text{hi}}(t)\,\Delta T_{\text{occ},z,t},\ B_{\min},\ B_{\max}\right).
\end{aligned} \tag{7}
$$

Directional weights $(\rho_{\text{lo}}(t), \rho_{\text{hi}}(t))$ emphasize $B^{\text{hi}}_{z,t}$ before the workday midpoint as arrivals warm rooms, then flip afterward to protect $T^{\text{lo}}$ during departures. Dispatch then enforces $[T^{\text{lo}} + B^{\text{lo}}_{z,t},\, T^{\text{hi}} - B^{\text{hi}}_{z,t}]$.

### 4.3 Module 2 (C2): Decoupled Occupancy Sensing and Cliff-Bounded Release

Coupling departure detection to the adaptive control model induces residual masking [20]. When an occupant leaves, rapid updates to $T_{m,z,t}$ and $b_{z,t}$ absorb the sustained $70\text{ W}$ drop across consecutive steps. This state absorption lowers departure signal-to-noise ratio and risks releasing occupied rooms.

We resolve this with a decoupled dual observer. Blended parameters from Eq. (5) drive control (dispatch and morning preheating) only, while an isolated shadow copy of the one-state model tracks $T_{z,t}$ without writes from Module 1. The shadow observer reads its clipped residual $\epsilon^{\text{sh}}_{z,t} = \operatorname{clip}(T_{z,t} - \hat{T}^{\text{sh}}_{z,t|t-1}, -3, 3)$ before updating its disturbance load at fast rate $\alpha_{\text{hp}} = 0.80$ (up from $0.50$ in [10]), keeping gain and $\bar{T}_{m,z,t}$ slow. This update order acts as a high-pass filter: slow ambient drift cancels rapidly, whereas sudden $70\text{ W}$ drops stay sharp.

Shadow residuals $\epsilon^{\text{sh}}_{z,t}$ feed the base controller's lag-aligned attribution pipeline [10], aligning $N_{t-1} - N_{t-2}$ with the step-$t$ residual reflecting $a_{t-2}$. Residuals are normalized by expected $70\text{ W}$ thermal sensitivity, centered on the AHU median, and scaled by the learned occupant signature. Departures are credited only when background median absolute deviation (MAD) stays below a strict ceiling. Each zone's scaled residual must round cleanly to an integer, with zone credits summing to the total count drop. Zones release once credits reach $\max(1, \lceil N_{\max} / V \rceil)$ from peak count $N_{\max}$.

Two safeguards complete release logic. First, because Round 2 schedules omit public holidays [2, 3], we test for empty workdays across the three-hour morning arrival window ($36$ steps). We estimate occupancy as $\hat{N}_{\text{occ}} = \max(0.7\,V, N_{\max})$, where $0.7\,V$ provides a Day-1 floor of $0.7$ occupants per zone before $N_{\max}$ is observed. With independent per-step arrival probability $1/36$, keeping false-holiday risk $(35/36)^{L_{\text{hol}} \hat{N}_{\text{occ}}}$ below $10^{-3}$ gives:

$$
L_{\text{hol}} = \operatorname{clip}\!\left(\left\lceil \frac{\ln(10^{-3})}{\hat{N}_{\text{occ}} \ln(35/36)} \right\rceil,\ 6,\ 36\right). \tag{8}
$$

Bounded between $0.5\text{ h}$ and $3.0\text{ h}$, Eq. (8) confirms empty holidays quickly in large buildings while waiting longer in small ones. Second, we expand downward release on vacated zones from $3.0\text{ K}$ in [10] to $5.0\text{ K}$ below $T^{\text{lo}}$. Stopping at the Section 3 comfort knee maximizes savings while keeping rare errors linear rather than quadratic.

### 4.4 Module 3 (C3): Arrival- and Tank-Inertia-Aware Morning Recovery Scheduling

Before opening, each AHU $k$ checks heating need inside a lookahead window that extends automatically on severe cold mornings. AHUs with negligible heating gaps or mild outdoor air fall back to the base controller's ramp. Otherwise, let $H$ be the steps remaining before opening. Using Module 1's blended dynamics, the scheduler tests up to six preheat lead times $\ell \in \{0, \dots, H\}$ across three profiles $\mu$: linear ramp, pressure-capped heating, and full capacity. Because airflow scales with $\sqrt{\text{pressure}}$, fan power grows as $\text{pressure}^{1.5}$ [3], which pressure capping curbs. Whenever a free-float check predicts cold zones at opening, zero-preheat leads are excluded.

All candidates roll out simultaneously in vectorized form over $H$ pre-morning steps and a two-hour post-opening window ($W = 24$). Initialized from the live boiler sensor, each rollout step enforces AHU limits and propagates boiler temperature $T_{w,t}$ via a first-order surrogate $T_{w,t+1} = T_{w,t} + 0.25(340 - T_{w,t})$ under active coil load ($> 100\text{ W}$) [2, 3]. Modeling this $20$ to $30\text{ min}$ inertia prevents underestimating recovery time. Entering each post-opening step $u \in \{1, \dots, W\}$, cold shortfall $\delta_{z,u} = \max(T^{\text{lo}} - \hat{T}_{z,H+u-1}, 0)$ is scored by the Kelvin-scaled penalty $5\,s(\delta_{z,u})$. Each step is weighted by arrival probability $P_{\text{any}}(u) = 1 - (35/36)^{u \hat{N}_{\text{occ}}}$ and scaled comfort weight $C_{\text{comf}} = C_0 (10 K / V)$. Here, $C_0 = 30{,}000\text{ W/K}$ matches base dispatch, and $10 K / V$ scales per-zone discomfort to per-AHU energy relative to a 10-zone-per-AHU reference. Summing rollout energy $\hat{E}_{k,t'}$ and expected arrival penalties gives:

$$
J(\ell, \mu) = \sum_{t'=1}^{H+W} \hat{E}_{k,t'} + \sum_{u=1}^{W} P_{\text{any}}(u)\, C_{\text{comf}} \sum_{z \in \mathcal{G}_k} 5\,s(\delta_{z,u}). \tag{9}
$$

Each AHU caches its chosen start and profile. Regular replanning is staggered so at most one AHU solves Eq. (9) per step, refreshing early only near opening or after sharp outdoor temperature shifts. During preheat, the dispatcher executes the selected profile and enforces its pressure cap when active.

### 4.5 Attributed Physics Hygiene

Alongside the three core modules, we evaluate three domain-grounded physics hygiene refinements separately in Section 6. First, raising the electric-to-gas weight from $1.90$ in [10] to $2.20$ aligns fan, chiller, and reheat costs with the simulator's energy and carbon objective. Second, a one-step evening boundary trim switches to idle on the final active step before closing, since $a_t$ acts after comfort scoring ends. Third, after cooling-dominated days, a guarded night flush cools warm zones using $100\%$ outdoor air at minimum fan pressure with the chiller off. Logging exact flush airflow keeps identification clean. Appendix C gives full matrix equations, detailed data flow, pseudocode, hyperparameters, and exact guard thresholds.
