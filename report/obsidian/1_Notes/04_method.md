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

## 4. ==Method==

### 4.1 Overview and Base Controller

Our controller augments the open-source heat-balance baseline [10] with three drop-in modules and a separate physics hygiene layer. As Figure 1 shows, each incoming observation $o_t$ splits across three specialized paths before feeding a shared closed-form dispatcher. Thermal identification and conformal margin calibration adapt each zone's dynamics and safety bounds online. In parallel, decoupled occupancy sensing detects departures and empty holidays without interference from adaptive control updates. Before morning opening, a per-AHU recovery scheduler selects preheat start times and fan pressure ceilings.

![Figure 1 placeholder](figures/fig1_architecture.png)

```text
+---------------------------------------------------------------------------------+
|  LIVE OBSERVATION o_t (T_z, T_oat, N_t, schedule, plant) + STATIC METADATA      |
|  (zone areas A_z, comfort band [T^lo, T^hi], AHU-zone map {G_k})                |
+----------------------------------------+----------------------------------------+
                                         |
            +----------------------------+----------------------------+
            |                            |                            |
            v                            v                            v
+-----------------------+  +---------------------------+  +-----------------------+
| MODULE 1 (Sec. 4.2)   |  | MODULE 2 (Sec. 4.3)       |  | MODULE 3 (Sec. 4.4)   |
| Thermal ID & Safety   |  | Decoupled Occupancy Sense |  | Morning Recovery      |
|                       |  |                           |  |                       |
| - 1-State Base (Eq.2) |  | - Isolated 1-State Shadow |  | - Uses M1 dynamics +  |
| - 2-State Gated RLS + |  |   Observer (high-pass     |  |   boiler water lag    |
|   2x2 Kalman (Eq.3)   |  |   alpha_hp = 0.80; NO     |  |   T_{w,t} + arrival   |
| - Online BMA (Eq.4-5) |  |   writes from M1/BMA)     |  |   risk P_any(u)       |
|   -> g_eff,U_eff,psi  |  | - Lag-aligned departure   |  | - Vectorized per-AHU  |
| - Asymmetric ACI +    |  |   attribution (MAD floor) |  |   rollout (Eq.9),     |
|   70W margin (Eq.6-7) |  | - Binomial holiday test   |  |   staggered 1 AHU/step|
|   -> [T^lo+B^lo,      |  |   L_hol (Eq.8) + cliff-   |  |   -> lead l*, profile |
|       T^hi-B^hi]      |  |   bounded release (-5 K)  |  |   mu*, fan cap        |
+-----------+-----------+  +-------------+-------------+  +-----------+-----------+
            |                            |                            |
            | (dynamics + margins)       | (released zones/holidays)  | (preheat plan)
            +----------------------------+----------------------------+
                                         |
                                         v
            +---------------------------------------------------------+
            |  SHARED CLOSED-FORM DISPATCHER (Base Controller [10])   |
            |  + SEPARATE PHYSICS HYGIENE LAYER (Sec. 4.5):           |
            |    (i) reward-aligned elec/gas weight                   |
            |   (ii) 1-step evening boundary trim                     |
            |  (iii) guarded free-cooling night flush                 |
            |                                                         |
            |  1) Lag roll-forward using a_{t-1}                      |
            |  2) Per-AHU compact grid search + closed-form Eq.(2)    |
            |     inversion for zone dampers & reheat power           |
            +----------------------------+----------------------------+
                                         |
                                         v
            Hybrid Action a_t = (a_t^disc, a_t^cont) --> Building Simulator --> o_{t+1}
```

**Figure 1:** Closed-loop architecture of our controller. Observations $o_t$ feed three drop-in modules and a separate physics hygiene layer added to the base controller [10]. Module 1 blends one-state and two-state zone models with adaptive conformal safety buffers. Module 2 runs a high-pass shadow observer for departure attribution and binomial holiday confirmation. Module 3 schedules per-AHU morning recovery under boiler water inertia and stochastic arrival risk. All paths feed the shared closed-form dispatcher that outputs hybrid actions $a_t$.

In the base controller [10], each zone $z \in \{1, \dots, V\}$ served by AHU $k$ ($z \in \mathcal{G}_k$) follows a one-state thermal model. Evaluating temperature-dependent heat loss implicitly at step $t+1$ yields a semi-implicit heat balance that stays numerically stable at high airflow:

$$
\hat{T}_{z,t+1} = \frac{T_{z,t} + g_z \left( G_{z,t} T_{\text{sa},k,t} + Q_{z,t} + \psi_{z,t} \right)}{1 + g_z \left( G_{z,t} + U_z \right)}. \tag{2}
$$

Here, $g_z$ is the thermal gain in Kelvin per watt over one $\Delta t$ step. It initializes as $g_{0,z} = \Delta t / (C_{\text{air}} A_z)$ from per-area air heat capacity $C_{\text{air}}$. The control inputs are the airflow heat-transfer rate $G_{z,t}$ (in watts per Kelvin, proportional to zone airflow), AHU supply temperature $T_{\text{sa},k,t}$, and local reheat power $Q_{z,t}$. A fixed structural conductance $U_z$ (in watts per Kelvin), set proportionally to $A_z$, models heat exchange with surrounding surfaces. The passive forcing term $\psi_{z,t} = q_{z,t} + U_z \bar{T}_{m,z,t}$ sums an online disturbance load $q_{z,t}$ (in watts) and exchange with a smoothed temperature $\bar{T}_{m,z,t}$. Because $\bar{T}_{m,z,t}$ is an exponential moving average of past air readings treated as an exogenous forcing input, the base model remains one-state. At each step, the base controller updates $g_z$ and $q_{z,t}$ online from recent one-step prediction residuals.

Before choosing actions at step $t$, the controller compensates for sensor lag by rolling $T_{z,t}$ forward once using Eq. (2) and the in-flight action $a_{t-1}$. From this current-temperature estimate, the dispatcher searches a compact per-AHU grid over static pressure, supply temperature, and recirculation fraction, plus an off mode. At each grid point, inverting Eq. (2) gives every zone's cheapest damper opening and reheat power in closed form. The dispatcher selects the point minimizing weighted electric power, gas reheat power, and penalized excursions outside noise-margined active target bounds. The base controller also infers vacated rooms from drops in $N_t$ and relaxes their target bounds, a pipeline we decouple and harden in Section 4.3.

### 4.2 Scale-Adaptive Thermal Identification and Conformal Margins

Zones in unseen buildings differ widely in thermal capacity and input excitation, so no single fixed model or static size rule dominates across rooms and operating regimes. Small, fast-responding zones exhibit large per-watt temperature swings that amplify estimation variance under weak excitation yet expose coupling bias during active heating or cooling. Conversely, large zones store substantial heat in their walls and floors and respond slowly. To approximate the simulator's unobserved 2D wall-temperature field from Section 3, we introduce a model-defined scalar mass temperature $T_{m,z,t}$ per zone, shown in Figure 2(a). Unlike the base controller's exogenous moving average $\bar{T}_{m,z,t}$, $T_{m,z,t}$ is a jointly filtered, outdoor-coupled latent state.

![Figure 2(a) placeholder](figures/fig2a_thermal_id.png)

**Figure 2(a):** Zoom-in view of Module 1. Each zone pairs the one-state base model with a two-state estimator updated via per-channel gated recursion and a $2 \times 2$ Kalman filter. Online Bayesian model averaging weights both models by causal forecast error and blends their heat-balance rates. Asymmetric adaptive conformal margins then tighten the active comfort band using blended residuals, ensemble variance, and directional occupant-load shifts.

We index the one-state base model by $j=1$ and our two-state estimator by $j=2$. The two-state estimator couples air and latent mass temperatures through a five-parameter semi-implicit evolution:

$$
\begin{aligned}
\hat{T}^{(2)}_{z,t+1} &= \frac{T_{z,t} + g^{(2)}_z \left(G_{z,t} T_{\text{sa},k,t} + Q_{z,t}\right) + \kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}}{1 + g^{(2)}_z G_{z,t} + \kappa_{\text{ext},z} + \kappa_{\text{am},z}}, \\
T_{m,z,t+1} &= (1 - \alpha_m - \alpha_{me})\, T_{m,z,t} + \alpha_m T_{z,t} + \alpha_{me} T_{\text{oat},t}.
\end{aligned} \tag{3}
$$

Here, $g^{(2)}_z$ is the learned thermal gain, while $\kappa_{\text{ext},z}$ and $\kappa_{\text{am},z}$ are dimensionless outdoor-envelope and air-to-mass coupling rates that absorb $g^{(2)}_z$ directly. Similarly, the baseline drift $q_{\text{base},z,t} = q_{0,z} + q_{\text{sch},z} h_t + b_{z,t}$ is parameterized directly in Kelvin per step, contrasting with Watt-valued $q_{z,t}$ in Eq. (2). It sums a constant offset, a scheduled-hours offset with indicator $h_t \in \{0, 1\}$, and a residual bias $b_{z,t}$. Here, $b_{z,t}$ is a fast exponentially weighted moving average of recent prediction errors that absorbs unmodeled load shifts. Fixed rates $\alpha_m$ and $\alpha_{me}$ govern how quickly $T_{m,z,t}$ tracks room air and outdoor air $T_{\text{oat},t}$. Rewriting Eq. (3) as a temperature-change regression yields five scaled physical regressors: HVAC power, outdoor difference, mass-to-air difference, constant baseline, and $h_t$. Because $T_{m,z,t}$ is unobserved, a $2 \times 2$ Kalman filter [17] jointly tracks the filtered state $(\hat{T}_{z,t|t}, T_{m,z,t})^\top$ under the linear state-space dynamics of Eq. (3). Each new air-temperature reading therefore corrects $T_{m,z,t}$ directly rather than letting latent-mass errors accumulate.

Standard regularized recursive estimation drifts during idle nights. When equipment shuts off, HVAC power vanishes, yet the constant regressor keeps total excitation above any scalar threshold. Updates therefore run every night step, letting prior regularization draw the learned thermal gain steadily back toward its initial value. We eliminate this drift with per-channel gated recursive estimation. At each step, a per-channel excitation mask freezes both the parameter update and prior shrinkage for every channel whose regressor stays below an activity threshold. In addition, the schedule-offset channel updates only during a brief transition window after schedule changes, avoiding daytime collinearity with the constant baseline. A Joseph-form symmetric covariance update and active-only variance inflation keep inactive parameters and uncertainties strictly unchanged overnight while guaranteeing positive semi-definiteness.

Because neither model dominates every zone and operating regime, we blend both per zone via online Bayesian model averaging (BMA) [18, 19]. Each model $j \in \{1, 2\}$ tracks an exponentially weighted mean squared error $\text{MSE}_{j,z,t}$ from its causal pre-update one-step error $\epsilon^{(j)}_{z,t} = T_{z,t} - \hat{T}^{(j)}_{z,t}$:

$$
\begin{aligned}
\text{MSE}_{j,z,t} &= (1 - \beta)\,\text{MSE}_{j,z,t-1} + \beta\,\big(\epsilon^{(j)}_{z,t}\big)^2, \\
w_{2,z,t} &= (1 - \gamma)\,w_{2,z,t-1} + \gamma\,\operatorname{clip}\!\left(\operatorname{sigmoid}\!\left(\tau \log \frac{\max(\text{MSE}_{1,z,t}, \varepsilon_0)}{\max(\text{MSE}_{2,z,t}, \varepsilon_0)}\right),\ w_{\min},\ w_{\max}\right).
\end{aligned} \tag{4}
$$

Here, $\beta$ and $\gamma$ are smoothing rates, $\tau$ controls sharpness, $\varepsilon_0$ guards against zero division, and $w_{1,z,t} = 1 - w_{2,z,t}$. The log-ratio makes weighting scale-invariant across quiet and noisy thermal regimes, while clipping to $[w_{\min}, w_{\max}]$ prevents permanent lockout across weather shifts after a brief warmup. Writing $(g^{(1)}_z, U^{(1)}_z, \psi^{(1)}_{z,t})$ for the base model's Eq. (2) parameters and omitting weight time indices, we average both models' heat-balance rates directly:

$$
\begin{aligned}
g_{\text{eff},z} &= w_1 g^{(1)}_z + w_2 g^{(2)}_z, \\
U_{\text{eff},z} &= \frac{w_1 g^{(1)}_z U^{(1)}_z + w_2 \left(\kappa_{\text{ext},z} + \kappa_{\text{am},z}\right)}{g_{\text{eff},z}}, \\
\psi_{\text{eff},z,t} &= \frac{w_1 g^{(1)}_z \psi^{(1)}_{z,t} + w_2 \left(\kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}\right)}{g_{\text{eff},z}}.
\end{aligned} \tag{5}
$$

In Eq. (2), $U_z$ and $\psi_{z,t}$ always enter multiplied by $g_z$. Averaging these heat-balance products directly avoids cross-terms and preserves Eq. (2)'s exact closed-form inversion, yielding a denominator-weighted combination of the two models.

Even with scale-adaptive models, symmetric error-scaled margins either waste energy in quiet zones or under-protect volatile rooms during heavy-tailed transitions. We therefore replace symmetric buffers with online adaptive conformal inference (ACI) [21] margins calibrated from the blended residual $\epsilon^{\text{eff}}_{z,t} = w_{1,z,t}\epsilon^{(1)}_{z,t} + w_{2,z,t}\epsilon^{(2)}_{z,t}$. Because cold excursions ($\epsilon^{\text{eff}}_{z,t} < 0$) threaten $T^{\text{lo}}$ and warm excursions ($\epsilon^{\text{eff}}_{z,t} > 0$) threaten $T^{\text{hi}}$, we define one-sided scores $v^{\text{lo}}_{z,t} = \max(0, -\epsilon^{\text{eff}}_{z,t})$ and $v^{\text{hi}}_{z,t} = \max(0, \epsilon^{\text{eff}}_{z,t})$. To prevent idle nights, holidays, and released rooms from inflating daytime buffers, updates run strictly on occupied, non-released comfort steps aligned across sensor lag via an eligibility queue. On each eligible step $t$, each zone updates asymmetric quantiles $\zeta^{\text{lo}}_{z,t}$ and $\zeta^{\text{hi}}_{z,t}$, bounded by $B_{\max}$, using miscoverage $\alpha_{\text{aci}} = 0.04$ and step size $\eta_{\text{aci}}$:

$$
\begin{aligned}
\zeta^{\text{lo}}_{z,t} &= \operatorname{clip}\!\left(\zeta^{\text{lo}}_{z,t-1} + \eta_{\text{aci}}\big(\mathbb{I}[v^{\text{lo}}_{z,t} > \zeta^{\text{lo}}_{z,t-1}] - \alpha_{\text{aci}}\big),\ 0,\ B_{\max}\right), \\
\zeta^{\text{hi}}_{z,t} &= \operatorname{clip}\!\left(\zeta^{\text{hi}}_{z,t-1} + \eta_{\text{aci}}\big(\mathbb{I}[v^{\text{hi}}_{z,t} > \zeta^{\text{hi}}_{z,t-1}] - \alpha_{\text{aci}}\big),\ 0,\ B_{\max}\right).
\end{aligned} \tag{6}
$$

Whenever a recent error exceeds the quantile, the buffer widens; otherwise, it relaxes gradually to save energy. Before dispatch, we floor each quantile with the law-of-total-variance predictive standard deviation $\sigma_{\text{BMA},z,t}$, capturing both within-model error and between-model disagreement. We also add a directional buffer for an unannounced $70\text{ W}$ occupant shift, $\Delta T_{\text{occ},z,t} = 70 / (1/g_{\text{eff},z} + U_{\text{eff},z} + G_{z,t-1})$. Its denominator is total thermal stiffness including prior airflow $G_{z,t-1}$:

$$
\begin{aligned}
\sigma_{\text{BMA},z,t} &= \sqrt{w_{1,z,t}\,\text{MSE}_{1,z,t} + w_{2,z,t}\,\text{MSE}_{2,z,t} + w_{1,z,t} w_{2,z,t}\big(\epsilon^{(1)}_{z,t} - \epsilon^{(2)}_{z,t}\big)^2}, \\
B^{\text{lo}}_{z,t} &= \operatorname{clip}\!\left(\max(\zeta^{\text{lo}}_{z,t},\, \sigma_{\text{BMA},z,t}) + \rho_{\text{lo}}(t)\,\Delta T_{\text{occ},z,t},\ B_{\min},\ B_{\max}\right), \\
B^{\text{hi}}_{z,t} &= \operatorname{clip}\!\left(\max(\zeta^{\text{hi}}_{z,t},\, \sigma_{\text{BMA},z,t}) + \rho_{\text{hi}}(t)\,\Delta T_{\text{occ},z,t},\ B_{\min},\ B_{\max}\right).
\end{aligned} \tag{7}
$$

Before the workday midpoint, $(\rho_{\text{lo}}(t), \rho_{\text{hi}}(t))$ weights the upper margin more strongly as arrivals warm rooms toward $T^{\text{hi}}$, then flips afterward as departures cool rooms toward $T^{\text{lo}}$. Clipping to $[B_{\min}, B_{\max}]$ yields asymmetric active target bounds $[T^{\text{lo}} + B^{\text{lo}}_{z,t},\, T^{\text{hi}} - B^{\text{hi}}_{z,t}]$ for closed-form dispatch.

### 4.3 Decoupled Occupancy Sensing and Cliff-Bounded Release

Adaptive thermal tracking on the control path creates a subtle conflict on the sensing path, shown in Figure 2(b). When an occupant leaves a room, the zone loses $70\text{ W}$ of body heat. Because $\epsilon^{(2)}_{z,t}$ is computed before each step's parameter update, absorption does not occur in isolation on a single step. Instead, as a departure's cooling transient unfolds across consecutive steps, rapid updates to $T_{m,z,t}$, $b_{z,t}$, and the five-parameter model absorb the sustained heat drop. This state absorption also inflates residual variance and weakens departure signal-to-noise ratio, a concrete instance of residual masking [20]. Masking risks crediting the wrong room, triggering costly comfort penalties when the controller relaxes bounds on an occupied zone.

![Figure 2(b) placeholder](figures/fig2b_decoupled_sensing.png)

**Figure 2(b):** Zoom-in comparison of coupled adaptive sensing versus Module 2. Both paths share measured air temperatures $T_{z,t}$, while only the blended control model drives dispatch. Under coupled sensing, rapid updates to $T_{m,z,t}$ and $b_{z,t}$ absorb sustained $70\text{ W}$ heat drops across steps and mask departures. Running an isolated high-pass shadow observer preserves sharp step residuals for departure attribution alongside binomial holiday confirmation and cliff-bounded release.

To resolve this conflict, we introduce a decoupled dual-observer design. The blended parameters from Eq. (5) drive control dispatch exclusively. In parallel, an isolated shadow copy of the one-state thermal model tracks every zone's air temperature from $T_{z,t}$. Its parameters and its own isolated copy of $\bar{T}_{m,z,t}$ are never modified by the two-state estimator or BMA. Crucially, the shadow observer computes its one-step residual before updating its disturbance load estimate at a fast rate $\alpha_{\text{hp}} = 0.80$, while keeping its gain and $\bar{T}_{m,z,t}$ slowly adapting. This update order acts as a high-pass filter on thermal loads. Sustained ambient drift cancels within a few steps, while sudden $70\text{ W}$ departures stay sharp in the pre-update residual.

We feed these clean shadow residuals directly into the base controller's lag-aligned departure attribution pipeline [10]. An explicit one-step buffer aligns $N_{t-1} - N_{t-2}$ with the two-step delayed shadow residual at step $t$. When the buffered count drops, we normalize each zone's shadow residual by its expected $70\text{ W}$ shift. We then center it against AHU medians (or the building median for small groups) and scale by the single-occupant signature. A departure is credited only when the leading zone exceeds the scaled median absolute deviation noise floor. Target bounds relax once credits reach estimated capacity $\max(1, \lceil N_{\max} / V \rceil)$ from peak count $N_{\max}$.

Two statistical and physical safeguards complete occupancy release. First, to confirm empty holidays without a fixed wait time, we model arrivals across a three-hour morning window ($36$ five-minute steps) over $\hat{N}_{\text{occ}} = \max(0.7\,V, N_{\max})$ expected occupants. Because $N_{\max}$ initializes at zero, the $0.7\,V$ floor automatically protects the first day before any occupancy peak is observed. Modeling each occupant as arriving independently with per-step probability $1/36$ leaves each unarrived with probability $35/36$ per step, so zero arrivals over $L_{\text{hol}}$ steps occur with probability $(35/36)^{L_{\text{hol}} \hat{N}_{\text{occ}}}$. Requiring this false-holiday risk to fall below $10^{-3}$ gives the confirmation horizon in steps:

$$
L_{\text{hol}} = \operatorname{clip}\!\left(\left\lceil \frac{\ln(10^{-3})}{\hat{N}_{\text{occ}} \ln(35/36)} \right\rceil,\ 6,\ 36\right). \tag{8}
$$

Bounded between $0.5\text{ h}$ and $3.0\text{ h}$, Eq. (8) confirms empty holidays rapidly in large buildings while waiting longer in small buildings to avoid premature setback. Second, when a zone is released during an active workday, we cap its downward target relaxation at $5.0\text{ K}$ below $T^{\text{lo}}$. This cap sits directly at the Section 3 comfort penalty knee, keeping any rare misattribution linear rather than hitting the quadratic cliff.

### 4.4 Arrival- and Tank-Inertia-Aware Morning Recovery Scheduling

During unoccupied pre-morning hours, heuristic pre-conditioning ramps ignore building-specific thermal inertia, boiler warm-up lag, and stochastic morning arrivals. Starting too early wastes overnight heating energy, whereas starting too late on a severe cold morning leaves rooms below $T^{\text{lo}}$ when occupants arrive. We resolve this trade-off with a vectorized per-AHU morning recovery scheduler, illustrated in Figure 2(c).

![Figure 2(c) placeholder](figures/fig2c_morning_recovery.png)

**Figure 2(c):** Zoom-in view of Module 3. Within the pre-morning window, each heating-dominated AHU evaluates a compact grid of candidate preheat leads and pressure-capped profiles using blended two-state dynamics and boiler supply-water inertia. Candidates are scored by total rollout energy plus arrival-weighted post-opening comfort penalties, with staggered per-AHU replanning to stay within the CPU budget.

The scheduler activates per AHU $k$ within a pre-morning lookahead window that extends automatically on severe cold mornings when room heating gaps are large. AHUs with negligible heating gap or mild outdoor air bypass predictive heating and fall back to the base controller's heuristic ramp. Otherwise, let $H$ denote the remaining pre-morning steps before opening. Using blended night and day dynamics from Module 1, it tests up to six candidate leads $\ell \in \{0, \dots, H\}$. Each lead pairs with three profiles $\mu$: linear ramping, pressure-capped heating against superlinear ($\text{pressure}^{1.5}$) fan spikes, and full capacity. A fast free-float check excludes zero-preheat candidates, requiring $\ell \ge \min(3, H)$ whenever staying off would leave any zone cold at opening.

Across the pre-morning horizon $H$ and a two-hour post-opening arrival window of $W = 24$ steps, all candidate trajectories roll out simultaneously in vectorized form. Each rollout step enforces closed-form AHU limits (recirculation caps, discharge bounds, fan laws, and coil capacities) while tracking boiler supply-water temperature $T_{w,t}$ from the current boiler sensor. While idle, $T_{w,t}$ cools gradually toward standby; once coil demand activates, $T_{w,t}$ warms smoothly over roughly $20$ to $30\text{ min}$. Modeling this boiler tank inertia prevents the scheduler from underestimating heating time when the water loop starts cold.

After opening, occupants arrive gradually rather than all at once. Entering each post-opening step $u \in \{1, \dots, W\}$, the rollout scores shortfall $\delta_{z,u} = \max(T^{\text{lo}} - \hat{T}_{z,H+u-1}, 0)$ via $5\,s(\delta_{z,u})$ in effective Kelvin. Each step is weighted by the arrival probability $P_{\text{any}}(u) = 1 - (35/36)^{u \hat{N}_{\text{occ}}}$ and the building-scaled weight $C_{\text{comf}} = C_0 (10 K / V)$. Here, $C_0$ converts zone-Kelvin penalties to watts, while $10 K / V$ matches the reward's per-AHU energy normalization against per-zone discomfort averaging. Summing rollout energy and expected arrival penalties yields the candidate objective:

$$
J(\ell, \mu) = \sum_{t'=1}^{H+W} \hat{E}_{k,t'} + \sum_{u=1}^{W} P_{\text{any}}(u)\, C_{\text{comf}} \sum_{z \in \mathcal{G}_k} 5\,s(\delta_{z,u}). \tag{9}
$$

Here, $\hat{E}_{k,t'}$ denotes AHU $k$'s weighted electric-plus-gas power at rollout step $t'$. To respect CPU budgets on multi-AHU buildings, each AHU caches its selected start time and profile. Regular replanning is staggered so at most one AHU solves Eq. (9) per step, refreshing early only when an AHU lacks a plan near opening or outdoor air shifts sharply. Once preheating begins, the closed-form dispatcher executes the selected profile directly and enforces the static-pressure ceiling whenever the pressure-capped profile is active.

### 4.5 Attributed Physics Hygiene

Beyond the three core algorithmic modules above, we evaluate three domain-grounded physics hygiene refinements in a separate ablation row in Section 6. First, we align the dispatcher's internal electric-to-gas weight with the simulator's combined energy and carbon reward ratio so fan, chiller, and reheat trade-offs reflect true objective costs. Second, we apply a phase-aligned evening boundary trim on the final active step before scheduled closing. Action $a_t$ acts over that interval and governs zone temperature at closing, after comfort scoring ends. Switching to idle setback one step early therefore saves energy safely.

Third, we add a guarded free-cooling night flush after cooling-dominated days. When prior-day chiller energy exceeded reheat energy, an idle pre-morning AHU may flush warm zones with full outdoor air at minimum static pressure and the chiller off. Guards verify cool outdoor air relative to indoor air and keep all zones safely above $T^{\text{lo}}$ with at least one warm zone. Logging exact flush airflow keeps online identification uncorrupted. Appendix C provides the exact Joseph-form and Kalman matrix equations, per-step pseudocode, and complete hyperparameter table covering conformal margins, holiday confirmation, morning recovery scheduling, and physics hygiene thresholds.
