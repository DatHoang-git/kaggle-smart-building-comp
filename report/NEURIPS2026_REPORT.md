# Scale-Adaptive Decoupled Dual-Observer Control for Zero-Shot HVAC

**Authors:** Hoang Dat, Huu Canh, Thanh Hung

## Abstract

Zero-shot HVAC control of unseen buildings and climates is a delayed hybrid POMDP with a CPU budget of about $10\text{ ms}$ per step and a comfort penalty that dominates energy cost. Starting from a public physics-inversion controller, we identify two tensions. First, one-state and two-state zone models trade bias for variance differently in small and large zones. Second, an adaptive observer absorbs the $70\text{ W}$ step of a departing occupant into its own states, which weakens departure detection (*state absorption*). We blend the two models per zone by online prequential Bayesian model averaging (BMA) and run departure detection on a separate rigid observer. On 12 unseen generated buildings, this lowers loss by $0.77\%$ (9 of 12 buildings) and one-step forecast error by $20.5\%$, whereas a public controller tuned offline by CMA-ES regresses by $0.49\%$; adding our observer to that controller recovers $0.84\%$ (10 of 12, sign test $p = 0.039$). Our submitted observer scores $0.00953$ on the public leaderboard.

## 1. Introduction

Heating and cooling account for about $31\%$ of global energy use [1]. Most of it is run by rule-based controllers, because model-based controllers need a model of each building, and building one is expensive. The NeurIPS 2026 Smart Buildings Challenge [2] asks for a single policy that controls unseen office buildings under unseen weather for 30 days at 5-minute steps, from metadata and sensor streams alone, on the Smart Buildings Control Suite [3]. Four properties make this hard:

- **C1, zero-shot shift.** Buildings differ in size, zone count, AHU topology, envelope and climate; nothing is tuned per building.
- **C2, delayed partial observability.** Zone thermal mass and per-zone occupancy are hidden; only the building-wide occupant count is observed, and readings lag the actions.
- **C3, asymmetric reward.** Being $1\text{ K}$ outside the comfort band for every present occupant costs more than ten times the typical total loss per step.
- **C4, latency.** The policy must run on CPU, within about $10\text{ ms}$ per step.

Rule-based sequences [4] satisfy C4 but ignore thermal inertia and departures. Reinforcement learning [5, 6] must learn C1 and C2 from simulation, which is costly on CPU. Offline tuning of controller constants [7] can overfit the tuning set, and multi-step MPC [8] needs a model that zero-shot control does not have. Online grey-box identification with closed-form inversion [9] satisfies all four constraints, and the strongest public controllers of this challenge belong to this family [10, 11]. We build on one of them and make three contributions:

1. **Scale-adaptive identification.** A two-state zone model with selective-channel MAP-RLS, blended with the one-state prior by online prequential BMA in the conductance domain (Sections 4.2–4.3).
2. **Decoupled dual observer.** We show that coupling departure detection to an adaptive observer absorbs the departure signal, and we isolate detection on a rigid shadow observer (Section 4.4).
3. **Out-of-distribution evaluation.** A test suite of 12 generated buildings never used for tuning, calibrated against a measured switching-noise floor. It shows that online adaptation transfers where offline constant tuning does not (Section 6.1).

## 2. Problem Formulation and System Physics

Each episode pairs an unseen building of $V$ zones served by $K$ air-handling units (AHUs), with zone sets $\mathcal{G}_a$, with an unseen weather trajectory, over $T = 8{,}640$ steps of $\Delta t = 300\text{ s}$. Observations $o_t$ contain zone air temperatures $T_{a,z,t}$, the outdoor temperature $T_{\text{oat},t}$, the building-wide occupant count $N_t$, the comfort schedule and band $[T^{\text{lo}}, T^{\text{hi}}]$, and static metadata (zone areas $A_z$, the AHU graph). Actions are hybrid: $a^{\text{disc}}_t \in \{0,1\}^{K+1}$ switches each AHU and the hot-water pump, and $a^{\text{cont}}_t \in [-1,1]^{3K+2+2V}$ sets supply temperature, static pressure and recirculation per AHU, water temperature and pump pressure, and damper and reheat per zone. One action is always in flight: the reading returned after $a_t$ still reflects the plant before $a_t$ acts. $N_t$ lags the simulator by one step, and our detector waits one further step to align counts with temperature innovations.

We split control into three coupled layers: **(L1)** online identification of zone dynamics and the hidden mass temperature $T_{m,z}$; **(L2)** inference of hidden context, namely which zones occupants leave and unannounced holidays; and **(L3)** dispatch under hard actuator limits.

**Reward.** Let $\delta_z = \max(0,\ T^{\text{lo}} - T_{a,z},\ T_{a,z} - T^{\text{hi}})$ and let $n_z$ be the occupants of zone $z$. The simulator scores the productivity shortfall

$$
s(\delta) = \begin{cases} \delta/5, & \delta \le 5\text{ K},\\ 1 + \left(\frac{\delta - 5}{5}\right)^2, & \delta > 5\text{ K}, \end{cases}
\qquad
p_t = \frac{\sum_z n_z\, s(\delta_z)}{\sum_z n_z}\ \ (p_t = 0 \text{ if } N_t = 0), \tag{1}
$$

and combines it with energy cost $e_t$ and carbon $c_t$, each normalized by reference rates of $80\text{ kW}$ electric and $205\text{ kW}$ gas per AHU (not capped): $r_t = -(0.6\,p_t + 0.2\,e_t + 0.2\,c_t)$. The score is the mean loss $-\frac{1}{T}\sum_t r_t$ (lower is better), averaged over scenarios. Table 1 lists the plant constraints and where the loss comes from.

**Table 1:** Plant constraints (from the simulator source) and loss anatomy of the base controller on our 18-scenario pool (6 training scenarios and 12 generated buildings, 3 per climate).

| Property | Value | Consequence |
| :--- | :--- | :--- |
| Scale (evaluated pool) | $V \in [22, 64]$ zones, $K \in [3, 7]$ AHUs | One policy must cover a 3× range |
| AHU | Cooling only, COP $3.5$; recirculation $\le 0.70$ | All heating goes through zone reheat; with $T_{\text{ret}} = 294\text{ K}$ the mixed air is below the lowest supply setpoint once $T_{\text{oat}} < -9^\circ\text{C}$ |
| Fan | $P_{\text{fan}} = \dot V\,\Delta P\,(2-\rho)/0.9$, $\Delta P \ge 200\text{ Pa}$ | At fixed damper, power grows as $\Delta P^{1.5}$ ($31.6\times$ from $200$ to $2{,}000\text{ Pa}$) |
| Zone | Damper $\ge 0.10$; discharge $\le 308.15\text{ K}$; $70\text{ W}$ per occupant | Reheat capacity is bounded; a departure is a small heat step |
| Loss anatomy | Fairbanks $43.6\%$ of total loss (carbon $60\%$ of it), Minneapolis $23.8\%$; Phoenix and Singapore $\approx 80\%$ energy cost; comfort $0.4$–$15\%$ | Cold climates dominate the score, but the comfort weight sets the margins that drive energy |

## 3. Related Work

We group prior work by which layer it addresses (Table 2).

**Rules and feedback.** PI loops and ASHRAE Guideline 36 sequences [4] are fast and safe but have no model of thermal inertia and no notion of occupancy beyond the schedule. In this challenge the starter-kit PI controller scores $0.07414$ on the Round 2 public leaderboard, against $0.0095$–$0.0099$ for physics-inversion controllers.

**Reinforcement learning.** Deep and residual RL [5, 6] can learn long-horizon strategies, but here it must learn identification and occupancy inference implicitly, across topologies it has not seen, with a CPU-bound simulator. Zero-shot building control was first framed as combining system identification with model-based RL [1].

**Offline tuning.** CMA-ES [7] tunes scalar constants of a fixed controller. A public fork tunes 23 constants of the base controller we use [12]; Section 6.1 shows it improves the public score but regresses on unseen buildings.

**Model predictive control.** MPC is the most studied approach to building control [8, 13], but modelling each building is its main cost. A multi-step planner with a physics prior in this challenge scored $0.0182$, and $0.0160$ after refinement, on the public leaderboard, and degraded most in large rooms [14].

**Online grey-box identification with inversion.** RC grey-box models [15] identified online by recursive least squares [16] transfer zero-shot. Shieh and Fu [9] showed that online identification can replace a floor-plan prior and beat Guideline 36 in Round 1. Public controllers of this family score $0.00953$ [10] and $0.00994$ [11]. They share a fixed model structure for all zones and couple occupancy sensing to the control observer; we address both.

**Table 2:** Approaches by layer, and their failure mode under zero-shot transfer.

| Approach | L1 identification | L2 hidden context | L3 dispatch | Failure mode |
| :--- | :--- | :--- | :--- | :--- |
| PI / Guideline 36 | none | schedule only | fixed rules | No inertia, no departures |
| RL / residual RL | implicit | implicit | learned | Topology shift; sample cost on CPU |
| Offline CMA-ES | fixed prior | fixed thresholds | tuned constants | Overfits the tuning set |
| MPC / multi-step planning | given model | forecast or none | multi-step | Needs a model; prior errors compound |
| Online grey-box + inversion (ours) | online, scale-adaptive | decoupled observer | closed-form | Addressed here: one structure for all zones; coupled sensing |

## 4. Method

Figure 1 shows the controller. The control path identifies each zone and sets comfort margins; the sensing path detects departures on its own observer; both feed a closed-form dispatcher. Hyperparameters and the per-step algorithm are in Appendix A.

![Figure 1](figures/fig1_architecture.png)

**Figure 1:** Decoupled dual observer. Control path (left): a one-state model $M_2$ and a two-state model $M_3$ are blended by online BMA, which also sets comfort margins. Sensing path (right): departures and holidays are detected on a rigid shadow copy of $M_2$ that never sees $M_3$ or BMA.

### 4.1 Base controller

We build on a public controller [10] (Apache-2.0). Each zone has a one-state heat balance $M_2$ with priors $g_{0,z} = 300/(3620\,A_z)$ K per W per step and mass coupling $\kappa_z = 8A_z$ W/K, a slow mass temperature filter, and an online disturbance estimate. Given the effective parameters $(g, \text{tie}, \text{pull})_z$, the next temperature is affine in the zone's HVAC power $u_z = G_z(T_{\text{sa},a} - T_{a,z}) + Q_{\text{coil},z}$:
$\hat T_{a,z,t+1} = T_{a,z,t} + g_z\,(u_z - \text{tie}_z\,T_{a,z,t} + \text{pull}_z)$.
Each AHU searches 360 operating points (9 pressures × 10 supply temperatures × 4 recirculation levels) plus off. At each point the cheapest damper and reheat per zone follow in closed form, and the point minimizing $w_{\text{elec}}(P_{\text{fan}} + P_{\text{chill}}) + \sum_z Q_{\text{coil},z} + w_{\text{comf}}\sum_z \text{miss}_z$ is chosen. Its occupancy sensing credits a departure to the zone whose one-step innovation shows the $70\text{ W}$ step.

### 4.2 Two-state model with selective-channel MAP-RLS

The rigid prior $g_{0,z} \propto A_z^{-1}$ mispredicts large zones [14]. We add a two-state model $M_3$ that tracks air and mass temperatures:

$$
T^{(3)}_{a,z,t+1} = T^{(3)}_{a,z,t} + \theta_z^\top x_{z,t}, \qquad
T^{(3)}_{m,z,t+1} = T^{(3)}_{m,z,t} + \alpha_m\big(T^{(3)}_{a,z,t} - T^{(3)}_{m,z,t}\big) + \alpha_{me}\big(T_{\text{oat},t} - T^{(3)}_{m,z,t}\big), \tag{2}
$$

with regressors $x_{z,t} = [u_{z,t}/1000,\ T_m - T_a,\ T_{\text{oat}} - T_a,\ 1,\ f_{\text{mode},t}]^\top$, a physical prior $\theta_{0,z}$, and a $2\times 2$ Kalman filter [17] on $(T_a, T_m)$. Prior covariance, ridge pull to $\theta_{0,z}$ and excitation threshold scale with zone area.

Plain MAP-RLS drifts on idle nights. The constant regressor keeps $x^\top P x \ge 0.0087$, well above every excitation threshold ($\le 4\times 10^{-4}$), so the update runs at every step even with $u = 0$, and the ridge term pulls $\theta_z$ toward the prior with a half-life of $14.4\text{ h}$ on large zones. We therefore update only the channels that are excited at that step (power and temperature differences above $0.05$, the mode channel for 6 steps after a schedule change), use the Joseph form for the covariance update, and apply forgetting only to active diagonal entries. Inactive parameters and their variances then stay exactly unchanged, and the covariance stays symmetric positive semi-definite (equations in Appendix A).

### 4.3 Online prequential BMA in the conductance domain

$M_2$ is better on small zones and $M_3$ on large ones (Section 6.2). We weight them per zone by their recent one-step errors, in the prequential spirit [18, 19]:

$$
\begin{aligned}
\text{MSE}_{m,z,t} &= (1-\beta)\,\text{MSE}_{m,z,t-1} + \beta\,\big(e^{(m)}_{z,t}\big)^2,\\
w_{3,z,t} &= \operatorname{clip}\!\Big((1-\gamma)\,w_{3,z,t-1} + \gamma\,\sigma\Big(T_{\text{bma}} \log\tfrac{\text{MSE}_{2,z,t}+\varepsilon}{\text{MSE}_{3,z,t}+\varepsilon}\Big),\ 0.05,\ 0.95\Big),
\end{aligned} \tag{3}
$$

with $\beta = 0.04$, $T_{\text{bma}} = 2$ and $w_2 = 1 - w_3$. Averaging $g$ and tie linearly would add a cross term $w_3(1-w_3)(g_2\text{tie}_3 + g_3\text{tie}_2)$. Instead we set $g_{\text{eff}} = w_2 g_2 + w_3 g_3$ and

$$
\text{tie}_{\text{eff}} = \frac{w_2 g_2 \text{tie}_2 + w_3 g_3 \text{tie}_3}{g_{\text{eff}}}, \qquad
\text{pull}_{\text{eff}} = \frac{w_2 g_2 \text{pull}_2 + w_3 g_3 \text{pull}_3}{g_{\text{eff}}}, \tag{4}
$$

so the blended forecast equals $w_2 \hat T^{(2)} + w_3 \hat T^{(3)}$ for every power $u_z$, and the dispatcher's closed form still applies.

### 4.4 State absorption and the decoupled dual observer

When $N_t$ drops, the base detector credits the departure to the zone whose innovation, centered on the AHU median and scaled by a robust spread, exceeds 8 and is at least three times the runner-up. If the detector reads the innovations of $M_3$ or of the blend, the fast mass state and intercept of $M_3$ absorb part of the $70\text{ W}$ step within the same update. The residual then underestimates the departure, as in innovation masking in fault detection [20]. We therefore run a rigid shadow copy of $M_2$, whose states are never updated by $M_3$ or BMA, and feed only its innovations to the detector. Weekdays without arrivals are declared holidays once, given an expected head-count $N_{\text{est}}$, the chance of seeing no arrival in $k$ of 36 arrival steps falls below $10^{-3}$:

$$
k_{\text{holiday}} = \operatorname{clip}\!\Big(\Big\lceil \tfrac{\ln 10^{-3}}{N_{\text{est}} \ln(35/36)} \Big\rceil,\ 6,\ 36\Big), \qquad N_{\text{est}} = \max\big(0.7\,V,\ \operatorname{round}(N_{\text{peak}})\big). \tag{5}
$$

Released zones are set back by at most $5\text{ K}$, the point where the comfort penalty in Eq. (1) turns quadratic.

### 4.5 Online conformal margins and rule refinements

The base controller keeps a margin $0.06 + 2.5\hat\sigma_z$ from the band edges. We replace it with asymmetric online quantiles of the BMA forecast error, updated by adaptive conformal inference [21] only on occupied, non-released, non-holiday steps outside preheat:

$$
\begin{aligned}
q^{b}_{z,t+1} &= \operatorname{clip}\big(q^{b}_{z,t} + \eta_q(\mathbb{I}(s^{b}_{z,t} > q^{b}_{z,t}) - \alpha_q),\ 0,\ 0.5\big),\\
m_{z,b} &= \operatorname{clip}\big(\max(q^{b}_z, \sigma_{\text{BMA},z}) + \kappa_b(t)\,\Delta T_{\text{occ},z},\ 0.02,\ 0.5\big),
\end{aligned} \tag{6}
$$

for $b \in \{\text{lo}, \text{hi}\}$, with $s^{\text{lo}} = \max(0, -e^{\text{BMA}})$, $s^{\text{hi}} = \max(0, e^{\text{BMA}})$, $\alpha_q = 0.04$ and $\eta_q = 0.015\text{ K}$. $\sigma_{\text{BMA},z}$ is the BMA predictive spread, and $\Delta T_{\text{occ},z}$ is the temperature step that one occupant causes. Three rule refinements are evaluated separately: **H1** weights electricity $2.20\times$ gas, as in the tuned fork; **H2** stops conditioning at 18:55, since its effect would land after occupants leave; and **H3** flushes warm zones with outdoor air at night before cooling days. The full controller averages $5.3\text{ ms}$ per step.

## 5. Experimental Setup

**Suites.** The *development suite* contains the 6 training scenarios (Fairbanks, Minneapolis, Denver, Atlanta, Phoenix, Singapore). We used it to select modules, so results on it are in-distribution. *OOD-12* contains 12 buildings that we generated with the challenge generator, two per climate, with 22–64 zones and 3–7 AHUs; it was never used for tuning. A 7th stress scenario is a generated Fairbanks building, and occupancy results are repeated with 3 occupancy seeds. All episodes run 30 days.

**Statistics.** For each arm we report the aggregate change in summed loss against the base controller ($\Delta$Score), win/tie/loss counts over buildings, a paired bootstrap 95% CI over buildings, and an exact two-sided sign test. Comfort, energy and carbon changes are given as their contributions to $\Delta$Score, so the three sum to it.

**Switching-noise floor.** Discrete switching makes trajectories sensitive to tiny changes. Perturbing the base controller's static pressure by $+0.01\text{ Pa}$ on OOD-12 moves the aggregate by $+0.10\%$ (CI $[-0.15\%, +0.23\%]$). It moves 10 buildings by at most $0.013\%$ but two switch-sensitive buildings by $-0.59\%$ and $+0.91\%$. Effects that fit inside this band are not reported as gains.

**Public leaderboard.** Table 3 checks that the development suite orders controllers as the public leaderboard does.

**Table 3:** Development-suite loss and public leaderboard score (both lower is better).

| Controller | Development suite | Public LB |
| :--- | :---: | :---: |
| Starter-kit PI | 0.11658 | 0.07414 |
| Rule-based physics controller [11] | 0.01585 | 0.00994 |
| Base controller [10] | 0.015545 | 0.00953 |
| **BMA + dual observer (ours)** | 0.015529 | **0.00953** |
| Base + 23 CMA-ES constants [12] | 0.015432 | 0.00946 |

The two orderings agree on all seven checkpoints we submitted (more in Appendix E.4); two of them tie on the leaderboard at five decimals.

## 6. Results

### 6.1 Offline tuning versus online adaptation on unseen buildings

**Table 4:** OOD-12 (12 unseen buildings, 30 days). $\Delta$ is relative to the base controller ($0.02620$); Comf/Ener/Carb are contributions to $\Delta$ in percentage points; "ours" is BMA + shadow $M_2$.

| Method | Score | $\Delta$ | W/T/L | 95% CI (%) | Comf / Ener / Carb | RMSE (K) | ms/step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base controller | 0.02620 | — | — | — | — | 0.0293 | 4.52 |
| Noise floor | 0.02622 | $+0.10\%$ | 1/9/2 | $[-0.15, +0.23]$ | $+0.14 / -0.01 / -0.03$ | — | — |
| **BMA + dual observer** | **0.02600** | $\mathbf{-0.77\%}$ | 9/0/3 | $[-1.76, +0.08]$ | $-0.94 / +0.14 / +0.04$ | **0.0233** | 3.73 |
| Static 50/50 blend | 0.02603 | $-0.65\%$ | 8/0/4 | $[-1.52, -0.01]$ | $-0.72 / +0.08 / -0.01$ | 0.0252 | 5.55 |
| Static area blend | 0.02611 | $-0.35\%$ | 9/1/2 | $[-0.83, -0.06]$ | $-0.29 / -0.01 / -0.06$ | 0.0290 | — |
| CMA-ES (23 constants) | 0.02633 | $+0.49\%$ | 7/0/5 | $[-1.61, +1.49]$ | $+2.64 / -0.61 / -1.54$ | — | 2.75 |
| CMA-ES + ours | 0.02611 | $-0.35\%$ | 8/0/4 | $[-2.40, +0.84]$ | $+1.59 / -0.45 / -1.49$ | 0.0270 | 5.17 |
| *same, vs. CMA-ES* | — | $-0.84\%$ | 10/0/2 | $[-1.53, -0.21]$ | $p_{\text{sign}} = 0.039$ | — | — |

The tuned constants that win the public leaderboard ($-0.72\%$ on the development suite) lose on unseen buildings ($+0.49\%$, worst building $+5.42\%$). They save energy and carbon but raise comfort loss on all 12 buildings. Our observer gives the lowest OOD-12 loss ($-0.77\%$), almost entirely from comfort, and runs faster than the base. Its CI still includes zero, so we read it as the best point estimate rather than a significant win. Adding our observer to the tuned controller is the one comparison that is significant: $-0.84\%$ against the tuned controller (10/0/2, CI excludes zero). The combination still has higher comfort loss than the base, so the observer repairs part of the tuning's damage, not all of it.

A static 50/50 blend reaches $-0.65\%$, within the noise floor of online BMA, so total loss alone does not separate the two on $n = 12$. Online BMA does have lower forecast error ($0.0233$ vs. $0.0252\text{ K}$) and is faster. It also adapts the large-zone weight to $w_3 = 0.39$, where the static area-based blend fixes $0.21$, and that static blend gains only $-0.35\%$.

### 6.2 State absorption

![Figure 2](figures/fig2_diagnostics.png)

**Figure 2:** (a) One-step forecast error on OOD-12 by zone size (smallest and largest third). (b) Departure-detection SNR when the detector reads the innovations of each observer (development suite, 3 seeds).

Figure 2(a) shows the bias–variance crossover. $M_2$ is better on small zones ($0.0395$ vs. $0.0482\text{ K}$) and $M_3$ on large zones ($0.0156$ vs. $0.0183\text{ K}$); the blend is better than both in each group. Table 5 tests state absorption by changing only which observer the detector reads.

**Table 5:** Observer coupling (3 development scenarios × 3 seeds, $n = 9$; base: control and detection both on $M_2$, loss $0.01738$). gtP/gtR: precision/recall of departure credits against ground-truth occupancy.

| Control → detector | $\Delta$ | W/T/L ($p_{\text{sign}}$) | gtP | gtR | SNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $M_2 \to M_2$ (base) | — | — | 100.0% | 26.7% | 14.24 |
| $M_3 \to M_3$ | $+0.28\%$ | 0/0/9 ($0.004$) | 99.6% | 11.2% | 6.60 |
| BMA $\to M_3$ | $+0.11\%$ | 1/1/7 ($0.070$) | 99.5% | 11.3% | 6.56 |
| BMA $\to$ BMA | $-0.00\%$ | 4/0/5 ($1.00$) | 99.9% | 22.0% | 10.89 |
| **BMA $\to$ shadow $M_2$ (ours)** | $+0.08\%$ | 2/0/7 ($0.18$) | 99.7% | 26.2% | 16.04 |

Reading $M_3$ innovations halves the SNR and recall and loses on all 9 runs. Reading the blend leaves a third less SNR than the shadow observer. In-distribution this costs nothing in total loss, but on an unseen Minneapolis building (3 seeds) its precision falls to $80.4\%$, that is, one release in five is false. The shadow observer keeps the SNR ($16.0$) and recall, makes no false release on that building, and lowers its loss by $0.16\%$. In-distribution its total-loss effect ($+0.08\%$) is within noise, so its value is robustness rather than average loss. A controller with the 23 CMA-ES constants, which track disturbances faster on $M_2$, reaches SNR $17.7$ and $-1.08\%$ here; we do not adopt it because those constants regress on unseen buildings (Table 4).

### 6.3 Margins, holidays and rule refinements

**Table 6:** Additions on top of the observer with selective-channel updates (*Phase A*), on the development suite ($n = 6$, in-distribution) and with the stress scenario ($n = 7$).

| Configuration | Score | $\Delta$ vs. Phase A | $\Delta$ vs. base | W/T/L |
| :--- | :---: | :---: | :---: | :---: |
| Base controller | 0.015545 | — | — | — |
| Phase A | 0.015455 | — | $-0.58\%$ | 5/0/1 |
| + conformal margins (Eq. 6) | 0.015378 | $-0.50\%$ | $-1.07\%$ | 6/0/0 |
| + holiday test and $5\text{ K}$ setback cap | 0.015431 | $-0.15\%$ | | 4/2/0 |
| + H1, H2 | 0.015426 | $-0.18\%$ | | 6/0/0 |
| + H3 night flush | 0.015424 | $-0.20\%$ | | 3/3/0 |
| **All four** ($n = 6$) | **0.015299** | $-1.00\%$ | $\mathbf{-1.58\%}$ | 6/0/0 |
| **All four** ($n = 7$) | **0.020984** | — | $\mathbf{-1.28\%}$ | 7/0/0 |

Each addition is measured alone against Phase A (W/T/L against Phase A); together they give $-1.00\%$, close to the sum of the parts ($-1.03\%$). Precision of departure credits stays at $99.8\%$ over 3 seeds. These gains are in-distribution: the modules were selected on the same 6 scenarios, and the OOD-12 run of the full controller did not complete (Section 7). We have not submitted the full controller to the leaderboard.

## 7. Error Analysis and Limitations

**Comfort versus energy in extreme cold.** Aggressive morning recovery cut comfort loss by $88$–$91\%$ on the development and stress suites, yet raised total loss by $0.3$–$8.9\%$, because preheating against at least $30\%$ outdoor air costs more energy and carbon than the comfort it buys (Appendix C). Open-loop replay is misleading here: it charged a recovery that rescued $1.26\text{ K}$ of comfort with a $17.6\%$ energy increase. A $4^\circ\text{C}$ night floor for pipe safety costs $+2.35\%$ on the 7-scenario suite and $+1.15\%$ on the six colder OOD-12 buildings (Fairbanks, Minneapolis, Denver), because the reward has no freezing term.

**Rejected hypotheses** (full ledger in Appendix D):

- *Exogenous heat lag:* it cut Fairbanks forecast error by $14.8\%$, but changed total loss by only $-0.01\%$ and regressed $1.15\%$ on the stress building.
- *Late start with capacitance probing:* $+8.5\%$ on the development suite. Finite-difference probing without excitation fell back to an underestimated capacitance.
- *CMA-ES mild regime:* the tuned constants zero the preheat slope in mild weather, which caps morning lead time at $44.75$ minutes (Appendix B) and explains their OOD comfort loss.

**Limitations.**

- The full controller (Table 6) is verified only in-distribution; its OOD-12 run failed on an evaluation-harness error.
- Periodic updates cause peaks of about $26\text{ ms}$ per step, above the $5.3\text{ ms}$ mean.
- Zones above about $600\text{ m}^2$ saturate their reheat, which bounds recovery speed.
- OOD-12 has 12 buildings, so several differences in Table 4 are within the noise floor.

**Broader impact.** Zero-shot controllers lower the cost of efficient control in existing buildings. The reward optimized here ignores pipe freezing and equity between zones, so deployment needs fixed safety interlocks (freeze protection, minimum ventilation, per-zone comfort bounds).

## 8. Conclusion

Online identification for zero-shot HVAC control faces two structural problems: one model structure cannot fit both small and large zones, and an adaptive observer that improves control can blind occupancy detection. Blending a one-state and a two-state model by online BMA, and detecting departures on a separate rigid observer, gives the lowest loss we measured on 12 unseen buildings ($-0.77\%$). Added to a controller tuned offline, it repairs a significant part of that controller's out-of-distribution loss ($-0.84\%$, 10 of 12). Offline tuning won the public leaderboard and lost on unseen buildings, so closed-loop evaluation on held-out buildings, against a measured noise floor, should accompany any leaderboard result.

**Code.** All experiments are reproducible from repository commit `ec68a62`.

## References

- [1] Jeen, S. R., Abate, A., & Cullen, J. M. (2023). Low Emission Building Control with Zero-Shot Reinforcement Learning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 37(12). doi:10.1609/aaai.v37i12.26668.
- [2] Goldfeder, J., Rai, A., Wyder, P. M., Li, N., Dean, V., Vakalis, D., Lin, J., Dong, B., Rossetti, M., Kutz, N., et al. (2026). The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale. arXiv:2610.18511.
- [3] Goldfeder, J., Dean, V., Jiang, Z., Wang, X., Lipson, H., Sipple, J., et al. (2024). The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability. arXiv:2410.03756.
- [4] ASHRAE (2021). *Guideline 36-2021: High-Performance Sequences of Operation for HVAC Systems*. ASHRAE, Peachtree Corners, GA.
- [5] Wang, Z., & Hong, T. (2020). Reinforcement Learning for Building Controls: The Opportunities and Challenges. *Applied Energy*, 269:115036.
- [6] Silver, T., Allen, K., Tenenbaum, J., & Kaelbling, L. (2018). Residual Policy Learning. arXiv:1812.06298.
- [7] Hansen, N., & Ostermeier, A. (2001). Completely Derandomized Self-Adaptation in Evolution Strategies. *Evolutionary Computation*, 9(2):159–195.
- [8] Drgoňa, J., Arroyo, J., Cupeiro Figueroa, I., Blum, D., Arendt, K., Kim, D., Ollé, E. P., Oravec, J., Wetter, M., Vrabie, D. L., & Helsen, L. (2020). All You Need to Know about Model Predictive Control for Buildings. *Annual Reviews in Control*, 50:190–232.
- [9] Shieh, E. T.-H., & Fu, C. (2026). Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings. arXiv:2611.33656.
- [10] nmindui (2026). Smart Buildings: Heat-Balance Dispatch + Thermal Occupancy Sensing. Kaggle notebook, NeurIPS 2026 Smart Buildings Challenge. Apache-2.0.
- [11] arsen123 (2026). Smart Buildings: Causal Adaptive HVAC. Kaggle notebook, https://www.kaggle.com/code/arsen123/smart-buildings-causal-adaptive-hvac. MIT.
- [12] elreyleon (2026). Heat-Balance Dispatch with Two Tuned Constant Sets Switched by Weather Regime (version 10). Kaggle notebook, NeurIPS 2026 Smart Buildings Challenge. Apache-2.0.
- [13] Arroyo, J., Manna, C., Spiessens, F., & Helsen, L. (2022). Reinforced Model Predictive Control (RL-MPC) for Building Energy Management. *Applied Energy*, 309:118346.
- [14] Rudra, Rahman, Fouzder, Rohan, & Fuyad (2026). Diagnosing the Transfer Gap of a Physics Prior Planner for HVAC Control. arXiv:2611.35718.
- [15] Bacher, P., & Madsen, H. (2011). Identifying Suitable Models for the Heat Dynamics of Buildings. *Energy and Buildings*, 43(7):1511–1522.
- [16] Ljung, L. (1999). *System Identification: Theory for the User* (2nd ed.). Prentice Hall.
- [17] Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. *Journal of Basic Engineering*, 82(1):35–45.
- [18] Dawid, A. P. (1984). Present Position and Potential Developments: Some Personal Views. Statistical Theory: The Prequential Approach. *Journal of the Royal Statistical Society: Series A*, 147(2):278–292.
- [19] Hoeting, J. A., Madigan, D., Raftery, A. E., & Volinsky, C. T. (1999). Bayesian Model Averaging: A Tutorial. *Statistical Science*, 14(4):382–401.
- [20] Isermann, R. (2006). *Fault-Diagnosis Systems: An Introduction from Fault Detection to Fault Tolerance*. Springer.
- [21] Gibbs, I., & Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. *Advances in Neural Information Processing Systems*, 34:1660–1672.
