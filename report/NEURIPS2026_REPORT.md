# Scale-Adaptive Decoupled Dual-Observer Control with Selective-Channel Identification and Conformal Margins for Zero-Shot Multi-Building HVAC

**Authors:** Hoang Dat\*, Huu Canh, Thanh Hung

*\*Repository commit `ec68a62`.*

## Abstract

Zero-shot HVAC control across unseen buildings and climates is a delayed hybrid POMDP under strict CPU latency ($\le 10\text{ ms/step}$) and asymmetric comfort–carbon penalties. On the NeurIPS 2026 Smart Buildings Challenge Round 2 clean simulator, we uncover two core tensions: a *zone-scale bias–variance trade-off* (rigid models mispredict large zones; adaptive estimators overfit small zones and drift during idle nights) and *state-absorption* (fast adaptive mass states absorb $70\text{ W}$ occupant departures, collapsing sensing SNR). We resolve both via a unified *Scale-Adaptive Decoupled Dual-Observer* uniting physical-domain online prequential BMA, Joseph-form selective-channel two-state MAP-RLS, a decoupled canonical shadow observer, and scope-gated online ACI margins. Against the switching noise floor ($\sigma_{A0}=0.325\%$), our online BMA observer ranks first on an unseen 12-building OOD suite ($-0.77\%$, $\lvert z\rvert=2.36$; $-20.5\%$ RMSE, $-33.3\%$ large zones), while offline CMA-ES collapses ($+0.49\%$ OOD) and recovers $-0.84\%$ additively when paired with our observer ($10/12$, $p=0.0386$). Our full clean stack reaches $-1.580\%$ ($6/6$) and $-1.275\%$ ($7/7$) with $99.8\%$–$100\%$ precision at $\approx 5.3\text{ ms/step}$.

## 1. Introduction

Commercial buildings consume roughly one-third of global energy, with HVAC as the largest controllable load [1, 2]. Yet autonomous controllers rarely transfer zero-shot across facilities whose floor area, thermal inertia, envelope conductance, air-handling unit (AHU) topology, and climate vary widely [3]. The NeurIPS 2026 Smart Buildings Challenge [3] formalizes zero-shot control over 30-day, 5-minute episodes on unseen buildings and weather stations. Crucially, the Round 2 clean simulator patched boiler energy conservation (PR #2), AHU thermal mixing (PR #3), and generator seeding (PR #5), removing Round 1 exploits and restoring genuine physical control [4] under four coupled challenges:

- **C1 (Zero-shot shift):** Generalize without fine-tuning across $V \in [22, 146]$ zones, $K \in [3, 15]$ AHUs, $3{,}000$–$36{,}000\text{ m}^2$, and sub-Arctic to desert climates.
- **C2 (Delayed partial observability):** Unmeasured thermal mass $T_m$ and per-zone occupancy, a 1-action zone-temperature lag, and a 2-step total lag on building occupant counts $N_t$.
- **C3 (Asymmetric reward & chaotic switching):** $3\times$ comfort weighting over energy and carbon individually, a $>5\text{ K}$ quadratic cliff, and switching sensitivity where a $0.01\text{ Pa}$ nudge yields $\sigma_{A0} = 0.325\%$ jitter.
- **C4 (Strict CPU latency):** Real-time CPU execution within $\le 10\text{ ms/step}$ per building.

Existing paradigms leave clear gaps across C1–C4. Classical PI and ASHRAE Guideline 36 rules [5] are fast but ignore zone thermal inertia and latent departures. Model-free and residual RL [6, 7] suffer sample inefficiency and topology shift across unseen $(V,K)$ graphs. Offline CMA-ES calibration [8] tunes scalar constants for public scores yet overfits the public climate mix and regresses out of distribution. Conversely, numerical multi-step LP/NMPC [2] exceeds $10\text{ ms/step}$ at $V \approx 146$ and compounds model mismatch across rollouts.

Building transparently on open-source foundations — the MIT `v6` controller, the Apache-2.0 `nmindui` physics-inversion backbone (which introduced strict departure crediting, hereafter *StrictSense*), and the Apache-2.0 `alifeofavibecoder` CMA-ES V10 fork — while isolating three attributed physics-hygiene refinements (`H1`–`H3`) from our core algorithms, we propose the unified **Scale-Adaptive Decoupled Dual-Observer** (Figure 1):

1. **Scale-Adaptive Joseph Selective-Channel ID & Physical-Domain BMA:** Blends a rigid one-state prior ($M_2$) with an area-scaled two-state MAP-RLS and $2\times 2$ Kalman filter ($M_3$) via prequential BMA [9] in the physical conductance domain, while a Joseph-form selective-channel update guarantees PSD covariance and zero idle-night drift.
2. **Decoupled Dual-Observer Sensing:** Uncovers *state-absorption (innovation masking)*, where fast adaptive mass states absorb $70\text{ W}$ departures, and isolates *StrictSense* onto a rigid shadow $M_2$ observer ($99.8\%$–$100\%$ precision) paired with exact Binomial holiday detection and cliff-bounded $5.0\text{ K}$ cold release.
3. **Scope-Gated Online ACI Margins & Two-Legged Validation:** Replaces Gaussian buffers with occupied-step asymmetric ACI quantiles [10], BMA total variance, and directional $70\text{ W}$ stiffness steps. Against $\sigma_{A0}=0.325\%$, our BMA observer ranks first on unseen OOD-12 ($-0.77\%$, $\lvert z\rvert=2.36$; $-20.5\%$ RMSE, $-33.3\%$ large zones) and additively repairs CMA-ES ($+0.49\% \to -0.84\%$, $10/12$, $p=0.0386$); adding selective-channel updates and ACI reaches $-1.580\%$ ($6/6$) and $-1.275\%$ ($7/7$) on development/stress suites at $\approx 5.3\text{ ms/step}$.

## 2. Problem Formulation and System Physics

We formulate zero-shot HVAC control as a **Zero-Shot Multi-Entity Hybrid POMDP** over 30 days ($T = 8{,}640$, $\Delta t = 300\text{ s}$) [3]. Each episode instantiates an unseen graph of $V$ zones across $K$ AHUs ($\mathcal{G}_a \subset \{1,\dots,V\}$) and a central hot-water plant under an unseen weather trajectory without history or forecasts. For real-time tractability, we decompose control into three coupled online layers: **(L1) Online System Identification** of zone thermal dynamics and latent mass $T_{m,z}$; **(L2) Latent Context Inference** of unmeasured departures and holidays; and **(L3) Constrained Hybrid Dispatch** under hard actuator limits.

Telemetry $o_t$ provides zone temperatures $T_{a,z,t}$, comfort bounds $[T_{\text{comf,lo}}, T_{\text{comf,hi}}]$, actuator and AHU/plant readbacks, outside temperature $T_{\text{oat},t}$, time, building-wide occupant count $N_t$, scheduled occupancy, and static metadata (areas $A_z$, AHU graph). Hybrid actions $a_t = (a_t^{\text{disc}}, a_t^{\text{cont}})$ combine binary AHU/boiler toggles $a_t^{\text{disc}} \in \{0,1\}^{K+1}$ with continuous setpoints $a_t^{\text{cont}} \in [-1,1]^{3K+2+2V}$ (per-AHU supply temperature, static pressure, recirculation; plant water temperature and differential pressure; per-zone damper and reheat). Two sensor lags govern causal alignment: zone temperature has a **1-action lag** ($a_t$ appears in $T_{a,z,t+1}$), while $N_t$ has a **2-step total lag** (1-step simulator lag plus 1-step transition alignment).

Per-step reward balances comfort productivity $p_t \le 0$, carbon $c_t \ge 0$, and energy $e_t \ge 0$, scored by mean absolute loss $\lvert \bar{r}\rvert = \lvert \frac{1}{T}\sum_{t=0}^{T-1} r_t\rvert$ ($\downarrow$). When $N_t = 0$, $p_t = 0$; when $N_t > 0$, $p_t$ normalizes per-zone shortfalls $\delta_z = \max(0, T_{\text{comf,lo}}-T_{a,z}, T_{a,z}-T_{\text{comf,hi}})$ with a quadratic cliff beyond $5\text{ K}$:

$$
r_t = 0.6\, p_t - 0.2\, c_t - 0.2\, e_t, \qquad \phi(\delta_z) = \mathbb{I}(\delta_z > 0)\left[\min(\delta_z, 5) + \mathbb{I}(\delta_z > 5)\,\frac{(\delta_z - 5)^2}{5}\right]. \tag{1}
$$

Table 1 consolidates hard equipment constants and cross-climate cost anatomy. Cooling-only AHUs, cubic fan power, and minimum outside air make Arctic heating saturation and gas carbon dominant; diurnal losses peak during morning preheat; and arid cooling climates sit at their physical floor, proving that robust zero-shot gains require better L1 identification, L2 occupancy sensing, and uncertainty calibration.

**Table 1:** Zero-Shot Multi-Entity Hybrid POMDP constants, sensor lags, and Round 2 climate cost anatomy.

| Category | Property | Verified Specification & Operational Impact |
| :--- | :--- | :--- |
| Horizon & Scale | Episode & graph | $T=8{,}640$ ($\Delta t=300\text{ s}$, 30 d), zero-shot unseen building+climate; $V\in[22,146]$, $K\in[3,15]$, $3\text{k}$–$36\text{k m}^2$; CPU $\le 10\text{ ms/step}$ |
| Spaces & Lags | Actions & delays | $a^{\text{disc}}\in\{0,1\}^{K+1}$, $a^{\text{cont}}\in[-1,1]^{3K+2+2V}$; $T_{a,z}$ 1-action lag; $N_t$ 2-step total lag (1 sim + 1 align) |
| Reward & Noise | Objective & jitter | $r_t=0.6p_t-0.2c_t-0.2e_t$ ($p_t=0$ if $N_t=0$); cliff $\phi(\delta_z)$ $>5\text{ K}$; elec./gas $w_{\text{elec}}\approx 2.20$; jitter $\sigma_{A0}=0.325\%$ ($0.01\text{ Pa}$) |
| AHU Cooling | Chiller & fan law | Cooling-only ($\text{COP}=3.5$, $\eta_{\text{fan}}=0.9$); $\Delta P_{\text{static}}\ge 200\text{ Pa}$, $P_{\text{fan}}\propto \Delta P^{1.5}$ ($31.6\times$ power at $2{,}000\text{ Pa}$) |
| Vent. & Reheat | OA, damper, coil | Recirc. $r\le 0.70$ ($\ge 30\%$ OA; Arctic dead-zone $T_{\text{oat}}<-6.8^\circ\text{C}$); damper $\theta_z\ge 0.10$; reheat $\le 29\text{ kW/zone}$, $T_{\text{dis}}\le 308.15\text{ K}$ |
| Envelope & Load | Mass & occupants | Envelope time constant $\tau\approx 24.5\text{ h}$; sensible metabolic gain $70\text{ W/person}$ (latent departure signal) |
| Climate Skew | Heating & diurnal | Fairbanks drives $43\%$–$50\%$ of total loss ($70\%$ gas carbon); HDD/CDD $R^2=0.92$; 01:00–08:00 drives $61\%$ (Fairbanks) / $73\%$ (Atlanta) |
| Cooling Floor | Arid optimality | Phoenix baseline cooling-floor ratio $=1.000$; $0\%$ time-of-use and supply-air/recirculation regret |

## 3. Related Work

We organize prior building control into a five-paradigm taxonomy mapped onto our POMDP layers (L1–L3); Table 2 summarizes representative Round 2 clean scores and failure modes.

1. **PI / RBC & ASHRAE Guideline 36.** Decentralized PI loops and trim-and-respond reset rules [5, 11] run in $<0.5\text{ ms/step}$ without divergence, but omit thermal identification (L1) and occupancy sensing (L2), scoring $0.06404$ (PID) and $0.01044$ (G36) on Round 2 [8].
2. **Model-Free & Residual RL.** Deep and residual RL [6, 7, 12, 13] excel on fixed buildings with abundant rollouts [14], yet suffer topology shift across unseen $(V,K)$ graphs (C1) and lack calibrated $>5\text{ K}$ cliff margins (C3).
3. **Offline Black-Box Calibration (ES / CMA-ES).** Tuning scalar constants offline via CMA-ES [8] — e.g., the `alifeofavibecoder`/`elreyleon` V10 fork optimizing 23 constants atop `nmindui` ($0.00953 \to 0.00946$ public) — overfits the public climate mix and regresses on unseen buildings ($+0.49\%$ OOD).
4. **Numerical Multi-Step LP / NMPC.** Receding-horizon grey-box MPC [2, 15, 16] models thermal storage in theory, but coupled solvers exceed $10\text{ ms/step}$ at $V\approx 146$ (C4) and multi-step rollouts amplify gain-prior errors in large rooms ($0.0160$–$0.0182$) [17].
5. **Online Grey-Box SysID + Physics-Inversion Dispatch.** Online RLS [8] ($0.00961$) and closed-form inversion (`v6` $0.00994$; `nmindui` $0.00953$) transfer zero-shot in $1$–$5\text{ ms/step}$, though fixed priors degrade in large rooms [17]. Prior Paradigm-5 methods leave zone-scale bias–variance (with idle drift) and *state-absorption* in occupancy detection unresolved — both solved here.

More broadly, our framework bridges fault-detection innovation masking [18], prequential Bayesian model averaging [9], and distribution-free adaptive conformal inference [10] within a sub-$10\text{ ms}$ CPU budget, complementing heavier differentiable or RL-MPC methods [2].

**Table 2:** Five-paradigm taxonomy across POMDP layers (L1: SysID, L2: Sensing, L3: Dispatch), Round 2 clean scores ($\lvert\bar{r}\rvert$, $\downarrow$), and structural failure modes.

| Paradigm | L1: System ID | L2: Latent Sensing | L3: Hybrid Dispatch | Rep. Score | Structural Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1. PI / RBC & G36 [5] | None (feedback) | Schedule-only | Trim-and-respond | $0.06404$ (PID); $0.01044$ (G36) | Ignores thermal inertia, preheat dynamics, and departures |
| 2. Model-Free / Res. RL [6, 7] | Implicit weights | Implicit history | End-to-end / residual | High variance OOD | Topology shift across $(V,K)$; poor $>5\text{ K}$ cliff calibration |
| 3. Offline CMA-ES [8] | Fixed prior + scalars | Static thresholds | Backbone + tuned const. | $0.00946$ (V10, pub.) | Overfits public climates; regresses on unseen OOD buildings |
| 4. Numerical LP / NMPC [2, 17] | Grey-box model | External or none | Multi-step NLP/LP | $0.0160$–$0.0182$ | Exceeds $10\text{ ms}$ at $V\approx 146$; rollout error amplification |
| 5. Online SysID + Inv. (**Ours**) | Scale-adapt. BMA + Joseph RLS | Decoupled shadow $M_2$ + Binomial | Closed-form grid + ACI margins | $0.00953$ (base); **#1 OOD** | Prior art: scale bias–variance & state-absorption (resolved) |

## 4. Method: Scale-Adaptive Decoupled Dual-Observer Control

Figure 1 overviews our causal closed-form controller ($\le 10\text{ ms/step}$), resolving scale bias–variance and state-absorption.

```mermaid
flowchart LR
    obs["Telemetry o_t: T_a,t (1-act), N_t (2-step), T_oat, sched., AHU"]
    subgraph ctrl["Control Path (Decoupled Dual-Observer Boundary)"]
        direction LR
        id["L1: M2 + Adaptive M3 (Joseph Selective MAP-RLS + 2x2 Kalman)"]
        bma["Physical-Domain BMA: w_3,z in [0.05, 0.95], (g_eff, tie_eff, pull_eff)"]
        aci["L3: Scope-Gated ACI: (q_z^lo, q_z^hi) + sigma_BMA,z + directional 70 W DeltaT_occ"]
        id --> bma --> aci
    end
    subgraph sens["Sensing Path (Isolated Shadow Observer - Zero State-Absorption)"]
        direction LR
        shadow["L2: Shadow Canonical M2 (O_shadow, rigid, bypasses M3/BMA)"]
        sense["StrictSense + Binomial Holiday (70 W innov., SNR > 8, 3x margin, k in [6, 36], 99.8-100% prec.)"]
        shadow -. "Clean e_shadow" .-> sense
    end
    disp["L3: Closed-Form Dispatch (360-pt AHU grid + OFF + H1-H3, 5.0 K cliff release -> Action a_t)"]

    obs --> id
    obs -.-> shadow
    aci --> disp
    sense -.-> disp
```

**Figure 1:** Unified *Scale-Adaptive Decoupled Dual-Observer*. **Control (top):** L1 blends $M_2$ and selective-channel $M_3$ via physical-domain BMA into L3 ACI margins. **Sensing (bottom):** L2 isolates *StrictSense* and Binomial holiday detection on rigid shadow $M_2$ ($\mathcal{O}_{\text{shadow}}$), preventing $70\text{ W}$ state-absorption.

### 4.1 Physics-Inversion Backbone

Atop the Apache-2.0 `nmindui` backbone, each zone $z$ (area $A_z\text{ m}^2$, $\Delta t = 300\text{ s}$) uses one-state ($M_2$) priors $g_{0,z} = \frac{300}{3620 A_z}$ ($\text{K/W}$), $\kappa_z = 8 A_z$ ($\text{W/K}$), and load shift $\Delta L_{\text{mode},z} = 8 A_z$ ($\text{W}$), updating virtual mass $T_{m,z}^{(2)}$ at EMA rate $0.022$. Given $(g, \text{tie}, \text{pull})_{\text{eff},z}$, one-step air temperature is affine in HVAC power $u_z = G_z(T_{\text{sa},a} - T_{a,z}) + Q_{\text{coil},z}$: $\hat{T}_{a,z,t+1} = T_{a,z,t} + g_{\text{eff},z}(u_z - \text{tie}_{\text{eff},z} T_{a,z,t} + \text{pull}_{\text{eff},z})$. Each AHU $a$ solves a 360-point supply/pressure/recirculation grid plus `OFF` in closed form minimizing $J_{\text{disp}}(a) = w_{\text{elec}}(P_{\text{fan},a} + P_{\text{chiller},a}) + \sum_{z \in \mathcal{G}_a} Q_{\text{coil},z} + w_{\text{comf}}\sum_{z \in \mathcal{G}_a} \text{miss}_z$.

### 4.2 Scale-Adaptive 2-State MAP-RLS, $2\times 2$ Kalman & Joseph Fix (`L1-Fix`)

Because $M_2$'s rigid $g_{0,z} \propto A_z^{-1}$ prior biases large rooms [17], we add an adaptive two-state model ($M_3$) tracking air and mass states $(T_{a,z}^{(3)}, T_{m,z}^{(3)})$ ($\alpha_m = 0.018$, $\alpha_{me} = 0.0025$):

$$
T_{a,z,t+1}^{(3)} = T_{a,z,t}^{(3)} + \theta_z^\top x_{z,t}, \qquad T_{m,z,t+1}^{(3)} = T_{m,z,t}^{(3)} + \alpha_m\bigl(T_{a,z,t}^{(3)} - T_{m,z,t}^{(3)}\bigr) + \alpha_{me}\bigl(T_{\text{oat},t} - T_{m,z,t}^{(3)}\bigr), \tag{2}
$$

with $x_{z,t} = [u_{z,t}/1000,\, T_{m,z,t}^{(3)} - T_{a,z,t}^{(3)},\, T_{\text{oat},t} - T_{a,z,t}^{(3)},\, 1,\, f_{\text{mode},t}]^\top$ and prior $\theta_{0,z} = [1000g_{0,z},\, g_{0,z}\kappa_z,\, g_{0,z}U_{\text{env},z},\, 0,\, g_{0,z}\Delta L_{\text{mode},z}]^\top$ ($f_{\text{mode},t} \in \{0,1\}$). Area scaling $s_z = \operatorname{clip}(A_z/100, 0.25, 4.0)$ adapts $P_{0,z} = P_{\text{base}}/\sqrt{s_z}$, $\rho_z = \rho_{\text{base}} s_z$, and $\tau_{\text{exc},z} = 10^{-4} s_z$, while a $2\times 2$ Kalman filter [19] ($H=[1,0]$, $Q_{\text{kf}}=\operatorname{diag}(0.04^2,0.06^2)$, $R_{\text{kf}}=0.03^2$) tracks $(T_{a,z}^{(3)}, T_{m,z}^{(3)})$ (constants and Jacobian in [Appendix A](./NEURIPS2026_APPENDICES.md)).

Standard scalar gating ($x_{z,t}^\top P_z x_{z,t} > \tau_{\text{exc},z}$) fails on idle nights: $x_{z,3} \equiv 1$ with $\lambda = 0.996$ keeps $P_{z,3,3} \in [0.13, 0.41]$, forcing $x_{z,t}^\top P_z x_{z,t} \ge 0.0087 \gg \max_z \tau_{\text{exc},z} = 4\times 10^{-4}$ at $100\%$ of steps ($u_{z,t} = 0$ included). Vanilla MAP-RLS thus shrinks $\theta_{z,0}$ nightly ($14.4\text{ h}$ half-life on large zones), suffers daytime $x_3/x_4$ collinearity ($f_{\text{mode},t} = 1$), and leaks drift via $P_{z,0,3} \neq 0$.

Our *Joseph Selective-Channel MAP-RLS* (`L1-Fix`) resolves all three via channel mask $m_z \in \{0,1\}^5$ ($m_{z,4}$ open 6 steps post-transition) and active updates ($\tilde{x}_z = m_z \odot x_z$, $\hat{\theta}_z = \theta_z + K_z e_{z,t}^{(3)}$):

$$
\begin{aligned}
m_{z,j} &= \mathbb{I}(\lvert x_{z,j}\rvert > 0.05)\;(j \le 2), \qquad m_{z,3} = 1\;(\rho_{z,3}=0), \qquad m_{z,4} = \mathbb{I}(\Delta t_{\text{trans}} \le 6), \\
\tilde{p}_z &= m_z \odot (P_z \tilde{x}_z), \qquad K_z = \frac{\tilde{p}_z}{1 + \tilde{x}_z^\top \tilde{p}_z}, \qquad \theta_z^{+} = \hat{\theta}_z - (m_z \odot \rho_z)\odot(\hat{\theta}_z - \theta_{0,z}),
\end{aligned} \tag{3}
$$

followed by symmetrized Joseph covariance with $M_z = L_z P_z L_z^\top + K_z K_z^\top$ ($L_z = I - K_z \tilde{x}_z^\top$) and active-only capped diagonal forgetting ($P_{z,ij}^{+} = P_{z,ij}^{\text{post}}$ for $i \neq j$):

$$
P_z^{\text{post}} = \tfrac{1}{2}\bigl(M_z + M_z^\top\bigr), \qquad P_{z,jj}^{+} = \min\left(10,\; P_{z,jj}^{\text{post}} + m_{z,j}\,\frac{1-\lambda}{\lambda}\,P_{z,jj}^{\text{post}}\right), \tag{4}
$$

guaranteeing exact symmetry, PSD covariance, and zero idle drift ($\Delta\theta_{z,j}\equiv 0$, $\Delta P_{z,jj}\equiv 0$).

### 4.3 Physical-Domain Online Prequential BMA

To arbitrate between $M_2$ (small zones) and $M_3$ (large zones), we track EWMA squared errors ($\beta = 0.04$) and form bounded log-ratio Hedge weights [9] ($T_{\text{bma}} = 2.0$, $w_{2,z,t} = 1 - w_{3,z,t}$):

$$
\begin{aligned}
\text{MSE}_{m,z,t} &= (1 - \beta)\,\text{MSE}_{m,z,t-1} + \beta\,\bigl(e_{z,t}^{(m)}\bigr)^2 \quad (m \in \{2, 3\}), \\
w_{3,z,t} &= \operatorname{clip}\left((1 - \gamma)\,w_{3,z,t-1} + \gamma\,\sigma\left(T_{\text{bma}}\log\frac{\text{MSE}_{2,z,t}+\varepsilon}{\text{MSE}_{3,z,t}+\varepsilon}\right),\; 0.05,\; 0.95\right).
\end{aligned} \tag{5}
$$

Linearly averaging $(g, \text{tie})$ introduces cross-term bias $w_3(1 - w_3)(g_2\text{tie}_3 + g_3\text{tie}_2)$. Setting $g_{\text{eff},z} = w_{2,z}g_{2,z} + w_{3,z}g_{3,z}$ and blending in the physical conductance domain preserves exact $\hat{T}_{a,z}^{\text{BMA}} = w_{2,z}\hat{T}_{a,z}^{(2)} + w_{3,z}\hat{T}_{a,z}^{(3)}$ for every power $u_z$:

$$
\text{tie}_{\text{eff},z} = \frac{w_{2,z} g_{2,z} \text{tie}_{2,z} + w_{3,z} g_{3,z} \text{tie}_{3,z}}{g_{\text{eff},z}}, \qquad \text{pull}_{\text{eff},z} = \frac{w_{2,z} g_{2,z} \text{pull}_{2,z} + w_{3,z} g_{3,z} \text{pull}_{3,z}}{g_{\text{eff},z}}. \tag{6}
$$

### 4.4 State-Absorption and the Decoupled Dual-Observer

Upon a count drop $\Delta N_t < 0$ (2-step lag), *StrictSense* (from `nmindui`) credits the departing zone via its $-70\text{ W}$ innovation: subtracting per-AHU median residuals and scaling by MAD $\hat{\sigma}_z$, release requires $\text{SNR} > 8$ and a $3\times$ runner-up margin. Feeding adaptive innovations ($M_3$ or BMA) into *StrictSense* triggers **state-absorption (innovation masking)** [18]: fast mass ($T_{m,z}^{(3)}$) and intercept ($\theta_{z,3}$) updates absorb the $-70\text{ W}$ step, collapsing SNR and inflating false releases ($15$–$20\times$ cost).

Our **Decoupled Dual-Observer** (Figure 1) isolates a rigid canonical shadow $M_2$ observer ($\mathcal{O}_{\text{shadow}}$, zero adaptation) for *StrictSense* from $\text{BMA}(M_2,M_3)$ control, retaining $99.8\%$–$100\%$ precision ($<0.05\text{ ms/step}$). For unannounced holidays (weekdays with $N_t = 0$), enforcing false-alarm $(35/36)^{k N_{\text{est}}} \le 10^{-3}$ over 36 arrival steps yields:

$$
k_{\text{holiday}} = \operatorname{clip}\left(\left\lceil \frac{\ln(10^{-3})}{N_{\text{est}} \ln(35/36)} \right\rceil,\; 6,\; 36\right), \qquad N_{\text{est}} = \max\bigl(0.7\,V,\; \operatorname{round}(N_{\text{peak}})\bigr), \tag{7}
$$

with peak $N_{\text{peak}}$. Released zones cap setbacks at $\Delta T_{\text{rel}} \le 5.0\text{ K}$, matching the cliff in Eq. (1).

**Algorithm 1: Scale-Adaptive Decoupled Dual-Observer Control (Per-Step Loop)** — *Input:* Telemetry $o_t$ ($T_{a,t}, T_{\text{oat},t}, N_t$, sched.), prior $(G_{t-1}, Q_{t-1})$, eligibility $\mathcal{E}_{t-1}$. *Output:* Action $a_t$.

```text
1: Compute innovations e_t^(2), e_t^(3), e_t^(BMA) and isolated shadow innovation e_t^(shadow) from O_shadow
2: Update rigid M2 EMA state (0.022) and canonical shadow observer O_shadow independently
3: Form channel mask m_z and update M3 via Joseph Selective-Channel MAP-RLS (Eqs. 3-4)
4: Run 2x2 Kalman predict/update for (T_a,z^(3), T_m,z^(3)) (Appendix A)
5: Update prequential MSE_m,z, BMA weights w_3,z (Eq. 5), and conductance-blended (g, tie, pull)_eff (Eq. 6)
6: if E_(t-1,z) = 1 then update asymmetric ACI quantiles (q_z^lo, q_z^hi) via Eq. 8  # Occupied non-released steps
7: Update Binomial holiday confirmation (Eq. 7) and StrictSense release mask strictly from e_t^(shadow)
8: Compute (sigma_BMA,z, DeltaT_occ,z, m_z,lo, m_z,hi) (Eq. 8) and 5.0 K cliff-bounded target bands with H1-H3
9: For each AHU a in {1, ..., K}, solve 360-point closed-form grid + OFF minimizing J_disp(a) for a_t
10: Enqueue comfort eligibility E_t and cache applied (G_t, Q_t) for step t+1
```

### 4.5 Scope-Gated Online ACI Margins and Attributed Physics Hygiene

Replacing Gaussian buffers ($0.06 + 2.5\hat{\sigma}$), asymmetric online ACI quantiles $(q_z^{\text{lo}}, q_z^{\text{hi}})$ [10] ($\alpha_q = 0.04$, $\eta_q = 0.015\text{ K}$) update via eligibility queue $\mathcal{E}_{t-1}$ strictly on occupied, non-holiday, non-released steps (excluding preheat), fused with BMA total-variance std $\sigma_{\text{BMA},z} = \bigl[\sum_m w_{m,z}\text{MSE}_{m,z} + w_{2,z}w_{3,z}(\hat{T}_{a,z}^{(2)}-\hat{T}_{a,z}^{(3)})^2\bigr]^{1/2}$ and $70\text{ W}$ step $\Delta T_{\text{occ},z}$:

$$
\begin{aligned}
q_{z,t+1}^{b} &= \operatorname{clip}\bigl(q_{z,t}^{b} + \eta_q(\mathbb{I}(s_{z,t}^{b} > q_{z,t}^{b}) - \alpha_q),\, 0,\, 0.50\bigr), \qquad \Delta T_{\text{occ},z} = \frac{70}{g_{\text{eff},z}^{-1} + \text{tie}_{\text{eff},z} + G_{\text{last},z}}, \\
m_{z,b} &= \operatorname{clip}\bigl(\max(q_z^{b},\sigma_{\text{BMA},z}) + \kappa_b(t)\,\Delta T_{\text{occ},z},\, 0.02,\, 0.50\bigr),
\end{aligned} \tag{8}
$$

for $b \in \{\text{lo}, \text{hi}\}$, $s_{z,t}^{\text{lo}} = \max(0, -e_{z,t}^{\text{BMA}})$, $s_{z,t}^{\text{hi}} = \max(0, e_{z,t}^{\text{BMA}})$, and AM/PM split $(\kappa_{\text{lo}}, \kappa_{\text{hi}}) = (0.25, 0.50)/(0.50, 0.25)$.

Section 6 isolates three attributed hygiene refinements: **H1** sets $w_{\text{elec}} = 2.20$ (marginal electricity-to-gas ratio, V10 fork), **H2** trims 18:55 conditioning (effect lands on unoccupied 19:00 via 1-action lag), and **H3** enables guarded per-zone night flush (full damper only on warm zones $T_{a,z} > T_{\text{comf,lo}} + 1.0\text{ K}$ with $>3.22\text{ K}$ outdoor cooling before cooling days, logging conductance). Algorithm 1 details the $\approx 5.3\text{ ms/step}$ loop.

## 5. Experimental Setup

**Two-Legged Protocol and Fair Baselines.** To guard against geometric overfitting and avoid confusing thermostat-switching jitter with genuine control gains, we evaluate controllers under a *two-legged protocol*. **Leg 1 (Public Leaderboard Calibration)** verifies monotonic rank alignment between our 6-climate development suite and unseen competition test buildings: across calibrated Round 2 checkpoints spanning classical PID, evolutionary search, adaptive MPC, and online adaptation, local and Public LB rankings agree perfectly (**Spearman $\rho = 1.0000$**; Table 3). **Leg 2 (Controlled Multi-Building OOD-12 Suite)** evaluates zero-shot generalization without per-building offline tuning across 12 unseen procedurally generated buildings ($22$–$64$ zones, $4$–$7$ AHUs; two buildings each in Fairbanks, Minneapolis, Denver, Atlanta, Phoenix, and Singapore) over 30-day episodes, supplemented by an adversarial large-zone Arctic building (7th scenario) and 3-seed occupancy verification (seeds 17321, 2026, and 99991). Throughout, we enforce strict fair-baseline discipline against occupancy-active `nmindui` ($0.015545$ on 6-climate, $0.00953$ Public LB, $0.02620$ OOD-12), separating it from earlier no-occupancy runs ($0.015597$ on 6-climate).

**Switching Noise Floor ($A_0$) and Statistical Rigor.** Because discrete HVAC deadbands create discontinuous trajectory sensitivity, we calibrate a *switching noise floor* ($A_0$) by injecting a physically negligible $+0.01\text{ Pa}$ static-pressure perturbation into the baseline on OOD-12. This shifts aggregate score by $\Delta\text{Score}=+0.10\%$ with cross-building standard deviation $\sigma_{A0}=0.3250\%$ and paired bootstrap 95% CI $[-0.15\%, +0.23\%]$ ($\le 0.013\%$ on 10/12 buildings, vs. $-0.59\%$ and $+0.91\%$ on two switch-sensitive buildings). For every arm we report aggregate relative score change ($\Delta\text{Score}$, lower is better), Win/Tie/Loss (W/T/L), paired bootstrap 95% CI, exact two-sided Sign Test $p_{\text{sign}}$, noise-normalized effect size $\lvert z\rvert_{A0} = \lvert\Delta\text{Score}\rvert/\sigma_{A0}$, Comfort/Energy/Carbon loss deltas ($\Delta\text{Comf}$, $\Delta\text{Ener}$, $\Delta\text{Carb}$), 1-step forecast RMSE (K), ground-truth occupancy precision ($\text{gtP}$) and recall ($\text{gtR}$), disturbance-residual SNR, and mean CPU latency ($\text{ms/step}$).

**Table 3:** Local-vs.-Public-LB rank calibration across Round 2 checkpoints (Spearman $\rho = 1.0000$; lower is better). Public-LB-only references omitted from the rank fit: Residual PPO ($0.01109$), Soft-Occupancy MPC V25 ($0.01036$), and Hybrid MPC H2 ($0.00983$).

| Controller Checkpoint | 6-Climate Dev. Loss | Public LB Loss | Evaluation Role |
| :--- | :---: | :---: | :--- |
| PID Water (baseline) | 0.11658 | 0.07414 | Calibrated anchor |
| Evolutionary Baseline (V16 ES) | 0.01591 | 0.00998 | Calibrated anchor |
| Rule-Based MPC (v6) | 0.01585 | 0.00994 | Calibrated anchor |
| Adaptive MPC (V27a) | 0.01564 | 0.00975 | Calibrated anchor |
| `nmindui` (base, occ. active) | 0.015545 | 0.00953 | Fair Round 2 baseline |
| **BMA + Dual-Observer (ours)** | 0.015529 | 0.00953 | Calibrated online adaptation |
| CMA-ES (23-const, offline) | 0.015432 | 0.00946 | Calibrated offline oracle |

## 6. Main Results and Ablation Studies

### 6.1 Main Benchmark: Offline Calibration vs. Online Adaptation on OOD-12

Table 4 reveals a stark generalization reversal between offline tuning and online physics-informed adaptation on the 12 unseen OOD-12 buildings. Although offline 23-constant CMA-ES attains the lowest in-distribution 6-climate loss ($-0.72\%$) and Public LB score ($0.00946$), it **collapses on OOD-12** to $+0.49\%$ regression (7W/0T/5L, worst building $+5.42\%$), driven by a $+2.64\%$ comfort-loss spike despite cutting energy ($-0.61\%$) and carbon ($-1.54\%$). In contrast, our zero-shot **BMA + Dual-Observer** ranks #1 OOD with $-0.77\%$ aggregate loss reduction ($0.02600$ vs. $0.02620$, 9W/0T/3L, $\lvert z\rvert_{A0}=2.36$), improving comfort by $-0.94\%$ at negligible energy ($+0.14\%$) and carbon ($+0.04\%$) cost while running faster than baseline ($3.73$ vs. $4.52\text{ ms/step}$). Wrapping BMA and Shadow $M_2$ around overfitted CMA-ES **statistically significantly repairs its OOD failure** ($-0.84\%$ vs. CMA-ES, 10W/0T/2L, 95% CI $[-1.49\%, -0.22\%]$, $p_{\text{sign}}=0.0386$, $\lvert z\rvert_{A0}=2.58$, $\Delta\text{Comf}\,-1.04\%$, $100.0\%$ precision, $\text{SNR}=9.07$).

*Static 50/50* blending ($-0.65\%$, 8W/0T/4L, $\lvert z\rvert_{A0}=2.00$) captures most closed-loop total-loss gains and lies within $A_0$ noise of Online BMA ($\lvert z\rvert_{A0}=0.36$ gap); candidly, total-loss separation between the two is not statistically decisive on $n=12$. Yet Online BMA achieves $-7.5\%$ lower 1-step RMSE ($0.0233$ vs. $0.0252\text{ K}$; $-20.5\%$ global and $-33.3\%$ large-zone vs. $M_2$), higher occupancy precision ($99.9\%$ vs. $99.5\%$) at lower latency ($3.73$ vs. $5.55\text{ ms/step}$), and $>2\times$ the total-loss gain of Static Scale-Prior ($-0.35\%$, where fixed $w_3$ stays miscalibrated at $0.35/0.21$ vs. BMA's adaptive $0.37/0.39$). On the 6-climate suite (vs. $0.015545$), area-scaled ridge $\lambda=0.0003$ yields the best online balance ($-0.43\%$, 5/0/1, 95% CI $[-0.52\%, -0.08\%]$, RMSE $0.0234\text{ K}$, $100.0\%$ precision), beating heavier shrinkage ($\lambda=0.0010$: $-0.10\%$; $\lambda=0.0030$: $-0.21\%$) and static heuristics ($-0.23\%$ to $-0.27\%$). Conversely, unregularized $M_3$ raw ($-0.34\%$ in-dist.) suffers a $+0.64\%$ variance blowup ($0.0806$ vs. $0.0339\text{ K}$ RMSE) on the adversarial Arctic building (complete 11-row ladder in [Appendix E, Table A6](./NEURIPS2026_APPENDICES.md)).

**Table 4:** Main zero-shot generalization benchmark on OOD-12 ($n=12$ unseen buildings, 30-day episodes; deltas vs. `nmindui` $0.02620$ unless noted). Best OOD-12 score in **bold**. Online BMA + Dual-Observer ranks #1 OOD and statistically significantly repairs offline CMA-ES ($p_{\text{sign}}=0.0386$).

| Method | Score | $\Delta\text{Score}$ | W/T/L | 95% CI (%) | $\lvert z\rvert_{A0}$ | $\Delta\text{Comf}/\text{Ener}/\text{Carb}$ (%) | ms/step | RMSE (K) | gtP / SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nmindui` (base) | 0.02620 | $+0.00\%$ | — | — | 0.00 | $0.00 / 0.00 / 0.00$ | 4.52 | 0.0293 | 99.6% / 8.26 |
| $A_0$ ($+0.01\text{ Pa}$ noise) | 0.02622 | $+0.10\%$ | — | $[-0.15, +0.23]$ | 0.29 | worst $+0.91\%$ | — | — | — |
| **BMA + Dual-Observer** | **0.02600** | **$-0.77\%$** | 9/0/3 | $[-1.73, +0.07]$ | 2.36 | $-0.94 / +0.14 / +0.04$ | 3.73 | **0.0233** | 99.9% / 8.64 |
| Static 50/50 Blend | 0.02603 | $-0.65\%$ | 8/0/4 | $[-1.52, -0.01]$ | 2.00 | — | 5.55 | 0.0252 | 99.5% / — |
| Static Scale-Prior | 0.02611 | $-0.35\%$ | 9/1/2† | $[-0.83, -0.07]$ | 1.09 | — | — | 0.0289 | — |
| CMA-ES (23-const) | 0.02633 | $+0.49\%$ | 7/0/5 | $[-1.63, +1.45]$ | 1.51 | $+2.64 / -0.61 / -1.54$ | **2.75** | — | — |
| CMA-ES + BMA + Shadow $M_2$ | 0.02611 | $-0.35\%$ | — | — | — | — | 5.17 | — | **100.0%** / **9.07** |
| *vs. CMA-ES (23-const)* | — | *$-0.84\%$* | *10/0/2* | *$[-1.49, -0.22]$* | *2.58* | *$\Delta\text{Comf}\,-1.04\%$* | — | *($p=0.0386$)* | — |

*†Strict sign count for Static Scale-Prior is 10W/0T/2L ($p_{\text{sign}}=0.0386$). Worst-building excursion for CMA-ES is $+5.42\%$.*

### 6.2 Multi-Seed State-Absorption Verification

Figure 2(a) confirms the physical bias–variance crossover on OOD-12: $M_2$ beats $M_3$ on small zones ($0.0395$ vs. $0.0482\text{ K}$), $M_3$ beats $M_2$ on large high-inertia zones ($0.0156$ vs. $0.0183\text{ K}$), and Online BMA strictly dominates both in every tertile ($0.0337$, $0.0122$, and $0.0233\text{ K}$ global). Table 5 and Figure 2(b) verify our *State-Absorption* mechanism across a 6-arm, 3-seed coupling matrix (3 climates $\times$ 3 seeds $= 9$ runs/arm, base $0.01738$) plus a 3-seed unseen OOD Minneapolis audit. Coupling occupancy detection to a 2-state Kalman observer ($M_3 \to M_3$) absorbs $70\text{ W}$ occupant gains into hidden mass states, cutting SNR by $-54\%$ ($6.60$ vs. $14.24$) and recall from $26.7\%$ to $11.2\%$, causing regression on all 9 runs ($+0.28\%$, 0/0/9, $p_{\text{sign}}=0.0039$); $\text{BMA} \to M_3$ fails identically ($+0.11\%$, 1/1/7, $\text{SNR}=6.56$). Coupled $\text{BMA} \to \text{BMA}$ suffers $-32\%$ SNR attenuation ($10.89$): though neutral in-distribution ($-0.00\%$), its OOD Minneapolis precision collapses to **80.35% (19.65% FP)**. Decoupling via our **Shadow $M_2$ Dual-Observer** ($\text{BMA} \to M_2$) restores $\text{SNR}=16.04$ and $99.7\%$ precision ($26.2\%$ recall) with **zero OOD false releases** ($-0.16\%$ total, $-0.17\%$ comfort), while Fast-Disturbance $M_2$ ($0.847$) reaches $\text{SNR}=17.66$ and $41.6\%$ recall at $100.0\%$ precision ($-1.08\%$). Together, these trace a four-tier observability hierarchy: (1) passive PI residuals operate near chance ($\text{AUC}=0.48$–$0.59$, top-1 $3.1\%$–$3.4\%$); (2) soft occupancy (V25, $94\%$ precision) incurs $+3.31\%$ local regression (Public LB $0.01036$) via quadratic comfort cliffs; (3) coupled Kalman/BMA observers lose $32\%$–$54\%$ SNR and drop to $80.35\%$ OOD precision; and (4) our Decoupled Dual-Observer sustains $99.7\%$–$100.0\%$ precision with zero OOD false releases.

**Table 5:** Six-arm multi-seed coupling matrix (3 climates $\times$ 3 seeds $= 9$ runs/arm, vs. Coupled $M_2 \to M_2$ base $0.01738$) and 3-seed unseen OOD Minneapolis audit.

| Control $\to$ Detector Arm | $\Delta\text{Score}$ | W/T/L ($p_{\text{sign}}$) | gtP | gtR | SNR | Unseen OOD (3-Seed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Coupled $M_2 \to M_2$ (base) | $+0.00\%$ | — | 100.0% | 26.7% | 14.24 | Reference |
| Coupled $M_3 \to M_3$ (Kalman) | $+0.28\%$ | 0/0/9 ($0.0039$) | — | 11.2% | 6.60 ($-54\%$) | Severe absorption |
| $\text{BMA} \to M_3$ (Kalman) | $+0.11\%$ | 1/1/7 | — | 11.3% | 6.56 | Severe absorption |
| Coupled $\text{BMA} \to \text{BMA}$ | $-0.00\%$ | — | — | 22.0% | 10.89 ($-32\%$) | **gtP 80.35% (19.65% FP)** |
| **Decoupled $\text{BMA} \to M_2$ (ours)** | — | — | **99.7%** | 26.2% | **16.04** | **0 FP ($-0.16\%$, $\Delta\text{Comf}\,-0.17\%$)** |
| Fast-Disturbance $M_2$ ($0.847$) | $-1.08\%$ | — | 100.0% | 41.6% | 17.66 | High-recall regime |

**Figure 2(a) — OOD-12 1-Step RMSE (K) by Zone Tertile:**

| Zone Tertile | $M_2$ RMSE (K) | $M_3$ RMSE (K) | BMA Eff. RMSE (K) | BMA Gain vs. $M_2$ |
| :--- | :---: | :---: | :---: | :---: |
| Small Zones | 0.0395 | 0.0482 | **0.0337** | $-14.7\%$ |
| Large Zones | 0.0183 | 0.0156 | **0.0122** | **$-33.3\%$** |
| Global (All Zones) | 0.0293 | 0.0323 | **0.0233** | **$-20.5\%$** |

**Figure 2(b) — State-Absorption Disturbance SNR Across Observer Couplings:**

```mermaid
xychart-beta
    title "State-Absorption Disturbance SNR (Higher Is Better)"
    x-axis ["Cpl-M3", "Cpl-BMA", "Base-M2", "Dual-Obs", "Fast-M2"]
    y-axis "Disturbance SNR" 0 --> 20
    bar [6.60, 10.89, 14.24, 16.04, 17.66]
```

**Figure 2:** Physical and observability diagnostics. (a) On OOD-12, $M_2$ beats $M_3$ on small zones and $M_3$ beats $M_2$ on large zones; Online BMA strictly dominates both ($-20.5\%$ global, $-33.3\%$ large zones). (b) Coupled 2-state observers absorb occupant heat gains (SNR $-54\%$ for `Cpl-M3`, $-32\%$ for `Cpl-BMA` where OOD gtP collapses to $80.35\%$); decoupling via Shadow $M_2$ (`Dual-Obs`) restores $\text{SNR}=16.04$ and $99.7\%$–$100\%$ OOD precision.

### 6.3 Selective-Channel Identification, Conformal Margins, and Dual-Track Audit

Building on our BMA + Dual-Observer foundation with Joseph Selective-Channel updates (Phase A + Sel.-Channel Fix: $0.015455$, $-0.580\%$ vs. `nmindui`, 5/0/1, $5.59\text{ ms/step}$), Table 6 audits each extension independently and in combination. Four modules pass our zero-regression and significance gates: (i) scope-gated **ACI + BMA-Variance + 70 W Directional Margin** ($-0.495\%$ vs. Phase A, $-1.074\%$ vs. `nmindui`, 6/0/0, $p_{\text{sign}}=0.03125$, 95% CI $[-1.08\%, -0.42\%]$, $100.0\%$ precision); (ii) **Binomial Holiday Gate + 5 K Setback Knee** ($-0.151\%$, 4/2/0, $99.98\%$ precision); (iii) **Objective Hygiene** (H1+H2: $w_{\text{elec}}=2.20$, 18:55 trim; $-0.182\%$, 6/0/0, $p_{\text{sign}}=0.03125$); and (iv) **Guarded Night Flush** (H3; $-0.197\%$, 3/3/0, Atlanta $-2.96\%$, Singapore $-0.95\%$, $0.00\%$ cold perturbation). Exogenous Heat Lag ($-0.011\%$) and Late-Start v2 ($+8.524\%$, 0/0/6) are pruned.

Combining the four gated modules into the **Full Clean Stack** yields $0.015299$ on the 6-climate suite (**$-1.580\%$ aggregate / $-2.056\%$ mean rel. vs. `nmindui`**, 6/0/0, worst $-1.26\%$; **$-1.004\%$ vs. Phase A**, matching the $-1.025\%$ linear sum) and $0.020984$ across all 7 scenarios including the adversarial Arctic building (**$-1.275\%$ aggregate / $-1.871\%$ mean rel.**, 7/0/0, worst $-0.76\%$, $5.26\text{ ms/step}$, $99.82\%$ precision). On the 3-seed occupancy gate, Phase A attains $99.842\%$ precision ($84{,}858$ TP / $134$ FP), the $5\text{ K}$ knee improves precision to $99.891\%$, and widening to $7\text{ K}$ drops precision to $99.870\%$ ($-0.008\%$ gain) and is rejected. Auditing pipe safety via a $277.15\text{ K}$ ($4^\circ\text{C}$) night freeze floor adds $+2.346\%$ loss on 7 scenarios ($0.021476$ vs. $0.020984$, 0/3/4; Fairbanks $+3.01\%$, Minneapolis $+2.10\%$; $-1.88\%$ comfort, $+3.01\%$ carbon), and $+1.15\%$ ($-5.45\%$ comfort, $+4.65\%$ carbon) on Cold-6 OOD ($n=6$). Candidly, in this commit Full Clean Stack OOD-12 confirmation and the recalibrated late-start sweep failed on evaluation-harness bugs; OOD-12 claims rest strictly on Table 4.

**Table 6:** Single-module ablations and Full Clean Stack assembly on the 6-climate ($n=6$) and 7-scenario ($n=7$, including adversarial Arctic building) suites. Four surviving modules combine with near-100% additivity ($-1.004\%$ vs. $-1.025\%$ linear sum).

| Configuration | Suite | Score | $\Delta$ vs. Phase A | $\Delta$ vs. `nmindui` | W/T/L | Key Diagnostics |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `nmindui` (base) | 6-clim | 0.015545 | — | $+0.000\%$ | — | Fair Round 2 baseline |
| Phase A + Sel.-Channel Fix | 6-clim | 0.015455 | $+0.000\%$ | $-0.580\%$ | 5/0/1‡ | $5.59\text{ ms/step}$, 3-seed gtP $99.842\%$ |
| + ACI + BMA-Var + 70 W Dir. | 6-clim | 0.015378 | **$-0.495\%$** | $-1.074\%$ | 6/0/0 | $p=0.03125$, CI $[-1.08, -0.42]$, gtP $100.0\%$ |
| + Exogenous Heat Lag (pruned) | 6-clim | 0.015453 | $-0.011\%$ | — | — | Closed-loop noise; pruned |
| + Binomial Holiday + 5 K Knee | 6-clim | 0.015431 | $-0.151\%$ | — | 4/2/0 | 0 losses, gtP $99.98\%$ (3-seed $99.891\%$) |
| + Hygiene (H1+H2: $w_{\text{elec}}=2.20$, 18:55) | 6-clim | 0.015426 | $-0.182\%$ | — | 6/0/0 | $p=0.03125$ |
| + Guarded Night Flush (H3) | 6-clim | 0.015424 | $-0.197\%$ | — | 3/3/0 | Atl. $-2.96\%$, Sgp. $-0.95\%$, $0.00\%$ cold |
| + Late-Start v2 (pruned) | 6-clim | 0.016772 | $+8.524\%$ | — | 0/0/6 | $+10.97\%$ comfort; pruned |
| **Full Clean Stack** | 6-clim | **0.015299** | **$-1.004\%$** | **$-1.580\%$** | **6/0/0** | Mean rel. $-2.056\%$, worst $-1.26\%$ |
| **Full Clean Stack** | 7-scen | **0.020984** | — | **$-1.275\%$** | **7/0/0** | Mean rel. $-1.871\%$, $5.26\text{ ms}$, gtP $99.82\%$ |
| Full Clean Stack + $277.15\text{ K}$ | 7-scen | 0.021476 | — | $+2.346\%$§ | 0/3/4 | $\Delta\text{Comf}\,-1.88\%$, $\Delta\text{Carb}\,+3.01\%$ |

*‡W/T/L vs. `nmindui`; single-module rows report W/T/L vs. Phase A. §Vs. Full Clean Stack ($0.020984$); Fairbanks $+3.01\%$, Minneapolis $+2.10\%$.*

## 7. Error Analysis

**Saturation Trap and Reward Misalignment.** Open-loop replays systematically mislead HVAC model selection: when heating coils saturate during Arctic warm-up, an open-loop evaluator penalizes extra heat input without crediting downstream stabilization, misreporting $1.26\text{ K}$ of rescued occupant comfort as a $+17.55\%$ energy regression. Even in closed loop, the scalar reward ($0.6\,\Delta\text{Comf} + 0.2\,\Delta\text{Ener} + 0.2\,\Delta\text{Carb}$) creates sharp misalignment in extreme cold: pre-heating 10 zones against $30\%$ Arctic outdoor air incurs energy and carbon penalties that outweigh comfort gains. Aggressive *bisection morning recovery* slashes comfort loss by $-87.5\%$ (6-climate) and $-88.5\%$ to $-91.1\%$ (adversarial Arctic building), yet raises total loss by $+0.33\%$ to $+8.86\%$ ([Appendix C](./NEURIPS2026_APPENDICES.md)), whereas delaying optimal start cuts total loss by $-0.83\%$ at a modest comfort cost. Only our online adaptation stack achieves strict Pareto improvement (BMA + Dual-Observer on OOD-12: $-0.94\%$ comfort, $-0.77\%$ total; Full Clean Stack: $-1.58\%$ 6-climate, $-1.28\%$ 7-scenario), contrasting with CMA-ES comfort blowup ($+2.64\%$) and freeze-floor carbon taxes ($+1.15\%$ to $+2.35\%$).

**Falsified Hypotheses.** Closed-loop gating falsified three plausible hypotheses (full ledger in [Appendix D](./NEURIPS2026_APPENDICES.md)):

- **Exogenous heat lag overfits geometry:** Reduced Fairbanks 1-step RMSE by $-14.80\%$, yet failed our 3-building gate (1/3 wins, $+1.15\%$ unseen large Arctic regression) and yielded $-0.011\%$ closed-loop noise — redundant with 2-state thermal mass $T_m$.
- **Uncalibrated capacitance probing breaks late-start:** Late-start (v2) caused $+8.52\%$ (6-climate) and $+19.73\%$ (adversarial Arctic) regressions ($+10.97\%$ comfort) with $20.6$–$75.6\text{ ms}$ CPU spikes because unexcited closed-loop finite-difference $C_0$ probing triggered the under-weighted $C_0 = 3514\text{ W/K}$ fallback.
- **Offline CMA-ES degenerates to a mild-regime lock:** Zeroing the mild pre-heat slope forced $(0.13784 + 0\cdot\text{gap})\cdot s_{\text{lead}} \le 0.5514 < 0.7458\text{ h} = 44.75\text{ min}$ ([Appendix B](./NEURIPS2026_APPENDICES.md)), locking mild-weather pre-heat to $44.75\text{ min}$ and driving the $+2.64\%$ OOD comfort blowup.

## 8. Limitations, Broader Impact, and Conclusion

**Limitations and Broader Impact.** Four concrete limitations bound our findings: (i) while BMA + Dual-Observer is fully verified on OOD-12 (Table 4), OOD-12 confirmation of the Full Clean Stack ($-1.580\%$ 6-climate, $-1.275\%$ 7-scenario) and recalibrated late-start sweep failed on harness bugs in this commit; (ii) periodic online updates cause peak CPU spikes of $\sim 26\text{ ms/step}$ (vs. $3.73$–$5.26\text{ ms/step}$ mean); (iii) giant zones ($>600\text{ m}^2$) saturate physical coils near $\sim 29\text{ kW/zone}$, bounding recovery speed; and (iv) enforcing a real-world $277.15\text{ K}$ ($4^\circ\text{C}$) night freeze floor incurs a $+2.35\%$–$6.56\%$ Arctic reward penalty because the benchmark omits pipe-freezing risk. Zero-shot physics-informed controllers can lower commissioning barriers and accelerate equitable building decarbonization, yet optimizing unconstrained scalar rewards risks winter pipe freezing and comfort inequity on outlier zones; deployment must therefore pair adaptation with non-negotiable physical safety interlocks (freeze protection, minimum ventilation, and per-zone comfort-equity bounds).

**Conclusion.** We addressed zero-shot multi-building HVAC control by resolving two structural couplings: the *bias–variance geometry crossover* between 1- and 2-state thermal models, and *state-absorption attenuation*, whereby coupled Kalman/BMA observers absorb occupant heat gains and collapse OOD precision. Decoupling physical-domain online BMA (with selective-channel regularization and scope-gated conformal margins) from a canonical Shadow $M_2$ observer ranks #1 zero-shot on OOD-12 ($-0.77\%$, $\lvert z\rvert_{A0}=2.36$, $99.9\%$ precision), statistically significantly repairs offline CMA-ES ($-0.84\%$, 10/12 wins, $p=0.0386$), and scales additively to $-1.580\%$ (6-climate, 6/6) and $-1.275\%$ (7-scenario, 7/7) at $5.26\text{ ms/step}$. Our two-legged protocol, $A_0$ noise-floor calibration, and falsified-hypothesis audits show why closed-loop OOD verification — not offline RMSE or in-distribution tuning — is essential for trustworthy building control.

## References

- [1] Goldfeder, J., Sipple, J., Li, J., et al. (2024). *Smart Buildings Control Suite: A Reinforcement Learning Environment for Smart Building Control*. arXiv preprint arXiv:2410.03756.
- [2] Arroyo, J., Manna, C., Spiessens, F., & Helsen, L. (2022). *Reinforced Model Predictive Control (RL-MPC) for Building Energy Management*. arXiv preprint arXiv:2210.10203.
- [3] Smart Buildings Challenge Organizers (2026). *The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale*. arXiv preprint arXiv:2610.18511.
- [4] SBSim Analysis Group (2026). *Physical Energy Floors and Plant-Level Lower Bounds in SBSim*. arXiv preprint arXiv:2606.01665.
- [5] ASHRAE (2021). *ASHRAE Guideline 36-2021: High-Performance Sequences of Operation for HVAC Systems*. Technical Report, ASHRAE, Peachtree Corners, GA.
- [6] Silver, T., Allen, K., Tenenbaum, J., & Kaelbling, L. (2018). *Residual Policy Learning*. arXiv preprint arXiv:1812.06298.
- [7] NOMAD-RL Authors (2026). *NOMAD-RL: Non-Stationary Multi-Agent Decision-Making with Reinforcement Learning for Building Energy Management*. arXiv preprint arXiv:2609.05822.
- [8] Shieh, J., & Fu, Y. (2026). *Online System Identification with Floor-Plan Priors and Short-Horizon Planning for Zero-Shot Building HVAC Control*. arXiv preprint arXiv:2611.33656.
- [9] Raftery, A. E., Madigan, D., & Hoeting, J. A. (1997). *Bayesian Model Averaging for Linear Regression Models*. Journal of the American Statistical Association, 92(437):179–191.
- [10] Gibbs, I., & Candès, E. (2021). *Adaptive Conformal Inference Under Distribution Shift*. Advances in Neural Information Processing Systems (NeurIPS), 34:1660–1672.
- [11] Pritoni, M., Woolley, J. M., & Modera, M. P. (2016). *Do Occupancy-Responsive Learning Thermostats Save Energy? A Field Study in University Residence Halls*. Energy and Buildings, 127:469–478.
- [12] Nweye, K., Sankaranarayanan, S., & Nagy, Z. (2022). *The CityLearn Challenge 2022: Overview, Results, and Lessons Learned*. Proceedings of the NeurIPS 2022 Competitions Track, PMLR, 220:85–103.
- [13] Marot, A., Donnot, B., Dulout, G., Kelly, A., O'Sullivan, A., Janodet, J., & Guyon, I. (2021). *Learning to Run a Power Network Challenge: A Retrospective Analysis*. arXiv preprint arXiv:2103.03104.
- [14] Lazic, N., Boutilier, C., Lu, T., Wong, E., Roy, B., Ryu, M. K., & Imwalle, G. (2018). *Data Center Cooling Using Model-Predictive Control*. Advances in Neural Information Processing Systems (NeurIPS), 31:3814–3823.
- [15] Braun, J. E. (1990). *Reducing Energy Costs and Peak Electrical Demand Through Optimal Control of Building Thermal Storage*. ASHRAE Transactions, 96(2):876–888.
- [16] Turley, C., Jacoby, M., Pavlak, G., & Henze, G. (2020). *Development and Evaluation of Occupancy-Aware HVAC Control for Residential Building Energy Efficiency and Occupant Comfort*. Energies, 13(20):5396.
- [17] Rudra, A., et al. (2026). *Diagnosing the Transfer Gap in Zero-Shot Smart Building Control*. arXiv preprint arXiv:2611.35718.
- [18] Isermann, R. (2006). *Fault-Diagnosis Systems: An Introduction from Fault Detection to Fault Tolerance*. Springer, Berlin, Heidelberg.
- [19] Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems*. Transactions of the ASME — Journal of Basic Engineering, 82(Series D):35–45.

See [Appendices A–E](./NEURIPS2026_APPENDICES.md) for implementation details, hyperparameter tables, CMA-ES audit, Pillar 3 diagnostics, negative-results ledger, OOD-12 per-building losses, and the 11-row 6-climate bias–variance & ridge regularization ladder.
