# Scale-Adaptive Decoupled Dual-Observer Control with Selective-Channel Identification and Conformal Margins for Zero-Shot Multi-Building HVAC

**Hoang Dat, Huu Canh, Thanh Hung** — Repository commit `ec68a62`

---

## Abstract

Zero-shot HVAC control across unseen buildings and climates is a delayed, partially observable hybrid Markov decision process under strict CPU latency ($\le 10\text{ ms/step}$) and asymmetric comfort–carbon penalties. On the NeurIPS 2026 Smart Buildings Challenge Round 2 clean simulator, we identify two core theoretical tensions: (i) a *zone-scale bias–variance trade-off*, where rigid low-order models mispredict large zones while unconstrained two-state estimators overfit small zones and drift during idle nights; and (ii) a *state-absorption (innovation-masking) pathology*, where fast adaptive thermal-mass states absorb the $70\text{ W}$ metabolic signature of an occupant's departure, collapsing sensing SNR. We resolve both with a unified *Scale-Adaptive Decoupled Dual-Observer* architecture atop a closed-form physics-inversion backbone: area-scaled two-state MAP-RLS with a $2\times 2$ Kalman filter and Joseph-form selective-channel update (guaranteeing positive semidefiniteness and zero idle drift), physical-domain online prequential Bayesian Model Averaging (BMA), a decoupled canonical shadow observer dedicated to strict departure crediting and Binomial holiday detection, and scope-gated online Adaptive Conformal Inference (ACI) margins. Under a two-legged evaluation calibrated against the chaotic switching noise floor ($\sigma_{A0}=0.325\%$), our online BMA observer ranks first on an unseen 12-building OOD suite ($-0.77\%$, $\lvert z\rvert=2.36$, $-20.5\%$ 1-step RMSE, $-33.3\%$ on large zones) while offline CMA-ES regresses ($+0.49\%$ OOD) and recovers $-0.84\%$ additively when paired with our observer ($10/12$, $p=0.0386$). The full selective-channel and ACI stack reaches $-1.58\%$ ($6/6$) and $-1.28\%$ ($7/7$, including an adversarial large-zone canary) with $99.8\%$–$100\%$ occupancy precision at $\approx 5.3\text{ ms/step}$.

---

## 1. Introduction

Commercial buildings account for roughly one-third of global energy consumption and a substantial share of urban greenhouse gas emissions, with heating, ventilation, and air conditioning (HVAC) representing the single largest controllable load [1, 17]. Deploying autonomous HVAC controllers at scale remains an open sequential decision-making problem because every physical facility differs in floor area, thermal capacitance, envelope conductance, air-handling unit (AHU) topology, and local climate. Conventional model-based commissioning requires weeks of building-specific engineering, while black-box data-driven policies struggle to transfer zero-shot to unseen geometries without violating occupant comfort or equipment limits [18].

The NeurIPS 2026 Smart Buildings Challenge [18] formalizes this zero-shot generalization problem over 30-day, 5-minute control episodes on unseen buildings and weather stations. Crucially, the Round 2 clean simulator reset patched three physics and evaluation defects—restoring boiler energy conservation (PR #2), correcting AHU mass-flow thermal mixing (PR #3), and fixing procedural building-generator seeding (PR #5)—thereby eliminating boiler-storage exploits that dominated Round 1 and refocusing the field on genuine physical identification and control [4]. Under the clean Round 2 physics, zero-shot HVAC control presents four tightly coupled challenges:

- **C1: Zero-shot cross-building and cross-climate shift.** Policies must generalize without offline fine-tuning across buildings spanning $V \in [22, 146]$ thermal zones, $K \in [3, 15]$ AHUs, and $3{,}000$–$36{,}000\text{ m}^2$ of floor area, from sub-Arctic winters to arid deserts.
- **C2: Delayed partial observability.** Unmeasured thermal mass temperatures $T_m$, unmeasured per-zone occupancy, a one-action delay on zone air-temperature sensors, and a two-step total lag on building-wide occupant counts prevent direct state feedback.
- **C3: Asymmetric nonlinear reward and chaotic switching.** The per-step reward weights occupant comfort $3\times$ over energy and carbon individually, imposes a quadratic penalty cliff beyond $5\text{ K}$ of thermal shortfall, and exhibits discrete-switching sensitivity where a $0.01\text{ Pa}$ static-pressure perturbation induces a root-mean-square episode score jitter of $\sigma_{A0} = 0.325\%$.
- **C4: Strict CPU latency.** Controllers must execute entirely on CPU within $\le 10\text{ ms/step}$ per building, precluding heavy online nonlinear optimization or large neural rollouts.

Existing paradigms leave clear structural gaps across C1–C4. Rule-based and proportional–integral (PI) strategies such as ASHRAE Guideline 36 [2] are fast and robust but ignore zone-specific thermal dynamics and latent occupancy departures. Model-free and residual reinforcement learning (RL) [15, 19] suffer from sample inefficiency and severe distribution shift across unseen building topologies. Offline black-box calibration via evolutionary strategies (ES) or CMA-ES [14] can squeeze public-benchmark scores by tuning dozens of scalar constants, yet overfits the public climate mix and regresses on unseen buildings. Conversely, numerical multi-step linear or nonlinear model predictive control (LP/NMPC) [1] struggles to meet the $10\text{ ms/step}$ CPU budget at $V \approx 146$ zones and degrades when multi-step predictions amplify model mismatch.

**Attribution and Scope.** We build transparently on strong open-source community foundations: the MIT-licensed `v6` physics controller, the Apache-2.0 `nmindui` closed-form physics-inversion backbone (which introduced strict departure crediting, hereafter *StrictSense*), and the Apache-2.0 `alifeofavibecoder`/`elreyleon` V10 fork (which adds 23 CMA-ES-calibrated constants on top of `nmindui`). We also separate three attributed physics-hygiene refinements (H1–H3: matched electricity-to-gas weighting, terminal-step dispatch trimming, and guarded per-zone night free-cooling) from our core algorithmic contribution so that every gain is cleanly credited.

**Unified Architectural Contribution.** Rather than assembling ad-hoc competition heuristics, we propose a single unified architecture—the **Scale-Adaptive Decoupled Dual-Observer** controller (Figure 1)—grounded in three coupled mechanisms:

1. **Scale-Adaptive Two-State Identification with Joseph-Form Selective-Channel MAP-RLS and Physical-Domain BMA:** We pair a rigid one-state virtual-mass baseline ($M_2$) with an area-scaled two-state MAP-RLS and $2\times 2$ Kalman filter ($M_3$) whose selective-channel Joseph update prevents idle-night ridge shrinkage and daytime collinearity while guaranteeing positive semidefiniteness. Online prequential Bayesian Model Averaging (BMA) [12] blends $M_2$ and $M_3$ in the physical conductance domain, resolving the zone-scale bias–variance trade-off without hard thresholds.
2. **Decoupled Dual-Observer for Latent Occupancy Sensing:** We uncover and characterize *state-absorption (innovation masking)*, whereby fast adaptive thermal-mass states absorb the $70\text{ W}$ metabolic heat drop of a departing occupant and destroy departure SNR. Decoupling the control observer ($\text{BMA}(M_2, M_3)$) from a rigid canonical shadow $M_2$ sensing observer restores $99.8\%$–$100\%$ occupancy precision, complemented by an exact Binomial sequential holiday test and cliff-bounded $5.0\text{ K}$ cold release.
3. **Scope-Gated Online Adaptive Conformal Margins:** We replace heuristic Gaussian safety buffers with asymmetric online Adaptive Conformal Inference (ACI) quantiles [5] updated strictly on occupied comfort steps, fused with Law-of-Total-Variance BMA uncertainty and directional $70\text{ W}$ stiffness steps.

Empirically, under a two-legged evaluation protocol (public leaderboard plus an unseen 12-building OOD suite calibrated against $\sigma_{A0}=0.325\%$), our online BMA dual-observer ranks first on OOD ($-0.77\%$, $\lvert z\rvert=2.36$, reducing one-step prediction RMSE by $20.5\%$ overall and $33.3\%$ on large zones) while offline CMA-ES regresses ($+0.49\%$ OOD). Moreover, our observer recovers $-0.84\%$ additively when combined with CMA-ES ($10/12$ buildings, $p=0.0386$). Activating the Joseph-form selective-channel fix and ACI margins yields $-1.58\%$ ($6/6$) and $-1.28\%$ ($7/7$, including an adversarial large-zone cold canary) at $\approx 5.3\text{ ms/step}$ on CPU.

```mermaid
flowchart LR
    OBS["Telemetry o_t: Ta,t (1-act lag), Nt (2-step lag), T_oat, schedule, AHU states"]

    subgraph L1["Layer 1: Online Multi-Timescale Identification"]
        M2["Rigid 1-State (M2): Area prior g0, EMA Tm, low variance (small zones)"]
        M3["Adaptive 2-State (M3): Joseph Selective-Channel MAP-RLS + 2×2 Kalman"]
        BMA["Physical-Domain BMA: Prequential w3 ∈ [0.05, 0.95] → (g_eff, tie_eff, pull_eff)"]
    end

    subgraph L2["Layer 2: Decoupled Latent Sensing"]
        SHADOW["Shadow Canonical M2 Observer: Rigid sensing branch (zero absorption); StrictSense (70 W, SNR > 8) + Binomial Holiday"]
    end

    subgraph L3["Layer 3: Uncertainty-Aware Dispatch"]
        ACI["Scope-Gated ACI Margins: Asymmetric (q_lo, q_hi) + σ_BMA + directional 70 W step ΔT_occ"]
        DISP["Closed-Form Dispatch: 360-pt AHU grid + OFF; min w_e(P_fan + P_ch) + ΣQ + w_c Σmiss"]
    end

    OBS --> M2
    OBS --> M3
    OBS -.->|"Raw Ta,t, Nt (bypass M3 / BMA)"| SHADOW
    M2 --> BMA
    M3 --> BMA
    BMA --> ACI
    BMA --> DISP
    SHADOW -.->|"Release / Holiday mask"| DISP
    ACI -->|"Target band: T_lo + m_lo to T_hi - m_hi"| DISP

    classDef env fill:#f3f4f6,stroke:#6b7280,color:#111827
    classDef l1 fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef l2 fill:#fff7ed,stroke:#ea580c,color:#9a3412
    classDef l3 fill:#f0fdfa,stroke:#0d9488,color:#134e4a
    class OBS env
    class M2,M3,BMA l1
    class SHADOW l2
    class ACI,DISP l3
```

**Figure 1:** Three-layer zero-shot control pipeline of the *Scale-Adaptive Decoupled Dual-Observer*. **Layer 1** blends a rigid one-state model ($M_2$) and a selective-channel two-state MAP-RLS/Kalman estimator ($M_3$) in the physical conductance domain via online prequential BMA. **Layer 2** runs a decoupled canonical shadow $M_2$ observer solely for $70\text{ W}$ occupant-departure detection and Binomial holiday confirmation, isolating sensing innovations from thermal-mass absorption. **Layer 3** combines scope-gated online ACI comfort margins with closed-form physics-inversion dispatch.

---

## 2. Problem Formulation and System Physics

We formulate zero-shot multi-zone building control as a **Zero-Shot Multi-Entity Hybrid POMDP** over a 30-day episode of $T = 8{,}640$ discrete steps with sampling interval $\Delta t = 300\text{ s}$ (5 minutes) [18]. Each episode instantiates an unseen building graph consisting of $V$ thermal zones partitioned across $K$ air-handling units ($\mathcal{G}_a \subset \{1,\dots,V\}$ for $a \in \{1,\dots,K\}$) and a central hot-water plant, driven by an unseen weather trajectory. No historical trajectories from the test building or weather station are available prior to $t=0$.

### 2.1 Coupled Three-Layer Decomposition, Spaces, and Latencies

To make real-time control tractable under $\le 10\text{ ms/step}$, we decompose the POMDP into three coupled online subproblems: **(L1) Online System Identification**, estimating per-zone thermal dynamics and unmeasured thermal-mass states $T_{m,z}$ from streaming telemetry; **(L2) Latent Context Inference**, inferring unmeasured per-zone occupancy departures and unannounced holidays from noisy thermal innovations and building-wide counts; and **(L3) Constrained Hybrid Dispatch**, selecting discrete equipment modes and continuous setpoints that minimize expected comfort, energy, and carbon loss subject to hard actuator bounds.

At each step $t$, the controller observes per-zone air temperatures $T_{a,z,t}$, comfort bounds $[T_{\text{comf,lo}}, T_{\text{comf,hi}}]$, actuator readbacks (damper position, reheat valve, airflow), per-AHU supply air temperatures, static pressures, recirculation fractions, hot-water supply temperature, outside air temperature $T_{\text{oat},t}$, calendar time, building-wide occupant count $N_t$, a scheduled occupancy flag, and static metadata (zone floor areas $A_z$ and AHU-to-zone mapping). No future weather forecast is provided. The hybrid action space combines discrete equipment switches and continuous setpoints:

$$
a_t = \bigl(a_t^{\text{disc}},\, a_t^{\text{cont}}\bigr), \qquad a_t^{\text{disc}} \in \{0, 1\}^{K+1}, \qquad a_t^{\text{cont}} \in [-1, 1]^{3K + 2 + 2V}, \tag{1}
$$

where $a_t^{\text{disc}}$ toggles the $K$ AHU fans and the central boiler, and $a_t^{\text{cont}}$ commands per-AHU supply-air temperature, static pressure, and recirculation fraction ($3K$), central plant hot-water supply temperature and differential pressure ($2$), and per-zone VAV damper position and hydronic reheat valve ($2V$).

Two sensor latency conventions are critical for causal identification and occupancy tracking:

1. **Zone air temperature (1-action lag):** An action $a_t$ issued after observing $T_{a,z,t}$ takes effect over $[t, t+1)$ and is reflected in $T_{a,z,t+1}$.
2. **Building-wide occupant count (2-step total lag):** The simulator reports $N_t$ with a 1-step physical sensing delay, and aligning step-$t$ thermal transitions with count changes introduces a second 1-step software alignment delay, yielding a 2-step total lag between an occupancy transition and its confirmed count delta.

### 2.2 Reward Function and Hard Equipment Physics

At each step $t$, the environment returns a scalar reward balancing occupant productivity (comfort) $p_t \le 0$, carbon emissions $c_t \ge 0$, and energy consumption $e_t \ge 0$:

$$
r_t = 0.6\, p_t - 0.2\, c_t - 0.2\, e_t, \tag{2}
$$

and the episode score is the mean absolute reward $\lvert\bar{r}\rvert = \bigl\lvert\frac{1}{T}\sum_{t=0}^{T-1} r_t\bigr\rvert$ (lower is better). When the building is unoccupied ($N_t = 0$), productivity loss vanishes ($p_t = 0$). When occupied ($N_t > 0$), $p_t$ is normalized by the active occupant count and aggregates per-zone thermal shortfalls $\delta_z = \max(0,\, T_{\text{comf,lo}} - T_{a,z},\, T_{a,z} - T_{\text{comf,hi}})$ through a piecewise linear–quadratic penalty with a steep cliff beyond $5\text{ K}$:

$$
\phi(\delta_z) = \mathbb{I}(\delta_z > 0)\!\left[\min(\delta_z, 5) + \mathbb{I}(\delta_z > 5)\,\frac{(\delta_z - 5)^2}{5}\right]. \tag{3}
$$

Across electricity and natural gas pricing and emission factors, the effective electricity-to-gas marginal cost ratio in Eq. (2) is $w_{\text{elec}} \approx 2.20$.

Physical equipment constraints create sharp non-convexities and hard performance floors:

- **Cooling-only AHUs and cubic fan law:** AHUs provide mechanical cooling only ($\text{COP} = 3.5$, fan efficiency $\eta_{\text{fan}} = 0.9$); all space heating must come from zone hydronic reheat coils (capped at $\approx 29\text{ kW/zone}$) with discharge temperature capped at $308.15\text{ K}$ ($35^\circ\text{C}$). Fan power obeys $P_{\text{fan}} \propto \Delta P_{\text{static}}^{1.5}$ with a minimum static pressure $\Delta P_{\text{static}} \ge 200\text{ Pa}$; operating at the $2{,}000\text{ Pa}$ ceiling consumes $31.6\times$ the fan power of the $200\text{ Pa}$ floor.
- **Ventilation and recirculation bounds:** AHU recirculation is capped at $r \le 0.70$ (enforcing $\ge 30\%$ outside air whenever the fan runs), creating an *Arctic dead-zone* below $T_{\text{oat}} < -6.8^\circ\text{C}$ where mixed air cannot reach heating setpoints without heavy reheat. Minimum VAV dampers are clamped at $\theta_z \ge 0.10$.
- **Envelope and metabolic dynamics:** Building envelopes exhibit slow thermal decay ($\tau \approx 24.5\text{ h}$), while each occupant contributes $70\text{ W}$ of sensible metabolic heat gain—small in absolute power, yet decisive for latent departure detection.

### 2.3 Climate Cost Anatomy and Physical Floors

Empirical decomposition across diverse U.S. climates reveals a highly skewed cost structure (Table 1). Extreme-cold sub-Arctic scenarios (e.g., Fairbanks) account for $43\%$–$50\%$ of aggregate multi-station loss, with $\approx 70\%$ of that cost driven by natural-gas carbon emissions from space heating. Moreover, morning preheat and arrival hours (01:00–08:00) concentrate $61\%$ of daily loss in Fairbanks and $73\%$ in mild/humid climates (Atlanta). Across stations, a simple heating/cooling degree-day (HDD/CDD) linear regression explains $R^2 = 0.92$ of cross-scenario score variance. Conversely, in hot arid climates (Phoenix), baseline physics-inversion controllers already operate at a cooling-floor ratio of $1.000$ (leaving $0\%$ supply-air/recirculation regret and $0\%$ time-of-use arbitrage gain), confirming that sustainable zero-shot gains must come from better online thermal identification, accurate occupancy sensing, and tighter uncertainty calibration rather than cooling-loop heuristics.

**Table 1:** Summary of the Zero-Shot Multi-Entity Hybrid POMDP formulation, hard equipment physics, sensor latencies, and climate cost anatomy under the Round 2 clean simulator.

| Category | Quantity / Property | Specification & Operational Impact |
| :--- | :--- | :--- |
| **POMDP Horizon** | Episode length | $T = 8{,}640$ steps ($\Delta t = 300\text{ s}$, 30 days), zero-shot unseen building + climate |
| | Scale range | $V \in [22, 146]$ zones, $K \in [3, 15]$ AHUs, floor area $3\text{k}$–$36\text{k m}^2$ |
| | Hybrid action space | $a^{\text{disc}} \in \{0,1\}^{K+1}$, $a^{\text{cont}} \in [-1,1]^{3K+2+2V}$; CPU budget $\le 10\text{ ms/step}$ |
| **Sensor Lags** | Zone air temperature $T_{a,z}$ | 1-action delay ($a_t$ realized in $T_{a,z,t+1}$) |
| | Building occupant count $N_t$ | 2-step total lag (1-step simulator delay + 1-step software alignment) |
| **Reward** | Objective | $r_t = 0.6\,p_t - 0.2\,c_t - 0.2\,e_t$; score $\lvert\bar{r}\rvert$ (lower is better); $p_t=0$ if $N_t=0$ |
| | Shortfall penalty $\phi(\delta_z)$ | Linear up to $5\text{ K}$, quadratic cliff $(\delta_z-5)^2/5$ for $\delta_z > 5\text{ K}$ |
| | Energy ratio & noise | Elec./gas weight $w_{\text{elec}} \approx 2.20$; switching noise floor $\sigma_{A0}=0.325\%$ ($0.01\text{ Pa}$) |
| **Hard Physics** | AHU cooling & fan | Cooling-only ($\text{COP}=3.5$, $\eta_{\text{fan}}=0.9$); $\Delta P \ge 200\text{ Pa}$, $P_{\text{fan}}\propto \Delta P^{1.5}$ ($31.6\times$ at $2\text{k Pa}$) |
| | Ventilation & dampers | Recirc. $r \le 0.70$ ($\ge 30\%$ OA; Arctic dead-zone $T_{\text{oat}} < -6.8^\circ\text{C}$); damper $\theta_z \ge 0.10$ |
| | Hydronic reheat | Discharge cap $308.15\text{ K}$; coil cap $\approx 29\text{ kW/zone}$ (saturation in large cold rooms) |
| | Thermal & metabolic | Envelope time constant $\tau \approx 24.5\text{ h}$; occupant metabolic gain $70\text{ W/person}$ |
| **Cost Anatomy** | Climate concentration | Fairbanks drives $43\%$–$50\%$ of total loss ($70\%$ gas carbon); HDD/CDD $R^2=0.92$ |
| | Diurnal concentration | Morning window (01:00–08:00) drives $61\%$ (Fairbanks) and $73\%$ (Atlanta) of loss |
| | Cooling floor | Phoenix cooling-floor ratio $= 1.000$; $0\%$ TOU and SAT/recirculation regret |

---

## 3. Related Work

Rather than listing building-control studies chronologically, we organize prior work into a **problem-driven five-paradigm taxonomy** mapped directly onto the three coupled layers of our POMDP (L1: System ID, L2: Latent Context Sensing, L3: Constrained Hybrid Dispatch). Table 2 summarizes representative methods, Round 2 clean benchmark scores, and structural failure modes.

**1. Classical PI, Rule-Based Control (RBC), and ASHRAE Guideline 36.** Industrial building automation relies on decentralized PI loops and trim-and-respond reset sequences standardized in ASHRAE Guideline 36 [2, 11]. While computationally negligible ($< 0.5\text{ ms/step}$) and immune to model divergence, PI/RBC lacks an explicit thermal model (no L1) and relies solely on fixed occupancy schedules (no L2). On the clean Round 2 benchmark, starter-kit PID scores $0.06404$ and tuned Guideline 36 reaches $0.01044$ [14], leaving large comfort and preheat inefficiencies unresolved.

**2. Model-Free and Residual Reinforcement Learning.** Deep RL and residual-policy methods [9, 10, 15, 19] learn direct mappings from observations to continuous or hybrid actions without explicit physical equations. Although effective on fixed buildings with abundant training rollouts [8], model-free RL faces severe sample complexity and topology-shift failures under zero-shot transfer across variable $(V, K)$ graphs (C1). Moreover, standard RL policies lack calibrated per-zone uncertainty bounds to guard against the $>5\text{ K}$ quadratic comfort cliff (C3).

**3. Black-Box Offline Calibration (ES / CMA-ES).** A prominent competition strategy freezes a physics-based controller structure and optimizes its scalar hyperparameters offline via evolutionary strategies or CMA-ES [14]. For example, the public Apache-2.0 `alifeofavibecoder`/`elreyleon` V10 fork tunes 23 regime-switching constants atop the `nmindui` backbone, improving the public leaderboard score from $0.00953$ to $0.00946$. However, as both Shieh and Fu [14] and our OOD audit demonstrate, offline black-box calibration overfits the public climate distribution: constants tuned on a handful of public scenarios lock in brittle regime thresholds and regress on unseen buildings and stress climates ($+0.49\%$ OOD regression in our experiments).

**4. Numerical Multi-Step LP / Nonlinear MPC.** Receding-horizon optimal control using linear or nonlinear grey-box models [1, 3, 16] is theoretically well-suited to preheating and thermal-mass precooling (L3). In zero-shot multi-zone deployment, however, numerical multi-step MPC encounters two practical barriers: solving coupled mixed-integer or nonlinear programs across $V \le 146$ zones routinely exceeds the $10\text{ ms/step}$ CPU limit (C4), and multi-step rollouts compound model-identification errors in large rooms where prior airflow gains are miscalibrated [13].

**5. Online Grey-Box System Identification with Physics-Inversion Dispatch.** Recent Round 2 works demonstrate that coupling lightweight online recursive least squares (RLS) [14] or closed-form thermal-balance inversion (such as the MIT `v6` controller at $0.00994$ and the Apache-2.0 `nmindui` backbone at $0.00953$) achieves strong zero-shot generalization within $1$–$5\text{ ms/step}$. Shieh and Fu [14] show that online RLS can largely replace floor-plan priors on unseen buildings (reaching $0.00961$ public), while Rudra et al. [13] diagnose that physics-prior planners degrade most severely in large rooms where airflow priors overestimate gain. Yet existing Paradigm-5 controllers still suffer from two unaddressed structural flaws: (i) a single fixed-order thermal model cannot simultaneously achieve low variance in small zones and low bias in large high-capacitance zones without idle-period parameter drift; and (ii) coupling an adaptive thermal observer directly to latent occupancy detection triggers *state-absorption*, masking $70\text{ W}$ departure innovations. Our Scale-Adaptive Decoupled Dual-Observer resolves both flaws within the Paradigm-5 latency envelope.

**Table 2:** Problem-driven five-paradigm taxonomy mapped across the three POMDP control layers (L1: System ID, L2: Latent Context Sensing, L3: Hybrid Dispatch), with representative Round 2 clean benchmark scores ($\lvert\bar{r}\rvert$, lower is better) and structural failure modes.

| Paradigm | L1: System ID | L2: Latent Sensing | L3: Hybrid Dispatch | Rep. Score | Structural Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1. PI / RBC & ASHRAE G36 [2] | None (model-free feedback) | Schedule-only | Trim-and-respond reset rules | $0.06404$ (PID); $0.01044$ (G36) | Ignores thermal capacitance, preheat dynamics, and early departures |
| 2. Model-Free / Residual RL [15, 19] | Implicit in weights | Implicit in RNN/history | End-to-end or residual policy | High variance OOD | Topology shift across $(V,K)$; poor $>5\text{ K}$ cliff calibration |
| 3. Offline Calibration / CMA-ES [14] | Fixed prior + tuned scalars | Tuned static thresholds | Backbone with offline constants | $0.00946$ (V10 fork, public) | Overfits public climate mix; regresses on unseen OOD buildings |
| 4. Numerical LP / NMPC [1, 13] | Offline/online grey-box | External or none | Multi-step convex/NLP solver | $0.0160$–$0.0182$ (planner) | Exceeds $10\text{ ms}$ at $V\approx 146$; rollout error amplification in large rooms |
| 5. Online SysID + Inversion (**Ours**) | Scale-adaptive BMA ($M_2,M_3$) + Joseph RLS | Decoupled shadow $M_2$ + Binomial | Closed-form grid + ACI margins | $0.00953$ (base); **#1 OOD** | Prior art: scale bias–variance & state-absorption (resolved here) |

### 3.1 Broader Literature Bridge

The three bottlenecks isolated in our study connect directly to broader machine learning and control theory communities, while maintaining clear scope boundaries for CPU-constrained zero-shot deployment:

- **Amortized System Identification and Meta-Priors:** Our area-scaled physical prior $\theta_{0,z}$ and online prequential BMA [12] act as a lightweight analytical surrogate for amortized Bayesian meta-learning over building graphs, avoiding neural inference latency while remaining strictly causal.
- **Fault Detection and Innovation Masking:** The state-absorption pathology we uncover in latent occupancy detection is a domain-specific instance of *fault-masking* in adaptive observers [6], where fast state estimation absorbs abrupt unmodeled inputs (here, a $70\text{ W}$ occupant departure) into slow state residuals. Decoupling the sensing observer resolves this cleanly without sacrificing control accuracy.
- **Distribution-Free Online Uncertainty and Differentiable MPC:** By pairing online Adaptive Conformal Inference [5] with closed-form physics inversion, we obtain distribution-free finite-sample coverage guarantees for asymmetric comfort margins without Gaussian tail assumptions. Extending our selective-channel two-state dynamics to differentiable or terminal-cost multi-step MPC and active excitation probing remains a promising direction for future work outside the $10\text{ ms}$ CPU-only scope.

---

## 4. Method: Scale-Adaptive Decoupled Dual-Observer Control

We now detail our unified zero-shot control architecture. Each component is designed to operate causally in closed form within the $\le 10\text{ ms/step}$ CPU budget while resolving the two theoretical tensions identified in Section 1: the zone-scale bias–variance trade-off and the state-absorption (innovation-masking) pathology.

### 4.1 Closed-Form Three-Tier Physics-Inversion Backbone

We build on the Apache-2.0 `nmindui` closed-form physics-inversion backbone, which provides a fast, physically grounded baseline across arbitrary $(V, K)$ building graphs. For each zone $z \in \{1,\dots,V\}$ with floor area $A_z$ ($\text{m}^2$), the baseline one-state plus virtual-mass model ($M_2$) parameterizes one-step thermal dynamics over $\Delta t = 300\text{ s}$ using area-scaled physical priors:

$$
g_{0,z} = \frac{300}{3620\, A_z}, \qquad \kappa_z = 8\, A_z, \qquad \Delta L_{\text{mode},z} = 8\, A_z, \tag{4}
$$

where $g_{0,z}$ ($\text{K/W}$) is the nominal temperature sensitivity to net thermal power, $\kappa_z$ ($\text{W/K}$) is the coupling conductance to a virtual thermal mass $T_{m,z}^{(2)}$, and $\Delta L_{\text{mode},z}$ ($\text{W}$) captures the scheduled occupied-versus-unoccupied internal load shift. The virtual mass tracks zone air temperature via a slow exponential moving average,

$$
T_{m,z,t+1}^{(2)} = (1 - 0.022)\, T_{m,z,t}^{(2)} + 0.022\, T_{a,z,t}. \tag{5}
$$

Given effective per-zone thermal parameters $(g_{\text{eff},z}, \text{tie}_{\text{eff},z}, \text{pull}_{\text{eff},z})$ and target comfort intervals $[T_{z,\text{lo}}, T_{z,\text{hi}}]$, the one-step predicted air temperature under delivered HVAC power $u_z = G_z(T_{\text{sa},a} - T_{a,z}) + Q_{\text{coil},z}$ is affine in $u_z$:

$$
\hat{T}_{a,z,t+1} = T_{a,z,t} + g_{\text{eff},z}\bigl(u_z - \text{tie}_{\text{eff},z}\, T_{a,z,t} + \text{pull}_{\text{eff},z}\bigr). \tag{6}
$$

For each AHU $a \in \{1,\dots,K\}$, the dispatch tier evaluates a vectorized 360-point grid over feasible supply-air temperature, static pressure, and recirculation combinations—plus the discrete OFF mode—inverting Eq. (6) in closed form to compute exact zone damper airflows $G_z$, reheat coil loads $Q_{\text{coil},z}$, and residual comfort shortfalls $\text{miss}_z$. The chosen AHU action minimizes the one-step composite dispatch objective

$$
J_{\text{disp}}(a) = w_{\text{elec}}\bigl(P_{\text{fan},a} + P_{\text{chiller},a}\bigr) + \sum_{z \in \mathcal{G}_a} Q_{\text{coil},z} + w_{\text{comf}} \sum_{z \in \mathcal{G}_a} \text{miss}_z, \tag{7}
$$

where $w_{\text{elec}}$ weights electrical power relative to gas reheat and $w_{\text{comf}}$ enforces comfort compliance as a Lagrange multiplier during occupied periods.

### 4.2 Scale-Adaptive 2-State MAP-RLS, 2×2 Kalman Filter, and Joseph-Form Selective-Channel Fix

While $M_2$ exhibits low estimation variance in small zones, its fixed area scaling $g_{0,z} \propto A_z^{-1}$ and rigid virtual mass introduce systematic bias in large, high-capacitance zones where true envelope coupling and air-to-mass heat transfer deviate substantially from nominal priors [13]. To capture multi-timescale zone dynamics online, we introduce an adaptive two-state model ($M_3$) per zone with explicit air and thermal-mass states $(T_{a,z}^{(3)}, T_{m,z}^{(3)})$:

$$
T_{a,z,t+1}^{(3)} = T_{a,z,t}^{(3)} + \theta_{z}^\top x_{z,t}, \tag{8}
$$

$$
T_{m,z,t+1}^{(3)} = T_{m,z,t}^{(3)} + \alpha_m\bigl(T_{a,z,t}^{(3)} - T_{m,z,t}^{(3)}\bigr) + \alpha_{me}\bigl(T_{\text{oat},t} - T_{m,z,t}^{(3)}\bigr), \tag{9}
$$

with fixed slow-mass exchange constants $\alpha_m = 0.018$ and $\alpha_{me} = 0.0025$. The 5-dimensional regressor $x_{z,t} \in \mathbb{R}^5$ and physical prior $\theta_{0,z} \in \mathbb{R}^5$ are defined as

$$
\begin{aligned}
x_{z,t} &= \begin{bmatrix} u_{z,t}/1000 & T_{m,z,t}^{(3)} - T_{a,z,t}^{(3)} & T_{\text{oat},t} - T_{a,z,t}^{(3)} & 1 & f_{\text{mode},t} \end{bmatrix}^\top, \\
\theta_{0,z} &= \begin{bmatrix} 1000\,g_{0,z} & g_{0,z}\kappa_z & g_{0,z} U_{\text{env},z} & 0 & g_{0,z}\Delta L_{\text{mode},z} \end{bmatrix}^\top,
\end{aligned} \tag{10}
$$

where $f_{\text{mode},t} \in \{0,1\}$ is the scheduled occupancy mode indicator and $U_{\text{env},z}$ is the prior envelope conductance.

**Scale-Adaptive Regularization and $2\times 2$ Kalman State Estimation.** Because small zones experience lower thermal inertia and noisier innovations than large zones, uniform RLS priors either overfit small zones or adapt too slowly in large zones. We define a bounded area scale factor $s_z = \operatorname{clip}(A_z / 100,\, 0.25,\, 4.0)$ and scale the initial parameter covariance, MAP ridge strength, and nominal excitation threshold as

$$
P_{0,z} = \frac{P_{\text{base}}}{\sqrt{s_z}}, \qquad \rho_z = \rho_{\text{base}}\, s_z, \qquad \tau_{\text{exc},z} = 10^{-4}\, s_z. \tag{11}
$$

To estimate the unmeasured mass state $T_{m,z}^{(3)}$ alongside filtered air temperature from noisy sensor readings $T_{a,z,t}$, we run a $2\times 2$ linear Kalman filter [7] per zone with state $\hat{s}_{z,t} = [T_{a,z,t}^{(3)},\, T_{m,z,t}^{(3)}]^\top$, observation matrix $H = [1, 0]$, process noise $Q_{\text{kf}} = \operatorname{diag}(0.04^2, 0.06^2)$, measurement noise $R_{\text{kf}} = 0.03^2$, and local state Jacobian

$$
A_z = \begin{bmatrix} 1 - \theta_{z,1} - \theta_{z,2} & \theta_{z,1} \\ \alpha_m & 1 - \alpha_m - \alpha_{me} \end{bmatrix}. \tag{12}
$$

**Joseph-Form Selective-Channel MAP-RLS (L1-Fix).** A critical failure mode arises under standard scalar excitation gating ($x_{z,t}^\top P_z x_{z,t} > \tau_{\text{exc},z}$): because the intercept regressor satisfies $x_{z,3} \equiv 1$ and forgetting ($\lambda = 0.996$) maintains $P_{z,3,3} \in [0.13, 0.41]$, the scalar excitation score obeys $x_{z,t}^\top P_z x_{z,t} \ge 0.0087 \gg \max_z \tau_{\text{exc},z} = 4\times 10^{-4}$ at $100\%$ of steps—including idle nights with zero HVAC input ($u_{z,t} = 0$). As a result, standard MAP-RLS continuously applies ridge shrinkage to the HVAC gain $\theta_{z,0}$ every night (inducing a $14.4\text{ h}$ decay half-life on large zones), suffers exact daytime collinearity between $x_{z,3} = 1$ and $x_{z,4} = f_{\text{mode},t} = 1$, and leaks parameter drift into unexcited channels through nonzero off-diagonal covariances $P_{z,0,3} \neq 0$.

We eliminate all three pathologies via a *Joseph-Form Selective-Channel MAP-RLS* update. At each step, we construct a per-channel binary excitation mask $m_z \in \{0, 1\}^5$:

$$
m_{z,j} = \mathbb{I}(\lvert x_{z,j}\rvert > 0.05)\;\text{for } j \in \{0, 1, 2\}, \quad m_{z,3} = 1\;(\rho_{z,3} = 0), \quad m_{z,4} = \mathbb{I}(\Delta t_{\text{trans}} \le 6), \tag{13}
$$

where $m_{z,4}$ opens exclusively during a 6-step window following a scheduled occupancy mode transition, breaking daytime $x_3/x_4$ collinearity. Restricting the Kalman gain strictly to the active subspace $\tilde{x}_z = m_z \odot x_z$, we compute

$$
\tilde{p}_z = m_z \odot (P_z \tilde{x}_z), \qquad K_z = \frac{\tilde{p}_z}{1 + \tilde{x}_z^\top \tilde{p}_z}, \tag{14}
$$

$$
\theta_z^{+} = \theta_z + K_z\, e_{z,t}^{(3)} - (m_z \odot \rho_z) \odot \bigl(\theta_z + K_z\, e_{z,t}^{(3)} - \theta_{0,z}\bigr), \tag{15}
$$

$$
L_z = I - K_z \tilde{x}_z^\top, \qquad P_z^{\text{post}} = \tfrac{1}{2}\Bigl(\bigl(L_z P_z L_z^\top + K_z K_z^\top\bigr) + \bigl(L_z P_z L_z^\top + K_z K_z^\top\bigr)^\top\Bigr), \tag{16}
$$

followed by active-only capped diagonal forgetting:

$$
P_{z,jj}^{+} = \min\!\left(10,\; P_{z,jj}^{\text{post}} + m_{z,j}\,\frac{1-\lambda}{\lambda}\, P_{z,jj}^{\text{post}}\right), \qquad P_{z,ij}^{+} = P_{z,ij}^{\text{post}}\;\;(i \neq j). \tag{17}
$$

Equations (13)–(17) guarantee exact covariance symmetry and positive semidefiniteness at every step, and ensure bit-exact zero drift ($\Delta\theta_{z,j} \equiv 0$, $\Delta P_{z,jj} \equiv 0$) for every unexcited channel during idle periods.

### 4.3 Online Prequential BMA in the Physical Domain

Even with scale-adaptive regularization, small zones benefit from the low variance of $M_2$ while large high-capacitance zones benefit from the low bias of $M_3$. Rather than imposing a brittle area threshold, we continuously arbitrate between $M_2$ and $M_3$ per zone via causal online prequential Bayesian Model Averaging (BMA) [12]. Each model's one-step-ahead squared prediction error is tracked via an exponential moving average ($\beta = 0.04$):

$$
\text{MSE}_{m,z,t} = (1 - \beta)\,\text{MSE}_{m,z,t-1} + \beta\,\bigl(e_{z,t}^{(m)}\bigr)^2, \qquad m \in \{2, 3\}. \tag{18}
$$

Using a scale-invariant log-ratio Hedge update with inverse temperature $T_{\text{bma}} = 2.0$, we form smoothed posterior model weights bounded in $[0.05, 0.95]$:

$$
w_{3,z,t}^{\text{raw}} = \sigma\!\left(T_{\text{bma}}\,\log\frac{\text{MSE}_{2,z,t} + \varepsilon}{\text{MSE}_{3,z,t} + \varepsilon}\right), \qquad w_{3,z,t} = \operatorname{clip}\!\bigl((1 - \gamma)\, w_{3,z,t-1} + \gamma\, w_{3,z,t}^{\text{raw}},\; 0.05,\; 0.95\bigr), \tag{19}
$$

with $w_{2,z,t} = 1 - w_{3,z,t}$ and $\sigma(\cdot)$ the logistic sigmoid.

**Conductance-Weighted Blending in the Physical Domain.** A subtle algebraic pitfall arises when converting $(M_2, M_3)$ into effective parameters $(g_{\text{eff},z}, \text{tie}_{\text{eff},z}, \text{pull}_{\text{eff},z})$ for the closed-form dispatcher in Eq. (6). Under model $m \in \{2, 3\}$, the predicted temperature change is $g_{m,z}(u_z - \text{tie}_{m,z} T_{a,z} + \text{pull}_{m,z})$. Naively averaging $g$ and $\text{tie}$ linearly yields

$$
\bigl(w_2 g_2 + w_3 g_3\bigr)\bigl(w_2 \text{tie}_2 + w_3 \text{tie}_3\bigr) = w_2^2 g_2\text{tie}_2 + w_3^2 g_3\text{tie}_3 + w_3(1 - w_3)\bigl(g_2\text{tie}_3 + g_3\text{tie}_2\bigr), \tag{20}
$$

introducing a systematic cross-term bias whenever $g_2 \neq g_3$ and $\text{tie}_2 \neq \text{tie}_3$. To make the BMA prediction exact in temperature space, we blend in the physical conductance domain:

$$
\begin{aligned}
g_{\text{eff},z} &= w_{2,z} g_{2,z} + w_{3,z} g_{3,z}, \\
\text{tie}_{\text{eff},z} &= \frac{w_{2,z} g_{2,z}\text{tie}_{2,z} + w_{3,z} g_{3,z}\text{tie}_{3,z}}{g_{\text{eff},z}}, \qquad \text{pull}_{\text{eff},z} = \frac{w_{2,z} g_{2,z}\text{pull}_{2,z} + w_{3,z} g_{3,z}\text{pull}_{3,z}}{g_{\text{eff},z}},
\end{aligned} \tag{21}
$$

which preserves the exact convex combination of one-step temperature predictions $\hat{T}_{a,z}^{\text{BMA}} = w_{2,z}\hat{T}_{a,z}^{(2)} + w_{3,z}\hat{T}_{a,z}^{(3)}$ for every candidate control action $u_z$.

### 4.4 State-Absorption and the Decoupled Dual-Observer

**The State-Absorption (Innovation-Masking) Pathology.** When a building-wide occupant count drop $\Delta N_t < 0$ is observed (after the 2-step lag), the *StrictSense* occupancy detector (attributed to the `nmindui` backbone) identifies which zone lost an occupant by searching for the corresponding $-70\text{ W}$ thermal innovation across zones: after removing the per-AHU common-mode median residual and normalizing by each zone's robust median absolute deviation (MAD) scale $\hat{\sigma}_z$, a zone is credited as departed only if its departure SNR exceeds $8$ and beats the runner-up zone by a $3\times$ margin.

Crucially, we discover that feeding innovations from an adaptive observer ($M_3$, $\text{BMA}(M_2, M_3)$, or aggressive fast-disturbance constants) directly into *StrictSense* triggers **state-absorption (innovation masking)**—a domain-specific instance of adaptive fault-masking [6]. Because the $2\times 2$ Kalman mass state $T_{m,z}^{(3)}$ and intercept $\theta_{z,3}$ rapidly track persistent heat-balance shifts, they absorb part of the $-70\text{ W}$ departure step into the internal state rather than exposing it in the innovation $e_{z,t}$. This attenuation collapses departure SNR below threshold and inflates false-release rates—a catastrophic failure under the asymmetric reward, where a single false release on an occupied zone costs $15$–$20\times$ more than the energy saved by a true release.

**Decoupled Dual-Observer Architecture.** We resolve this tension structurally by decoupling control estimation from latent occupancy sensing (Figure 2). The control branch uses $\text{BMA}(M_2, M_3)$ for minimum-RMSE thermal prediction, while a parallel *canonical shadow $M_2$ observer* ($\mathcal{O}_{\text{shadow}}$)—using fixed rigid nominal dynamics with zero fast-state adaptation—runs exclusively to supply clean, high-SNR innovations to *StrictSense*. Because $\mathcal{O}_{\text{shadow}}$ is completely isolated from $M_3$ and from any tuned regime constants, it preserves $99.8\%$–$100\%$ departure precision across seeds at $< 0.05\text{ ms/step}$ overhead.

```mermaid
flowchart TD
    subgraph PanelA["(a) Coupled Single-Observer (State-Absorption Pathology)"]
        direction LR
        OBS1["Telemetry: Ta,t, ut, ΔNt"]
        ADAPT1["Adaptive M3 / BMA: Fast Tm(3) and intercept θ3"]
        SS1["StrictSense Detector: Absorbed 70 W step ⇒ low SNR"]
        OUT1["Missed / False Release: 15–20× comfort penalty"]

        OBS1 --> ADAPT1
        ADAPT1 -->|"Masked e_t"| SS1
        SS1 --> OUT1
    end

    subgraph PanelB["(b) Proposed Decoupled Dual-Observer (Zero State-Absorption)"]
        direction LR
        OBS2["Telemetry: Ta,t, ut, ΔNt"]
        BMA2["Control Branch: BMA(M2, M3) (Joseph RLS + 2×2 KF)"]
        DISP2["ACI + Closed-Form Dispatch: -20.5% RMSE (-33.3% large)"]
        SH2["Shadow Sensing Branch: Rigid canonical M2 (O_shadow)"]
        SS2["StrictSense + Binomial Holiday: High SNR > 8, 99.8–100% precision"]
        ACT2["Safe Hybrid Action: 5.0 K cliff-bounded"]

        OBS2 --> BMA2
        OBS2 --> SH2
        BMA2 -->|"(g_eff, tie_eff, pull_eff)"| DISP2
        SH2 -->|"Clean 70 W innovations"| SS2
        DISP2 --> ACT2
        SS2 --> ACT2
    end

    classDef neutral fill:#f9fafb,stroke:#4b5563,color:#111827
    classDef bad fill:#fef2f2,stroke:#dc2626,color:#991b1b
    classDef ctrl fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef sens fill:#fff7ed,stroke:#ea580c,color:#9a3412
    classDef good fill:#f0fdfa,stroke:#0d9488,color:#134e4a
    class OBS1,OBS2 neutral
    class ADAPT1,SS1,OUT1 bad
    class BMA2 ctrl
    class SH2,SS2 sens
    class DISP2,ACT2 good
```

**Figure 2:** Signal flow of the *Decoupled Dual-Observer*. **(a)** Coupling departure sensing to an adaptive thermal observer masks the $70\text{ W}$ occupant-departure signature inside fast thermal-mass and intercept updates. **(b)** Isolating *StrictSense* onto a rigid canonical shadow $M_2$ observer ($\mathcal{O}_{\text{shadow}}$) preserves high departure SNR and $99.8\%$–$100\%$ precision while the control branch enjoys full $\text{BMA}(M_2, M_3)$ accuracy.

**Binomial Sequential Holiday Confirmation and Cliff-Bounded Release.** To detect unannounced holidays (scheduled-occupied weekdays with $N_t = 0$) rapidly without false positives on sparse arrival mornings, we model each expected occupant's arrival within the first 3 hours (36 steps) via a geometric survival probability $35/36$ per step. Requiring the false-alarm probability $(35/36)^{k N_{\text{est}}} \le 10^{-3}$ yields an exact building-scale-adaptive confirmation horizon:

$$
k_{\text{holiday}} = \operatorname{clip}\!\left(\left\lceil \frac{\ln(10^{-3})}{N_{\text{est}} \ln(35/36)} \right\rceil,\; 6,\; 36\right), \qquad N_{\text{est}} = \max\!\bigl(0.7\, V,\; \operatorname{round}(N_{\text{peak}})\bigr), \tag{22}
$$

where $N_{\text{peak}}$ is the running historical peak occupancy. Furthermore, whenever a zone is released as departed, we bound its downward setback to $\Delta T_{\text{rel}} \le 5.0\text{ K}$, aligning exactly with the linear-to-quadratic cliff in Eq. (3) so any rare residual misattribution cannot trigger the quadratic penalty regime.

### 4.5 Online Adaptive Conformal Margins and Attributed Physics Hygiene

**Scope-Gated Online Adaptive Conformal Inference (ACI).** Heuristic Gaussian comfort buffers ($0.06 + 2.5\hat{\sigma}$) under-cover heavy-tailed residuals during cold snaps and over-buffer well-identified zones. We replace them with distribution-free, asymmetric online ACI quantiles $(q_z^{\text{lo}}, q_z^{\text{hi}})$ [5] targeting miscoverage $\alpha_q = 0.04$ with step size $\eta_q = 0.015\text{ K}$:

$$
q_{z,t+1}^{\text{lo}} = \operatorname{clip}\!\Bigl(q_{z,t}^{\text{lo}} + \eta_q\bigl(\mathbb{I}(s_{z,t}^{\text{lo}} > q_{z,t}^{\text{lo}}) - \alpha_q\bigr),\; 0.0,\; 0.50\Bigr), \qquad s_{z,t}^{\text{lo}} = \max\!\bigl(0,\, -e_{z,t}^{\text{BMA}}\bigr), \tag{23}
$$

$$
q_{z,t+1}^{\text{hi}} = \operatorname{clip}\!\Bigl(q_{z,t}^{\text{hi}} + \eta_q\bigl(\mathbb{I}(s_{z,t}^{\text{hi}} > q_{z,t}^{\text{hi}}) - \alpha_q\bigr),\; 0.0,\; 0.50\Bigr), \qquad s_{z,t}^{\text{hi}} = \max\!\bigl(0,\, e_{z,t}^{\text{BMA}}\bigr). \tag{24}
$$

Crucially, updates Eqs. (23)–(24) are *scope-gated* via a 1-step-delayed eligibility queue so that quantiles update strictly on occupied, non-holiday, non-released comfort steps; excluding unoccupied morning preheat transients prevents large recovery residuals from inflating daytime comfort margins.

**BMA Total Variance and Directional $70\text{ W}$ Stiffness Buffer.** We fuse the ACI quantile with the Law-of-Total-Variance BMA predictive standard deviation and an exact physical $70\text{ W}$ occupancy-step buffer:

$$
\sigma_{\text{BMA},z} = \sqrt{w_{2,z}\,\text{MSE}_{2,z} + w_{3,z}\,\text{MSE}_{3,z} + w_{2,z} w_{3,z}\bigl(\hat{T}_{a,z}^{(2)} - \hat{T}_{a,z}^{(3)}\bigr)^2}, \tag{25}
$$

$$
\Delta T_{\text{occ},z} = \frac{70}{1/g_{\text{eff},z} + \text{tie}_{\text{eff},z} + G_{\text{last},z}}, \tag{26}
$$

$$
m_{z,\text{lo}} = \operatorname{clip}\!\bigl(\max(q_z^{\text{lo}}, \sigma_{\text{BMA},z}) + \kappa_{\text{lo}}(t)\,\Delta T_{\text{occ},z},\; 0.02,\; 0.50\bigr), \tag{27}
$$

and symmetrically for $m_{z,\text{hi}}$ using $(q_z^{\text{hi}}, \kappa_{\text{hi}}(t))$, where $(\kappa_{\text{lo}}, \kappa_{\text{hi}}) = (0.25, 0.50)$ in the morning (anticipating occupant arrivals adding $+70\text{ W}$) and $(0.50, 0.25)$ in the afternoon (anticipating departures removing $-70\text{ W}$).

**Attributed Physics Hygiene (H1–H3).** In our ablations (Section 6), we strictly separate three domain-specific physics-hygiene refinements from our core algorithmic contribution: **(H1) Matched electricity weight** ($w_{\text{elec}} = 2.20$, aligning Eq. (7) with the simulator's marginal electricity-to-gas ratio, attributed to the public V10 fork's energy-weight calibration); **(H2) Terminal-step trim**, disabling active conditioning on the final 5-minute occupied step (18:55) whose thermal effect lands on the unoccupied 19:00 step (1-action lag); and **(H3) Guarded per-zone night free-cooling flush**, opening dampers to $1.0$ only on warm zones ($T_{a,z} > T_{\text{comf,lo}} + 1.0\text{ K}$) prior to occupied cooling days when outdoor air provides $>3.22\text{ K}$ free-cooling potential and recording exact delivered conductance into the identification state.

Algorithm 1 summarizes the complete per-step control loop, which executes in $\approx 5.3\text{ ms/step}$ on CPU across up to $V = 146$ zones.

```text
Algorithm 1: Scale-Adaptive Decoupled Dual-Observer Control (Per-Step Loop)
---------------------------------------------------------------------------
Require: Telemetry o_t (T_{a,t}, T_{oat,t}, N_t, schedule),
         previous applied (G_{t-1}, Q_{t-1}), eligibility flag E_{t-1}
Ensure:  Hybrid action a_t = (a_t^disc, a_t^cont)

 1: Compute 1-step innovations e_t^(2), e_t^(3), e_t^BMA and shadow
    innovation e_t^shadow from O_shadow
 2: Update rigid M_2 EMA state (Eq. (5)) and shadow observer O_shadow
    independently
 3: Build per-channel mask m_z (Eq. (13)) and update M_3 via Joseph
    Selective-Channel MAP-RLS (Eqs. (14)–(17))
 4: Run 2×2 Kalman predict/update for (T_{a,z}^(3), T_{m,z}^(3)) using
    Jacobian (Eq. (12))
 5: Update prequential MSE_{2,z}, MSE_{3,z} (Eq. (18)) and BMA weights
    w_{3,z} ∈ [0.05, 0.95] (Eq. (19))
 6: Blend (g_{eff,z}, tie_{eff,z}, pull_{eff,z}) in the physical
    conductance domain (Eq. (21))
 7: if eligibility queue E_{t-1,z} = 1 then   // Occupied, non-holiday, non-released comfort step
 8:     Update asymmetric ACI quantiles (q_z^lo, q_z^hi) via Eqs. (23)–(24)
 9: end if
10: Update Binomial holiday confirmation (Eq. (22)) and StrictSense release
    mask strictly from e_t^shadow
11: Compute σ_{BMA,z} (Eq. (25)), ΔT_{occ,z} (Eq. (26)), and directional
    margins (m_{z,lo}, m_{z,hi}) (Eq. (27))
12: Set per-zone target bands [T_{z,lo}, T_{z,hi}] with 5.0 K cliff-bounded
    release and hygiene guards (H1–H3)
13: for each AHU a ∈ {1, ..., K} do
14:     Solve 360-point closed-form grid + OFF minimizing J_disp(a) (Eq. (7))
        to obtain a_t
15: end for
16: Enqueue current comfort eligibility E_t and cache applied (G_t, Q_t)
    for step t + 1
```

## 5. Experimental Setup

Evaluating zero-shot building controllers requires guarding against two pervasive failure modes in building-control benchmarks: (i) overfitting to a small development set of fixed building geometries, and (ii) mistaking discrete thermostat-switching jitter for genuine control improvement. We therefore adopt a *two-legged evaluation protocol* paired with an explicit switching noise floor and multi-seed occupancy verification.

**Two-Legged Evaluation Protocol.** **Leg 1 (Public Leaderboard Calibration)** evaluates controllers on unseen hidden buildings and weather sequences hosted by the competition benchmark. Across six real Round 2 checkpoints spanning classical PID, evolutionary tuning, adaptive MPC, and our online methods, local evaluation on the 6-climate development suite achieves perfect rank alignment with the Public Leaderboard (**Spearman $\rho = 1.0000$**; Table 3). **Leg 2 (Controlled Multi-Building OOD Suite, OOD-12)** evaluates zero-shot generalization on 12 procedurally generated unseen buildings (22–64 thermal zones, 4–7 air-handling units; two buildings per climate across Fairbanks, Minneapolis, Denver, Atlanta, Phoenix, and Singapore) over 30-day episodes, without any per-building offline tuning. We further stress-test thermal-inertia edge cases on an *adversarial large-zone Arctic building* (7th scenario) and validate occupancy-detection robustness across three independent random seeds (seeds 17321, 2026, and 99991).

**Switching Noise Floor ($A_0$) and Statistical Rigor.** Because HVAC deadbands and discrete stage transitions create discontinuous trajectory sensitivity, we calibrate a *switching noise floor* ($A_0$) by injecting a physically negligible $+0.01\text{ Pa}$ static-pressure perturbation into the baseline controller on OOD-12. This perturbation shifts aggregate score by $\Delta\text{Score} = +0.10\%$ with cross-building standard deviation $\sigma_{A0} = 0.3250\%$ and paired bootstrap 95% CI $[-0.15\%, +0.23\%]$: on 10/12 buildings the shift is $\le 0.013\%$, while two switch-sensitive buildings exhibit $-0.59\%$ and $+0.91\%$ excursions. Accordingly, for every candidate controller we report: aggregate relative score change ($\Delta\text{Score}$, lower is better), Win/Tie/Loss (W/T/L) counts, paired bootstrap 95% confidence intervals, exact two-sided Sign Test $p_{\text{sign}}$, noise-normalized effect size $\lvert z \rvert_{A0} = \lvert \Delta\text{Score} \rvert / \sigma_{A0}$, Comfort/Energy/Carbon loss decomposition ($\Delta\text{Comf}$, $\Delta\text{Ener}$, $\Delta\text{Carb}$), 1-step temperature forecast RMSE (K), ground-truth occupancy precision ($\text{gtP}$) and recall ($\text{gtR}$), disturbance-residual SNR, and mean wall-clock CPU latency ($\text{ms/step}$).

**Fair-Comparison Discipline.** Throughout our experiments, we strictly distinguish fair evaluations against the occupancy-enabled `nmindui` baseline (Public LB $0.00953$, 6-climate development suite $0.015545$, OOD-12 $0.02620$) from earlier no-occupancy baseline runs ($0.015597$ on the 6-climate suite), preventing spurious attribution of occupancy-sensing gains to thermal-modeling changes.

**Table 3.** Two-legged evaluation protocol and 6-point Local-vs.-Public-LB rank calibration. Across six real Round 2 checkpoints calibrated on the 6-climate development suite, local scores exhibit perfect monotonic agreement with unseen Public Leaderboard buildings (Spearman $\rho = 1.0000$). Lower loss is better.

| Controller Checkpoint | 6-Climate Dev. Loss | Public LB Loss | Evaluation Role |
| :--- | :---: | :---: | :--- |
| PID Water (baseline) | 0.11658 | 0.07414 | Calibrated anchor |
| Evolutionary Baseline (V16 ES) | 0.01591 | 0.00998 | Calibrated anchor |
| Rule-Based MPC (v6) | 0.01585 | 0.00994 | Calibrated anchor |
| Adaptive MPC (V27a) | 0.01564 | 0.00975 | Calibrated anchor |
| `nmindui` (base, occ. active) | 0.015545 | 0.00953 | Fair Round 2 baseline |
| **BMA + Dual-Observer (ours)** | 0.015529 | 0.00953 | Calibrated online adaptation |
| CMA-ES (23-const, offline) | 0.015432 | 0.00946 | Calibrated offline oracle |
| Residual PPO (RL) | — | 0.01109 | Public LB reference only |
| Soft-Occupancy MPC (V25) | — | 0.01036 | Public LB reference only |
| Hybrid MPC (H2) | — | 0.00983 | Public LB reference only |

## 6. Main Results and Ablation Studies

### 6.1 Main Benchmark: Offline Calibration vs. Online Adaptation on OOD-12

Table 4 presents our primary out-of-distribution benchmark across the 12 unseen OOD-12 buildings. The results expose a stark generalization reversal between offline hyperparameter optimization and online physics-informed adaptation.

**Offline CMA-ES Overfits; Online BMA + Dual-Observer Ranks #1 OOD.** Although offline 23-constant CMA-ES achieves the lowest loss on the in-distribution 6-climate suite ($-0.72\%$) and Public LB ($0.00946$, $-0.73\%$), it **collapses out-of-distribution on OOD-12** to $+0.49\%$ aggregate regression (7W/0T/5L, 95% CI $[-1.63\%, +1.45\%]$), suffering a worst-building blowup of $+5.42\%$ driven by a $+2.64\%$ comfort-loss spike despite reducing energy ($-0.61\%$) and carbon ($-1.54\%$). In contrast, our zero-shot **BMA + Dual-Observer** ranks #1 overall on OOD-12 with $-0.77\%$ aggregate loss reduction ($0.02600$ vs. $0.02620$, 9W/0T/3L, $\lvert z \rvert_{A0} = 2.36$), improving comfort by $-0.94\%$ at negligible energy ($+0.14\%$) and carbon ($+0.04\%$) cost while running faster than the baseline ($3.73$ vs. $4.52\text{ ms/step}$). Moreover, wrapping our online BMA and shadow $M_2$ observer around the overfitted CMA-ES policy **statistically significantly repairs its OOD failure**, reducing loss by $-0.84\%$ relative to CMA-ES ($0.02611$ vs. $0.02633$, 10W/0T/2L, 95% CI $[-1.49\%, -0.22\%]$, $p_{\text{sign}} = 0.0386$, $\lvert z \rvert_{A0} = 2.58$), cutting CMA-ES comfort loss by $-1.04\%$, and achieving $100.0\%$ occupancy precision ($\text{SNR} = 9.07$).

**Honest Nuance on Online BMA vs. Static Hybridization.** Table 4 also reveals an important scientific nuance: *Static 50/50* blending ($-0.65\%$, 8W/0T/4L, 95% CI $[-1.52\%, -0.01\%]$, $\lvert z \rvert_{A0} = 2.00$) captures most of the closed-loop total-loss benefit of 2-state hybridization, lying within the $A_0$ switching noise floor of Online BMA's $-0.77\%$ ($\lvert z \rvert_{A0} = 0.36$ between the two). Nevertheless, Online BMA provides three concrete advantages over static blending: (i) strictly lower 1-step temperature forecast RMSE ($0.0233\text{ K}$ vs. $0.0252\text{ K}$, $-7.5\%$; $-20.5\%$ vs. $M_2$ globally and $-33.3\%$ on large zones), (ii) higher ground-truth occupancy precision ($99.9\%$ vs. $99.5\%$) with lower CPU latency ($3.73$ vs. $5.55\text{ ms/step}$), and (iii) more than $2\times$ the closed-loop total-loss reduction of static geometric scale priors ($-0.35\%$, where $w_3$ stays miscalibrated at $0.35/0.21$ for small/large zones versus Online BMA's adaptive $0.37/0.39$).

**Table 4.** Main zero-shot generalization results on OOD-12 ($n = 12$ unseen buildings, 30-day episodes). Deltas are relative to `nmindui` ($0.02620$) unless noted. Best OOD-12 score in **bold**. Online BMA + Dual-Observer ranks #1 OOD and statistically significantly repairs offline CMA-ES ($p_{\text{sign}} = 0.0386$).

| Method | Score | $\Delta\text{Score}$ | W/T/L | 95% CI (%) | $\lvert z \rvert_{A0}$ | $\Delta\text{Comf}/\text{Ener}/\text{Carb}$ (%) | ms/step | RMSE (K) | gtP / SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nmindui` (base) | 0.02620 | +0.00% | — | — | 0.00 | 0.00 / 0.00 / 0.00 | 4.52 | 0.0293 | 99.6% / 8.26 |
| $A_0$ ($+0.01\text{ Pa}$ noise) | 0.02622 | +0.10% | — | [-0.15, +0.23] | 0.29 | worst +0.91% | — | — | — |
| **BMA + Dual-Observer** | **0.02600** | **-0.77%** | 9/0/3 | [-1.73, +0.07] | 2.36 | -0.94 / +0.14 / +0.04 | 3.73 | **0.0233** | 99.9% / 8.64 |
| Static 50/50 Blend | 0.02603 | -0.65% | 8/0/4 | [-1.52, -0.01] | 2.00 | — | 5.55 | 0.0252 | 99.5% / — |
| Static Scale-Prior | 0.02611 | -0.35% | 9/1/2† | [-0.83, -0.07] | 1.09 | — | — | 0.0289 | — |
| CMA-ES (23-const) | 0.02633 | +0.49% | 7/0/5 | [-1.63, +1.45] | 1.51 | +2.64 / -0.61 / -1.54 | **2.75** | — | — |
| CMA-ES + BMA + Shadow $M_2$ | 0.02611 | -0.35% | — | — | — | — | 5.17 | — | **100.0%** / **9.07** |
| *↳ vs. CMA-ES (23-const)* | — | *-0.84%* | *10/0/2* | *[-1.49, -0.22]* | *2.58* | *$\Delta\text{Comf}$ -1.04%* | — | *($p = 0.0386$)* | — |

*† Strict sign count for Static Scale-Prior is 10W/0T/2L ($p_{\text{sign}} = 0.0386$). Worst-building excursion for CMA-ES is $+5.42\%$.*

### 6.2 Bias-Variance Ladder and Regularization Sensitivity

To isolate how model complexity, regularization, and online weighting govern the bias-variance trade-off across zone geometries, Table 5 reports the full ablation ladder on the 6-climate development suite (vs. `nmindui` $0.015545$).

Pure 2-state identification ($M_3$ raw) improves in-distribution 6-climate loss by $-0.34\%$, but suffers a severe variance blowup on the adversarial large-zone Arctic building ($+0.64\%$ loss regression, 1-step RMSE surging to $0.0806\text{ K}$ vs. $0.0339\text{ K}$). Regularizing recursive least squares via ridge penalty $\lambda = 0.0003$ in BMA v2 achieves the best online balance on the 6-climate suite ($-0.43\%$, 5W/0T/1L, 95% CI $[-0.52\%, -0.08\%]$, RMSE $0.0234\text{ K}$, $100.0\%$ occupancy precision), outperforming both stronger regularization ($\lambda = 0.0010$: $-0.10\%$; $\lambda = 0.0030$: $-0.21\%$), naive unregularized blending (BMA v1: $-0.30\%$), adaptive $M_3$ alone ($-0.33\%$), and static switching heuristics (Static 50/50: $-0.25\%$; Static Scale-Prior: $-0.27\%$; Hard Size-Switch: $-0.23\%$).

Figure 3(a) confirms the underlying physical mechanism on OOD-12: on small zones, the parsimonious 1-state model $M_2$ ($0.0395\text{ K}$) beats the higher-variance 2-state model $M_3$ ($0.0482\text{ K}$); on large high-inertia zones, $M_3$ ($0.0156\text{ K}$) beats $M_2$ ($0.0183\text{ K}$); and Online BMA strictly dominates both across every tertile ($0.0337\text{ K}$ small, $0.0122\text{ K}$ large, $0.0233\text{ K}$ global—a $-20.5\%$ global reduction and $-33.3\%$ large-zone reduction relative to $M_2$).

**Table 5.** Bias-variance and regularization ablation ladder on the 6-climate development suite (relative to `nmindui` $0.015545$). Note that $M_3$ raw improves in-distribution loss ($-0.34\%$) but suffers a $+0.64\%$ variance blowup on the adversarial large-zone Arctic building (RMSE $0.0806$ vs. $0.0339\text{ K}$).

| Controller / Ablation Variant | $\Delta\text{Score}$ | W/T/L | Key Diagnostic / Notes |
| :--- | :---: | :---: | :--- |
| `nmindui` (base, $0.015545$) | +0.00% | — | 1-state $M_2$ baseline |
| CMA-ES (23-const, offline) | -0.72% | — | In-dist. best ($0.015432$); collapses OOD ($+0.49\%$) |
| BMA v1 (naive blend) | -0.30% | — | Unregularized baseline blend |
| BMA v2 (ridge $\lambda = 0.0010$) | -0.10% | — | Over-damped online adaptation |
| **BMA v2 (ridge $\lambda = 0.0003$)** | **-0.43%** | **5/0/1** | 95% CI $[-0.52, -0.08]$, RMSE $0.0234\text{ K}$, gtP $100.0\%$ |
| BMA v2 (ridge $\lambda = 0.0030$) | -0.21% | — | Excess ridge shrinkage |
| $M_3$ raw (2-state only) | -0.34% | — | Arctic large-zone blowup ($+0.64\%$, RMSE $0.0806\text{ K}$) |
| $M_3$ adapt (regularized 2-state) | -0.33% | — | Stabilized 2-state, no $M_2$ hedging |
| Static 50/50 Blend | -0.25% | — | Fixed equal weighting |
| Static Scale-Prior | -0.27% | — | Fixed geometry-based weighting |
| Hard Size-Switch | -0.23% | — | Discontinuous zone-area threshold |

**Figure 3(a). OOD-12 1-Step Forecast RMSE (K) by Zone-Size Tertile.**

| Zone-Size Tertile | $M_2$ (1-state) RMSE (K) | $M_3$ (2-state) RMSE (K) | BMA Eff. RMSE (K) | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| Small Zones | 0.0395 | 0.0482 | **0.0337** | $M_2$ beats $M_3$; BMA strictly dominates both |
| Large Zones | 0.0183 | 0.0156 | **0.0122** | $M_3$ beats $M_2$; BMA achieves $-33.3\%$ vs. $M_2$ |
| Global (All Zones) | 0.0293 | 0.0323 | **0.0233** | BMA achieves $-20.5\%$ global reduction vs. $M_2$ |

**Figure 3(b). State-Absorption Occupancy Disturbance SNR & OOD Precision.**

```mermaid
xychart-beta
    title "Figure 3(b): Occupancy Disturbance SNR by Observer Architecture"
    x-axis ["Cpl-M3", "Cpl-BMA", "Base-M2", "Dual-Obs", "Fast-M2"]
    y-axis "Occupancy Disturbance SNR" 0 --> 21
    bar [6.60, 10.89, 14.24, 16.04, 17.66]
```

| Observer Architecture | Occupancy Disturbance SNR | SNR vs. Base-$M_2$ | OOD Ground-Truth Precision (`gtP`) |
| :--- | :---: | :---: | :---: |
| `Cpl-M3` (Coupled 2-state Kalman) | 6.60 | $-54\%$ | Severe state absorption |
| `Cpl-BMA` (Coupled BMA) | 10.89 | $-32\%$ | 80.35% (19.65% false releases) |
| `Base-M2` (Canonical 1-state $M_2$) | 14.24 | Reference | 100.0% (in-dist. reference) |
| **`Dual-Obs` (Decoupled BMA → Shadow $M_2$)** | **16.04** | Restored | **99.7%–100%** (0 OOD false releases) |
| `Fast-M2` (Fast-Disturbance $M_2$, gain $0.847$) | 17.66 | High-recall regime | 100.0% |

*Figure 3 Caption:* Physical and observability diagnostics. (a) On OOD-12, $M_2$ outperforms $M_3$ on small zones while $M_3$ outperforms $M_2$ on large zones; Online BMA strictly dominates both ($-20.5\%$ global, $-33.3\%$ large zones). (b) Coupling occupancy detection to a 2-state Kalman/BMA observer absorbs internal heat gains into hidden states (SNR $-54\%$ for $M_3$, $-32\%$ for coupled BMA, collapsing OOD precision to $80.35\%$); decoupling via our Shadow $M_2$ Dual-Observer restores $\text{SNR} = 16.04$ and 99.7%–100% precision.

### 6.3 Multi-Seed Occupancy Verification and State-Absorption Matrix

Table 6 validates our *State-Absorption Theorem* via a 6-arm multi-seed coupling matrix (3 climates $\times$ 3 occupancy seeds $= 9$ runs per arm) alongside a 3-seed unseen OOD Minneapolis building audit.

When the occupancy detector reads innovations from a 2-state Kalman filter (Coupled $M_3 \to M_3$), the hidden thermal-mass state absorbs occupant heat gains, slashing disturbance SNR by $-54\%$ ($6.60$ vs. $14.24$) and recall from $26.7\%$ to $11.2\%$, causing a statistically significant closed-loop regression on every single run ($+0.28\%$, 0W/0T/9L, $p_{\text{sign}} = 0.0039$). Routing BMA control to an $M_3$ detector ($\text{BMA} \to M_3$) exhibits the same collapse ($+0.11\%$, 1W/1T/7L, $\text{SNR} = 6.56$). Even *Coupled* $\text{BMA} \to \text{BMA}$ suffers $-32\%$ SNR attenuation ($10.89$); while this appears benign in-distribution ($-0.00\%$), on the unseen OOD Minneapolis building (3 seeds) its occupancy precision collapses to **$80.35\%$ ($19.65\%$ false-release rate)**. Decoupling control from detection via our proposed **Decoupled $\text{BMA} \to M_2$ Dual-Observer** restores $\text{SNR} = 16.04$, $99.7\%$ precision, and $26.2\%$ recall in-distribution, and achieves **zero false releases** on the unseen OOD Minneapolis building ($-0.16\%$ total loss, $-0.17\%$ comfort loss). Furthermore, increasing the $M_2$ disturbance-tracking gain to $0.847$ (Fast-Disturbance $M_2$) pushes $\text{SNR}$ to $17.66$ and recall to $41.6\%$ at $100.0\%$ precision ($-1.08\%$ loss).

Collectively, our experiments trace a clear **four-tier occupancy observability hierarchy**:
1. *Passive PI residual detection* fails near random chance ($\text{AUC} =$ 0.48–0.59, top-1 accuracy 3.1%–3.4%);
2. *Soft probabilistic occupancy* (V25, $94\%$ precision) incurs severe closed-loop penalties ($+3.31\%$ local regression, Public LB $0.01036$) because even $6\%$ false-release rates trigger quadratic comfort cliffs;
3. *Coupled Kalman/BMA observers* attenuate SNR by 32%–54% and drop to $80.35\%$ precision OOD; and
4. *Decoupled Dual-Observer* maintains 99.7%–100.0% precision with zero OOD false releases.

**Table 6.** Six-arm multi-seed coupling matrix (3 climates $\times$ 3 seeds $= 9$ runs/arm, relative to Coupled $M_2 \to M_2$ base $0.01738$) and 3-seed unseen OOD Minneapolis audit. Decoupling thermal control (BMA) from occupancy detection (Shadow $M_2$) eliminates state-absorption SNR loss and OOD false releases.

| Control $\to$ Detector Arm | $\Delta\text{Score}$ | W/T/L ($p_{\text{sign}}$) | gtP | gtR | SNR | Unseen OOD (3-Seed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Coupled $M_2 \to M_2$ (base) | +0.00% | — | 100.0% | 26.7% | 14.24 | Reference |
| Coupled $M_3 \to M_3$ (Kalman) | +0.28% | 0/0/9 (0.0039) | — | 11.2% | 6.60 (-54%) | Severe absorption |
| $\text{BMA} \to M_3$ (Kalman) | +0.11% | 1/1/7 | — | 11.3% | 6.56 | Severe absorption |
| Coupled $\text{BMA} \to \text{BMA}$ | -0.00% | — | — | 22.0% | 10.89 (-32%) | **gtP 80.35% (19.65% FP)** |
| **Decoupled $\text{BMA} \to M_2$ (ours)** | — | — | **99.7%** | 26.2% | **16.04** | **0 FP (-0.16%, $\Delta\text{Comf}$ -0.17%)** |
| Fast-Disturbance $M_2$ ($0.847$) | -1.08% | — | 100.0% | 41.6% | 17.66 | High-recall regime |

### 6.4 Selective-Channel Identification, Conformal Margins, and Dual-Track Freeze-Floor Audit

Building on our BMA + Dual-Observer foundation (Phase A + Selective-Channel Fix: $0.015455$, $-0.58\%$ vs. `nmindui`, 5W/0T/1L, $5.59\text{ ms/step}$), Table 7 evaluates each candidate module independently before assembling the combined *Full Clean Stack* on the 6-climate development suite and the 7-scenario suite (including the adversarial large-zone Arctic building).

**Strict Module Gating and Nearly 100% Additivity.** Four modules pass our strict zero-regression and statistical-significance gates:
(i) **Adaptive Conformal Inference (ACI) + BMA Variance + 70 W Directional Margin** achieves $-0.495\%$ vs. Phase A (6W/0T/0L, $p_{\text{sign}} = 0.03125$, 95% CI $[-1.08\%, -0.42\%]$; $-1.074\%$ vs. `nmindui`, 6W/0T/0L, $100.0\%$ precision);
(ii) **Binomial Holiday Gate + 5 K Setback Knee** yields $-0.151\%$ (4W/2T/0L, 0 losses, $99.98\%$ precision);
(iii) **Objective Hygiene** ($w_e = 2.20$, 18:55 end-of-day trim) yields $-0.182\%$ (6W/0T/0L, $p_{\text{sign}} = 0.03125$); and
(iv) **Guarded Night Flush** yields $-0.197\%$ (3W/3T/0L: Atlanta $-2.96\%$, Singapore $-0.95\%$, and exactly $0.00\%$ perturbation across all heating climates).
Two candidates are pruned: *Exogenous Heat Lag* produces only $-0.011\%$ noise, and *Arrival-Aware Late-Start (v2)* suffers a catastrophic $+8.524\%$ regression (0W/0T/6L, $+10.97\%$ comfort loss).

Combining the four surviving modules into the **Full Clean Stack** achieves $0.015299$ on the 6-climate suite: **$-1.580\%$ aggregate ($-2.056\%$ mean relative) vs. `nmindui`** (6W/0T/0L, worst climate $-1.26\%$), and **$-1.004\%$ vs. Phase A** (6W/0T/0L)—exhibiting near-perfect additivity relative to the $-1.025\%$ linear sum of individual module gains. Extending to all 7 scenarios (including the adversarial large-zone Arctic building), the Full Clean Stack achieves $0.020984$ (**$-1.275\%$ aggregate / $-1.871\%$ mean relative vs. `nmindui`**, 7W/0T/0L, worst scenario $-0.76\%$) at $5.26\text{ ms/step}$ mean CPU latency and $99.82\%$ occupancy precision.
On our 3-seed occupancy gate, Phase A + Selective-Channel Fix attains $99.842\%$ precision ($84,858$ TP / $134$ FP); the $5\text{ K}$ setback knee improves precision to $99.891\%$, whereas widening the knee to $7\text{ K}$ degrades precision to $99.870\%$ for a negligible $-0.008\%$ score change and is therefore rejected.

**Honest Disclosure on OOD-12 Clean-Stack Status.** We emphasize candidly that in this commit, the Full Clean Stack has **not yet completed OOD-12 confirmation** due to an evaluation-harness argument bug, and the recalibrated late-start sweep similarly failed on a harness bug. Consequently, our OOD-12 generalization claims rest strictly on the verified BMA + Dual-Observer results in Table 4, while the Full Clean Stack results in Table 7 are verified on the 6-climate and 7-scenario suites.

**Dual-Track Freeze-Protection Audit.** Because real-world buildings cannot allow pipes to freeze during unoccupied winter nights, we audit the cost of enforcing a $277.15\text{ K}$ ($4^\circ\text{C}$) night freeze-protection floor. On the 7-scenario suite, adding the $277.15\text{ K}$ floor to the Full Clean Stack increases aggregate loss by $+2.346\%$ ($0.021476$ vs. $0.020984$, 0W/3T/4L; Fairbanks $+3.01\%$, Minneapolis $+2.10\%$), trading $-1.88\%$ comfort improvement for $+3.01\%$ carbon cost. Similarly, on the Cold-6 OOD subset ($n = 6$), enforcing the $277.15\text{ K}$ floor on BMA reduces comfort loss by $-5.45\%$ relative to free-float BMA at $+4.65\%$ carbon cost ($+1.15\%$ total loss).

**Table 7.** Single-module ablations and Full Clean Stack assembly on the 6-climate development suite ($n = 6$) and 7-scenario suite including the adversarial large-zone Arctic building ($n = 7$). All four surviving modules combine with near-100% additivity ($-1.004\%$ vs. $-1.025\%$ linear sum).

| Configuration | Suite | Score | $\Delta$ vs. Phase A | $\Delta$ vs. `nmindui` | W/T/L | Key Diagnostics |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `nmindui` (base) | 6-clim | 0.015545 | — | +0.000% | — | Fair Round 2 baseline |
| Phase A + Sel.-Channel Fix | 6-clim | 0.015455 | +0.000% | -0.580% | 5/0/1‡ | $5.59\text{ ms/step}$, 3-seed gtP $99.842\%$ |
| + ACI + BMA-Var + 70 W Dir. | 6-clim | 0.015378 | **-0.495%** | -1.074% | 6/0/0 | $p = 0.03125$, CI $[-1.08, -0.42]$, gtP $100.0\%$ |
| + Exogenous Heat Lag (pruned) | 6-clim | 0.015453 | -0.011% | — | — | Closed-loop noise; pruned |
| + Binomial Holiday + 5 K Knee | 6-clim | 0.015431 | -0.151% | — | 4/2/0 | 0 losses, gtP $99.98\%$ (3-seed $99.891\%$) |
| + Hygiene ($w_e = 2.20$, 18:55) | 6-clim | 0.015426 | -0.182% | — | 6/0/0 | $p = 0.03125$ |
| + Guarded Night Flush | 6-clim | 0.015424 | -0.197% | — | 3/3/0 | Atl. $-2.96\%$, Sgp. $-0.95\%$, $0.00\%$ cold |
| + Late-Start v2 (pruned) | 6-clim | 0.016772 | +8.524% | — | 0/0/6 | $+10.97\%$ comfort; catastrophic |
| **Full Clean Stack** | 6-clim | **0.015299** | **-1.004%** | **-1.580%** | **6/0/0** | Mean rel. $-2.056\%$, worst $-1.26\%$ |
| **Full Clean Stack** | 7-scen | **0.020984** | — | **-1.275%** | **7/0/0** | Mean rel. $-1.871\%$, $5.26\text{ ms}$, gtP $99.82\%$ |
| Full Clean Stack + $277.15\text{ K}$ | 7-scen | 0.021476 | — | +2.346%§ | 0/3/4 | $\Delta\text{Comf}$ -1.88%, $\Delta\text{Carb}$ +3.01% |

*‡ W/T/L vs. `nmindui`; single-module rows report W/T/L vs. Phase A. § Relative to Full Clean Stack ($0.020984$); Fairbanks $+3.01\%$, Minneapolis $+2.10\%$.*

## 7. Error Analysis

Beyond aggregate leaderboard scores, dissecting failure modes reveals fundamental structural tensions between open-loop forecasting accuracy, physical actuator saturation, and closed-loop scalar rewards.

### 7.1 Saturation Trap, Reward Misalignment, and Pareto Contrast

**The Open-Loop Saturation Trap.** Evaluating HVAC controllers via open-loop replays or single-zone energy deltas systematically misleads model selection. When a heating coil operates at physical capacity saturation during Arctic morning warm-up, an open-loop evaluator observes the additional heating effort without crediting the downstream trajectory stabilization, misreporting $1.26\text{ K}$ of rescued occupant comfort as a $+17.55\%$ energy regression.

**Closed-Loop Reward Misalignment and Pareto Contrast.** Even in full closed-loop simulation, the competition's scalar objective ($0.6\,\Delta\text{Comf} + 0.2\,\Delta\text{Ener} + 0.2\,\Delta\text{Carb}$) creates a sharp misalignment in extreme cold climates. Pre-heating 10 zones simultaneously against $30\%$ Arctic outdoor ventilation air incurs an energy and carbon penalty ($0.2\,\Delta\text{Ener} + 0.2\,\Delta\text{Carb} > 0$) that outweighs the weighted comfort gain ($0.6\,\Delta\text{Comf} < 0$). Consequently, aggressive *bisection morning recovery* slashes comfort loss by $-87.5\%$ on the 6-climate suite and by $-88.5\%$ to $-91.1\%$ on the adversarial large-zone Arctic building, yet *increases* aggregate total loss by $+0.33\%$ to $+8.86\%$. Conversely, delaying optimal start moves in the opposite direction along the Pareto frontier, cutting total loss by $-0.83\%$ at the expense of a slight comfort increase.

Figure 4 visualizes this Comfort–Total-Loss Pareto landscape across our evaluated operating points. Only our online adaptation stack (BMA + Dual-Observer and Full Clean Stack) pushes into the strict Pareto-improving lower-left quadrant (simultaneously reducing comfort loss and total loss), whereas offline CMA-ES drifts into comfort blowup ($+2.64\%$), freeze-floor enforcement trades comfort improvement for carbon/total-loss tax ($+1.15\%$ to $+2.35\%$), and uncalibrated late-start (v2) suffers catastrophic regression in both dimensions ($+10.97\%$ comfort, $+8.52\%$ total).

**Figure 4. Comfort-Loss vs. Total-Loss Pareto Operating Points Across Verified Controllers.**

| Controller Operating Point | Evaluation Suite | $\Delta\text{Comf}$ (%) ($\leftarrow$ Better) | $\Delta\text{Total}$ (%) ($\leftarrow$ Better) | Pareto Quadrant / Trade-Off Regime | Diagnostic Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`BMA + Dual-Observer` (ours)** | OOD-12 | **-0.94%** | **-0.77%** | **Lower-left (Pareto-improving)** | Simultaneously cuts comfort and total loss |
| **`Full Clean Stack` (reference band)** | 6-clim / 7-scen | — | **-1.58% / -1.28%** | **Lower-left (Pareto-improving band)** | Best aggregate closed-loop loss (Table 7) |
| `nmindui` (base) | Reference origin | 0.00% | 0.00% | Origin $(0, 0)$ | Fair Round 2 baseline |
| `BMA + 277.15 K` (Freeze Floor) | Cold-6 OOD | -5.45% | +1.15% | Upper-left (Comfort-favoring) | $\Delta\text{Carb}$ +4.65% freeze-floor tax |
| `Clean Stack + 277.15 K` (Freeze Floor) | 7-scen | -1.88% | +2.35% | Upper-left (Comfort-favoring) | $\Delta\text{Carb}$ +3.01% freeze-floor tax |
| `Bisection Recovery` (off-scale left) | 6-clim / Arctic | -87.5% to -91.1% | +0.33% to +8.86% | Far upper-left (Saturation trade-off) | Heating saturation penalty outweighs comfort gain |
| `CMA-ES` (23-const, offline) | OOD-12 | +2.64% | +0.49% | Upper-right (Pareto-dominated) | Mild-regime pre-heat lock causes comfort blowup |
| `Late-Start v2` (uncalibrated) | 6-clim | +10.97% | +8.52% | Far upper-right (Catastrophic) | Severe regression in both comfort and total loss |

*Figure 4 Caption:* Comfort-loss vs. total-loss Pareto trade-off across verified controllers. BMA + Dual-Observer enters the Pareto-improving lower-left quadrant on OOD-12 ($-0.94\%$ comfort, $-0.77\%$ total), and the Full Clean Stack reaches $-1.58\%$ (6-climate) and $-1.28\%$ (7-scenario). Enforcing a $277.15\text{ K}$ freeze floor or aggressive bisection recovery slashes comfort loss at a carbon/total-loss penalty, whereas offline CMA-ES and uncalibrated Late-Start v2 degrade comfort.

### 7.2 Falsified Hypotheses and Offline-vs.-Closed-Loop Lessons

Rigorous gating falsified three plausible hypotheses, yielding actionable lessons for physics-informed control:

1. **Exogenous Lagged Heat Delivery Overfits Geometry.** Adding an explicit lagged-heat exogenous regressor reduced 1-step temperature RMSE by $-14.80\%$ on Fairbanks training data, yet failed our 3-building generalization gate (1/3 wins, $+1.15\%$ regression on the unseen large Arctic building) and collapsed to $-0.011\%$ closed-loop noise on the 6-climate suite. Because the 2-state thermal-mass variable $T_m$ already captures low-frequency heat-delivery lag, an additional exogenous lag term overfits building-specific hydronic piping delays.
2. **Uncalibrated Thermal-Capacitance Probing Breaks Late-Start.** Arrival-aware late-start (v2) caused catastrophic $+8.52\%$ (6-climate) and $+19.73\%$ (adversarial large-zone Arctic building) total-loss regressions ($+10.97\%$ comfort) with 20.6–75.6 ms peak CPU latency. Online finite-difference thermal-capacitance ($C_0$) probing failed to excite cleanly under closed-loop feedback, triggering a fallback $C_0 = 3514\text{ W/K}$ that severely under-weighted the quadratic comfort penalty cliff.
3. **Offline CMA-ES Degenerates to a Mild-Regime Lock.** Inspecting the 23-constant offline CMA-ES parameters reveals why it collapsed on OOD-12 ($+2.64\%$ comfort blowup): evolutionary search drove the mild-regime pre-heat slope to zero, yielding $(0.13784 + 0 \cdot \text{gap}) \cdot s_{\text{lead}} \le 0.5514 < 0.7458\text{ h}$. This locked every mild-weather pre-heat cycle to a constant $44.75\text{ min}$ floor—sufficient for the 6 development buildings, but fatally under-sized for unseen high-inertia OOD geometries.

## 8. Limitations and Broader Impact

**Limitations.** We highlight four concrete limitations of the present work:

1. **Pending OOD-12 Confirmation of the Full Clean Stack.** While our core BMA + Dual-Observer architecture is fully validated on OOD-12 (Table 4), the extended Full Clean Stack ($-1.580\%$ on 6-climate, $-1.275\%$ on 7 scenarios) has not yet completed OOD-12 confirmation in this commit due to an evaluation-harness argument bug; similarly, the recalibrated late-start parameter sweep failed due to a duplicate-keyword harness bug. Completing these OOD-12 runs is our immediate next step.
2. **Real-Simulator CPU Peak Latency.** Although mean step latency is well within real-time HVAC control intervals (3.73–5.26 ms/step), periodic online parameter updates produce peak CPU spikes of $\sim 26\text{ ms/step}$ on standard competition CPU hardware.
3. **Physical Coil Saturation on Giant Zones.** On oversized zones exceeding $600\text{ m}^2$, physical heating-coil capacity saturates around $\sim 29\text{ kW/zone}$, imposing a hard thermodynamic ceiling on morning recovery speed regardless of controller accuracy.
4. **Freeze-Protection vs. Competition Reward Misalignment.** As quantified in Section 6.4, enforcing a real-world $277.15\text{ K}$ ($4^\circ\text{C}$) night freeze-protection floor incurs a $+2.35\%$ to $+6.56\%$ scalar-reward penalty in Arctic winter climates because the benchmark reward does not penalize pipe-freezing risk during unoccupied hours.

**Broader Impact.** Commercial buildings account for a substantial fraction of global electricity consumption and operational carbon emissions. Zero-shot, physics-informed controllers that adapt online without costly site-specific commissioning or black-box retraining can accelerate equitable building decarbonization across legacy HVAC stock. However, our Pareto and freeze-floor audits underscore a critical deployment safeguard: optimizing an aggregate scalar comfort–energy–carbon reward without hard physical constraints can allow unoccupied winter temperatures to drop below freezing or shift discomfort unevenly onto high-inertia outlier zones. Real-world deployment must therefore pair online adaptive control with explicit, non-negotiable safety interlocks (freeze protection, minimum outdoor ventilation, and per-zone comfort-equity bounds).

## 9. Conclusion

We addressed the zero-shot smart-building HVAC control problem by uncovering and resolving two structural couplings that undermine existing adaptive controllers: the *bias-variance geometry crossover* between 1-state and 2-state thermal models, and *state-absorption attenuation*, whereby multi-state Kalman/BMA observers absorb occupant heat gains and collapse out-of-distribution occupancy precision. By decoupling online Bayesian Model Averaging (with selective-channel regularization and adaptive conformal margins) for thermal control from a non-absorbing Shadow $M_2$ disturbance observer for occupancy detection, our architecture achieves #1 zero-shot generalization on the 12-building OOD-12 benchmark ($-0.77\%$, $\lvert z \rvert_{A0} = 2.36$, $99.9\%$ precision), statistically significantly repairs overfitted offline CMA-ES policies ($-0.84\%$, $10/12$ wins, $p = 0.0386$), and scales via additive modular upgrades to $-1.580\%$ (6-climate, 6/6 wins) and $-1.275\%$ (7-scenario including an adversarial Arctic building, 7/7 wins) at $\sim 5\text{ ms/step}$ CPU latency. More broadly, our two-legged evaluation protocol, switching noise floor calibration, and falsified-hypothesis audits demonstrate why rigorous closed-loop OOD verification—rather than offline RMSE or in-distribution tuning—is essential for trustworthy real-world building control.

## References

**[1]** Javier Arroyo, Carlo Manna, Fred Spiessens, and Lieve Helsen. "Reinforced Model Predictive Control (RL-MPC) for Building Energy Management." *arXiv preprint arXiv:2210.10203*, 2022.

**[2]** ASHRAE. *ASHRAE Guideline 36-2021: High-Performance Sequences of Operation for HVAC Systems*. Technical Report, American Society of Heating, Refrigerating and Air-Conditioning Engineers, Peachtree Corners, GA, 2021.

**[3]** James E. Braun. "Reducing Energy Costs and Peak Electrical Demand Through Optimal Control of Building Thermal Storage." *ASHRAE Transactions*, 96(2):876–888, 1990.

**[4]** SBSim Analysis Group. "Physical Energy Floors and Plant-Level Lower Bounds in SBSim." *arXiv preprint arXiv:2606.01665*, 2026.

**[5]** Isaac Gibbs and Emmanuel Candès. "Adaptive Conformal Inference Under Distribution Shift." In *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, pp. 1660–1672, 2021.

**[6]** Rolf Isermann. *Fault-Diagnosis Systems: An Introduction from Fault Detection to Fault Tolerance*. Springer, Berlin, Heidelberg, 2006.

**[7]** Rudolf E. Kalman. "A New Approach to Linear Filtering and Prediction Problems." *Transactions of the ASME—Journal of Basic Engineering*, 82(Series D):35–45, 1960.

**[8]** Nevena Lazic, Craig Boutilier, Tyler Lu, Eehern Wong, Binz Roy, M. K. Ryu, and Greg Imwalle. "Data Center Cooling Using Model-Predictive Control." In *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 31, pp. 3814–3823, 2018.

**[9]** Antoine Marot, Benjamin Donnot, Gabriel Dulout, Adrian Kelly, Aidan O'Sullivan, Jan Janodet, and Isabelle Guyon. "Learning to Run a Power Network Challenge: A Retrospective Analysis." *arXiv preprint arXiv:2103.03104*, 2021.

**[10]** Kingsley Nweye, Siva Sankaranarayanan, and Zoltan Nagy. "The CityLearn Challenge 2022: Overview, Results, and Lessons Learned." In *Proceedings of the NeurIPS 2022 Competitions Track*, Proceedings of Machine Learning Research, vol. 220, pp. 85–103, 2022.

**[11]** Marco Pritoni, Jonathan M. Woolley, and Mark P. Modera. "Do Occupancy-Responsive Learning Thermostats Save Energy? A Field Study in University Residence Halls." *Energy and Buildings*, 127:469–478, 2016.

**[12]** Adrian E. Raftery, David Madigan, and Jennifer A. Hoeting. "Bayesian Model Averaging for Linear Regression Models." *Journal of the American Statistical Association*, 92(437):179–191, 1997.

**[13]** A. Rudra et al. "Diagnosing the Transfer Gap in Zero-Shot Smart Building Control." *arXiv preprint arXiv:2611.35718*, 2026.

**[14]** J. Shieh and Y. Fu. "Online System Identification with Floor-Plan Priors and Short-Horizon Planning for Zero-Shot Building HVAC Control." *arXiv preprint arXiv:2611.33656*, 2026.

**[15]** Tom Silver, Kelsey Allen, Josh Tenenbaum, and Leslie Kaelbling. "Residual Policy Learning." *arXiv preprint arXiv:1812.06298*, 2018.

**[16]** Christine Turley, Margarite Jacoby, Gregory Pavlak, and Gregor Henze. "Development and Evaluation of Occupancy-Aware HVAC Control for Residential Building Energy Efficiency and Occupant Comfort." *Energies*, 13(20):5396, 2020.

**[17]** Judah Goldfeder, John Sipple, Jerry Li, et al. "Smart Buildings Control Suite: A Reinforcement Learning Environment for Smart Building Control." *arXiv preprint arXiv:2410.03756*, 2024.

**[18]** Smart Buildings Challenge Organizers. "The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale." *arXiv preprint arXiv:2610.18511*, 2026.

**[19]** NOMAD-RL Authors. "NOMAD-RL: Non-Stationary Multi-Agent Decision-Making with Reinforcement Learning for Building Energy Management." *arXiv preprint arXiv:2609.05822*, 2026.

---

## Appendices

### Appendix A. Implementation Details, Action Mapping, Latency, and Hyperparameters

#### A.1 Action Space Ranges and Physical Clamps

All policies interface with the SBSim environment through normalized continuous actions in $[-1, 1]$ and binary discrete AHU enable flags in $\{0, 1\}$, decoded via affine bounds from `action_normalization_metadata`. Table A1 summarizes the control parameters; the native actuator ranges and safety clamps enforced by the physics-inversion dispatcher (`common/nmindui_base.py`) are:

- **AHU Supply Air Temperature (`SAT`):** native $[285, 305]\text{ K}$, discretized over the 10-point grid $\{285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0\}\text{ K}$.
- **AHU Static Pressure (`P`):** native $[0, 2000]\text{ Pa}$, clamped to $P \ge 200\text{ Pa}$ whenever the AHU is enabled, searched over $\{200, 260, 340, 450, 600, 800, 1100, 1500, 2000\}\text{ Pa}$.
- **AHU Recirculation Fraction (`recirc`):** native $[0, 1]$, clamped to $\le 0.70$ to satisfy minimum outdoor-air ventilation requirements, searched over $\{0.70, 0.50, 0.25, 0.0\}$.
- **Boiler Hot-Water Supply Temperature ($T_w$):** native $[310, 350]\text{ K}$ (idle $310\text{ K}$, active $332\text{ K}$, boost $350\text{ K}$).
- **Hot-Water Differential Pressure ($\Delta P_w$):** native $[0, 20]\text{ Pa}$ (proportional to active reheat demand).
- **Zone VAV Damper (`damper`):** native $[0, 1]$, clamped to $\ge 0.10$ on active AHUs to prevent airflow starvation.
- **Zone Reheat Valve (`reheat`):** native $[0, 1]$, continuous closed-form allocation subject to boiler capacity.

#### A.2 Sensor Latency Verification

Empirical probing (`research_plan/tools/e0_detect.py`) establishes two distinct telemetry latencies that govern observer alignment:

1. **Building-level occupancy counter (`num_occupants`):** Cross-correlation against the simulator's internal ground-truth occupancy trajectory yields a lag-1 Pearson correlation of $r = 1.0000$ (one 5-minute simulator step). Combined with one step of policy-side buffer alignment before computing innovation deltas, the effective total latency from an occupancy transition to a zone-level attribution decision is **2 steps (10 minutes)**.
2. **Zone air temperature (`zone_air_temperature_sensor`):** Exhibits a **1-action lag**: the temperature observed at step $k$ reflects the thermal response to the HVAC action applied at step $k - 1$. All regressors in M2, M3 MAP-RLS, and the $2 \times 2$ Kalman filter align $(T_{z,k} - T_{z,k-1})$ against the applied heat flux $\hat{q}_{z,k-1}$.

#### A.3 Complete Hyperparameter Specification

Table A1 compiles every hyperparameter across M2, M3 MAP-RLS, the $2 \times 2$ Kalman filter, Online Prequential BMA, Joseph Selective-Channel updates, Adaptive Conformal Inference (ACI), L2a/L2b occupancy modules, and H1–H3 hygiene rules.

**Table A1.** Complete hyperparameter specification for `ScaleAdaptive2StatePolicy` and Direction B extensions (commit `ec68a62`).

| Module | Parameter / Symbol | Value / Specification |
| :--- | :--- | :--- |
| M2 Canonical | `ZONE_J_PER_M2K`, `MASS_W_PER_M2K` | $3620\text{ J/(m}^2\text{K)}$, $8.0\text{ W/(m}^2\text{K)}$ |
| M2 Canonical | `MASS_RATE`, `DISTURBANCE_RATE`, `GAIN_RATE` | $0.022$, $0.50$, $0.04$ |
| M2 Canonical | `BASE_MARGIN`, `MARGIN_SIGMA`, `MAX_MARGIN` | $0.06\text{ K}$, $2.5$, $0.50\text{ K}$ |
| M3 MAP-RLS | Base prior covariance $P_{\text{base}}$ | $\mathrm{diag}(0.12 g_0^2, 0.05, 0.04, 0.05, 0.04)$ |
| M3 MAP-RLS | Forgetting factor $\lambda_{\text{rls}}$ | $0.996$ (conditional on active excitation) |
| M3 MAP-RLS | Area-scaled ridge $\rho_{\text{base}}$ | $0.0010$ (OOD default) / $0.0003$ (`NB5a` best) |
| M3 MAP-RLS | Mass-coupling rates $\alpha_m$, $\alpha_{me}$ | $0.018$, $0.0025$ |
| M3 MAP-RLS | Parameter box clips | $g \in [0.25, 3.5] g_0$; $a_m \in [0.005, 0.35]$; $a_e \in [0, 0.08]$ |
| $2 \times 2$ Kalman | Process noise $Q_{\text{kf}}$, measurement noise $R_{\text{kf}}$ | $Q_{\text{kf}} = \mathrm{diag}(0.04^2, 0.06^2)$, $R_{\text{kf}} = 0.03^2\text{ K}^2$ |
| $2 \times 2$ Kalman | Initial covariance $P_{\text{kf},0}$ | $\mathrm{diag}(0.04, 1.5)\text{ K}^2$ |
| Online BMA | Temperature $T_{\text{bma}}$, EMA decay $\beta_{\text{bma}}$ | $T_{\text{bma}} = 2.0$, $\beta_{\text{bma}} = 0.04$ |
| Online BMA | Posterior weight bounds $[w_{\min}, w_{\max}]$ | $[0.05, 0.95]$ (blended in physical $g \cdot \text{tie}$, $g \cdot \text{pull}$ domain) |
| Joseph Selective | Active channel excitation threshold | $\lvert x_j \rvert > 0.05$ (per regressor channel $j$) |
| Joseph Selective | Mode-transition window, variance cap | $6$ steps ($30\text{ min}$), $P_{jj} < 10.0$ (Joseph PSD form) |
| ACI Margins | Target miscoverage $\alpha_q$, step size $\eta_q$ | $\alpha_q = 0.04$, $\eta_q = 0.015$ |
| ACI Margins | Initial quantile $q_0$, clip range | $q_0 = 0.08\text{ K}$, $q_t \in [0.02, 0.50]\text{ K}$ |
| ACI Margins | Directional weights (heating / cooling) | $(0.25, 0.50)$ / $(0.50, 0.25)$ (warm / cold side) |
| L2a / L2b Occ. | Holiday detection window $k_{\text{holiday}}$ | $k \in [6, 36]$ steps (0.5–3.0 h post-schedule start) |
| L2a / L2b Occ. | Cold-side release setback `OCC_RELEASE_COLD` | $5.0\text{ K}$ (vs. $3.0\text{ K}$ in `nmindui_orig`; $7.0\text{ K}$ rejected) |
| H1–H3 Hygiene | `H1`: Electricity-to-gas ratio `ELECTRIC_WEIGHT` | $2.20$ (true simulator ratio 2.10–2.34) |
| H1–H3 Hygiene | `H2`: End-of-day heating trim | 18:55 local time ($5\text{ min}$ before schedule end) |
| H1–H3 Hygiene | `H3`: Night-flush free cooling | 4 guards: unoccupied, $T_{\text{out}} < \bar{T}_z - 3.22\text{ K}$, warm zone ($T_z > T_{\text{comf,lo}} + 1.0\text{ K}$), damper cap |

#### A.4 Unit and Invariant Verification Suites

All architectural invariants are enforced by two automated pytest suites run on commit `ec68a62`:

- `tests/test_pillars_v2.py` (**12 unit tests**): verifies M2-only bit-exact parity with `nmindui_orig`, scale-adaptive MAP-RLS prior scaling across small/large zones, $2 \times 2$ Kalman PSD covariance preservation, Online BMA weight monotonicity under synthetic RMSE separation, and Decoupled Dual-Observer isolation (`occ_innov_source="m2_slow"`).
- `tests/test_direction_b.py` (**9 invariant suites, (a)–(i)**): (a) bit-exact OFF parity verified by SHA-256 over full action trajectories; (b) 500-step zero idle drift ($0.0\text{ K}$) and strict positive semi-definiteness of Joseph selective-channel covariance; (c) exogenous lag regressor alignment math; (d) ACI quantile update and scope isolation (active occupied zones only); (e) `m2_slow` bit-invariance under regime switching to $< 10^{-14}$; (f)–(h) L2a holiday confirmation, L2b setback clamping, and H1–H3 guard logic; and (i) parallel worker pool `run_jobs` drain and deterministic manifest ordering.

### Appendix B. Audit of 23 CMA-ES Constants (`RegimeHBD`) and Proof of Mild-Regime Lock

#### B.1 Five-Group Decomposition of `alifeofavibecoder` (`RegimeHBD`)

The public leaderboard checkpoint `alifeofavibecoder` (Public LB $0.00946$, Apache-2.0 fork of `elreyleon` V10) preserves the exact control algorithm of `nmindui_orig` ($0.00953$) while applying offline CMA-ES optimization to 23 scalar class constants, split into a `mild` and `cold` parameter set switched by a 24-hour exponential moving average (EMA) of outdoor air temperature at threshold $-16^\circ\text{C}$ ($257.15\text{ K}$) with $4\text{ K}$ hysteresis ($\pm 2\text{ K}$). Table A2 partitions all 23 constants into five physical groups (G1–G5). Notably, 19 constants are identical between `mild` and `cold`, only the 4 `LEAD_*` pre-conditioning constants differ across regimes, and 2 constants in G4 (`SETBACK_COLD`, `SETBACK_WARM`) are **dead code** in unoccupied night-float operation because AHUs shut down entirely when idle.

**Table A2.** Complete audit of all 23 CMA-ES constants in `RegimeHBD` (`alifeofavibecoder`) vs. `nmindui_orig`, partitioned into five physical groups (G1–G5). Regime switching uses a 24 h outdoor EMA at $-16^\circ\text{C}$ with $4\text{ K}$ hysteresis.

| Grp | Constant Name | `nmindui` | `mild` | `cold` | Physical Role / Audit Note |
| :--- | :--- | ---: | ---: | ---: | :--- |
| G1 | `BASE_MARGIN` | 0.060 | 0.000 | 0.000 | Zeroed static comfort buffer (OOD risk) |
| G1 | `MARGIN_SIGMA` | 2.500 | 1.373 | 1.373 | Halved innovation-scaled safety margin |
| G1 | `MAX_MARGIN` | 0.500 | 0.366 | 0.366 | Tightened upper comfort margin cap |
| G1 | `ELECTRIC_WEIGHT` | 1.900 | 2.232 | 2.232 | Closer to true elec./gas ratio (2.10–2.34) |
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

*† Dead code in default free-float night mode; 2 of 23 CMA-ES dimensions have zero effect on trajectory.*

#### B.2 Mathematical Proof of the 44.75-Minute Mild-Regime Pre-Heat Lock

In `HeatBalanceDispatchPolicy`, the morning pre-conditioning lead time $L$ (in hours) is computed from the worst-case zone temperature deficit $\text{gap} \ge 0$ and the online adaptive lead multiplier $s_{\text{lead}} \in [0.5, 4.0]$ via

$$
\begin{aligned}
L = \operatorname{clip}\Bigl(&\bigl(\text{LEAD\_BASE\_HOURS} + \text{LEAD\_HOURS\_PER\_K} \cdot \max(\text{gap}, 0)\bigr) \cdot s_{\text{lead}}, \\
&\;\text{LEAD\_MIN\_HOURS},\; \text{LEAD\_MAX\_HOURS}\Bigr).
\end{aligned}
$$

Under the CMA-ES `mild` constants (`LEAD_BASE_HOURS` $= 0.13784$, `LEAD_HOURS_PER_K` $= 0.0$, `LEAD_MIN_HOURS` $= 0.74577\text{ h}$) and the hard upper bound $s_{\text{lead}} \le 4.0$,

$$
\begin{aligned}
\bigl(0.13784 + 0 \cdot \max(\text{gap}, 0)\bigr) \cdot s_{\text{lead}}
&\le 0.13784 \times 4.0 = 0.55136\text{ h} \\
&< 0.74577\text{ h} = \text{LEAD\_MIN\_HOURS}.
\end{aligned}
$$

Consequently, the clip operator binds identically at its lower bound for *every* temperature gap and *every* building thermal mass whenever the outdoor EMA exceeds $-16^\circ\text{C}$, locking morning pre-heating to a rigid constant $L \equiv 0.74577\text{ h} = 44.75\text{ min}$ and rendering `LEAD_MAX_HOURS` unreachable. On unseen OOD-12 buildings with high thermal inertia in moderate/cold climates (e.g., Minneapolis, Denver), this hard lock causes late morning recovery and drives the $+2.64\%$ comfort-penalty explosion reported in Section 6.1.

### Appendix C. Pillar 3 Bisection Recovery Scheduler and Saturation Diagnostics

#### C.1 Two-State Bisection Recovery Algorithm

To test whether physics-based morning recovery planning can overcome the fixed lead-time heuristic in extreme cold, we implemented a 2-state bisection scheduler (`Pillar 3`, `common/pillars_policy.py`) per AHU. Given the current air-and-mass state $(\hat{T}_{z}, \hat{T}_{m,z})$ from the $2 \times 2$ Kalman filter and the learned MAP-RLS dynamics, the scheduler searches for the latest start step $k_{\text{start}}$ prior to occupancy onset $k_{\text{occ}}$ such that forward rollout reaches $T_{\text{low}}$ by $k_{\text{occ}}$ under three trajectory templates:

1. `linear`: linear temperature ramp from $\hat{T}_z(k)$ to $T_{\text{low}}$ over the remaining steps $k_{\text{occ}} - k$.
2. `cap`: immediate step target to $T_{\text{low}}$ at full AHU/boiler heating capacity.
3. `two_stage`: pre-warm to $\min(T_{\text{low}} - 3.5\text{ K}, \max(T_{\text{floor}} + 4.0\text{ K}, 287.15\text{ K}))$ for the first $60\%$ of the recovery window, followed by full pull to $T_{\text{low}}$.

Each candidate start time is evaluated via bisection over the pre-occupancy horizon, selecting the lowest estimated energy+comfort rollout cost, with plans cached for 30 minutes (6 steps) to amortize compute.

#### C.2 Stage 2 Saturation Trap and Reward Misalignment Diagnostics

Table A3 summarizes Stage 2 evaluation across three extreme-cold scenarios and the unseen synthetic building `building_0502/fairbanks_1`. Although Pillar 3 reduces comfort penalty by 88.53%–91.06%, total loss *worsens* by $+6.67\%$ to $+8.86\%$ because boiler and reheat capacity saturate (`sat_starts` $= 122$), forcing prolonged peak gas burn whose energy and carbon penalties outweigh the quadratic comfort savings under the $0.6 / 0.2 / 0.2$ objective. Moreover, worst-case per-step latency spikes to $438.80\text{ ms}$ during uncached bisection calls, violating the $10\text{ ms/step}$ real-time budget. Pillar 3 was therefore excluded from the final submission architecture.

**Table A3.** Stage 2 Pillar 3 bisection recovery diagnostics on extreme-cold scenarios and `building_0502/fairbanks_1`. Despite $\sim 90\%$ comfort reduction, heating saturation drives net total loss degradation.

| Variant | Total Loss ($\downarrow$) | $\Delta\text{Loss}$ | $\Delta\text{Comfort}$ | `sat_starts` | Max ms/step | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `05_nmindui_base` | 0.055513 | +0.00% | +0.00% | 0 | <10.0 | Baseline |
| `08b_nm_plus_p3` | 0.059215 | +6.67% | -91.06% | 122 | 438.80 | Rejected (saturation) |
| `08_plus_p3_rec` | 0.060434 | +8.86% | -88.53% | 122 | 438.80 | Rejected (saturation) |

### Appendix D. Linear-Regression Evolution (`v6` → `V30`) and Negative Results Ledger

#### D.1 Bit-Exact Progression on the Linear-Regression Branch

Prior to adopting the physics-inversion heat-balance backbone, we conducted a controlled ablation series on the open-source online RLS linear-regression controller (`v6`, `AdaptiveHVACPolicy`, Public LB $0.00994$). Every modification was wrapped via inheritance (`KnobPolicy`) and verified bit-exact (`np.array_equal` and trajectory SHA-256) against `v6` with all switches disabled over all $8,640$ steps:

- **`v6` (baseline):** 10-scenario local mean loss $0.009727$ (Public LB $0.00994$).
- **`+H2` (`V23`):** adds night-flush free cooling, 18:55 early heating trim, and weekend floor reduction ($268\text{ K}$). Local mean drops to $0.009548$ ($-1.84\%$; Public LB $0.00983$). Raising the weekend floor to a freeze-safe $274\text{ K}$ retains $-1.52\%$ of the gain.
- **`+V27a` (StrictSense port):** ports per-zone occupancy gating from `nmindui`, reducing local mean to $0.009340$ ($-3.98\%$ vs. `v6`; Public LB $0.00975$).
- **`+V30 OptStart`:** adaptive per-AHU warm-up rate estimator lowers local mean to $0.009269$ ($-4.71\%$ vs. `v6`). However, this gain requires `os_min_obs=20`; with the unbiased default `os_min_obs=0`, early warm-up rate noise degrades performance by $+0.63\%$ relative to `V27a`, indicating selection-bias risk on unseen buildings.

#### D.2 Complete Negative Results Ledger

Table A4 documents all 17 rejected hypotheses across both the linear-regression branch (`v6`–`V30`) and the heat-balance / Direction B branches, together with quantitative failure evidence and physical root causes.

**Table A4.** Complete Negative Results Ledger: all 17 rejected experiments across exploratory linear-regression, RL/ES, Phase A, and Direction B campaigns.

| Experiment | Hypothesis / Mechanism | Quantitative Result | Physical / Statistical Root Cause |
| :--- | :--- | :--- | :--- |
| `E0` Passive Occ. | Infer occupied zones from passive temp/airflow signatures | AUC 0.479–0.587; top-1 3.1–3.4% | Unexcited thermal drift indistinguishable from ambient/solar disturbance |
| `V7–V9` Sweeps | Univariate/grid sweeps of `v6` constants | `water_target=315`: $+20.08\%$; `rec_max=1.0`: $+127.6\%$ | Starves reheat capacity or triggers ventilation/comfort violations |
| `V16/V20/V24 ES` | Evolution Strategies on 3-scenario train subset | LB $0.00998$ ($+0.4\%$ OOD loss) | Severe climate overfitting to training subset |
| `PPO / Res. RL` | Direct or residual RL over continuous+discrete HVAC | `v6` wins by +10.6–34.8% | High gradient variance from 24 h thermal lag & hybrid actions |
| `V25` Soft Release | Probabilistic comfort relaxation by occupancy prob. | $+3.31\%$ local; LB $0.01036$ (15–20$\times$ comfort spikes) | Quadratic $>5\text{ K}$ comfort cliff penalizes any false partial release |
| `Plackett-Burman` | 12-run linear screening of 8 controller knobs | No climate-consistent winner | Strong nonlinear climate-by-parameter interactions |
| `ret_flow` | Add return-air flow feature to `v6` RLS | Higher OOD prediction RMSE | Multicollinearity with supply flow inflates early variance |
| `rls_ff` | Sweep RLS forgetting factor in $[0.990, 0.999]$ | $-0.1\%$ to $-0.2\%$ (n.s.) | Within discrete switching noise floor |
| `bias_res_clip` | Widen residual clipping on RLS bias update | Morning overshoot oscillations | Transient sensor spikes corrupt baseline thermal bias |
| `V21` $H = 2$ | 2-step lookahead grid planner on `v6` | No gain over $H = 1$; higher CPU | 10-min horizon still shorter than slab time constant |
| `05_large_bldg` | Zone-level policy tuned on large buildings | $-7.31\%$ train $\to +4.65\%$ OOD | Overfits to building-specific duct/zone geometry |
| `p1_rls2_raw` | Unregularized 2-state RLS without area scaling | `0502`: $+0.64\%$ loss | High parameter variance in small low-inertia zones |
| `p2_kalman_occ` | Coupled M3 Kalman innovation for occupancy | $0\text{W}/9\text{L}$ ($p = 0.0039$); SNR $-54\%$ | State-absorption masks $70\text{ W}$ human heat step |
| `L1a` Exog. Lag | Lagged outdoor/solar terms in M3 regressor | $1/3$ Wave 0; $-0.011\%$ Wave 1 | Negligible signal relative to $A_0$ switching floor |
| `L3a_v2` Late-Start | Delayed morning start on cold shelf | $+8.52\%$ / $+19.73\%$ loss | Insufficient boiler headroom triggers comfort cliff |
| `L2b` 7 K | Deeper $7\text{ K}$ cold-side occupancy release | $-0.008\%$ vs. $5\text{ K}$; lower precision | Marginal gain with higher re-entry recovery risk |
| $\ge 277\text{ K}$ Floor | Hard freeze-protection standby floor ($277.15\text{ K}$) | $+2.35\%$ to $+6.56\%$ loss (cold) | Prevents free-float night savings already used by `nmindui` |

### Appendix E. Per-Scenario Breakdowns, OOD-12 Manifest, and Public LB Checkpoints

#### E.1 OOD-12 Building Manifest and Per-Building Losses

The `OOD-12` benchmark comprises 12 newly synthesized buildings (`building_0702` through `building_0724`, zero overlap with `building_train_*`) spanning 6 climate stations $\times$ 2 buildings each, with zone counts $n_z \in [22, 64]$ and 4–7 AHUs. Manifest integrity was verified by identical `ood12_manifest.json` YAML SHA-256 hashes across all four independent Kaggle kernels (`nb6a`–`nb6d`). Table A5 reports the exact 30-day ($8,640$-step) mean loss on every building.

**Table A5.** Complete `OOD-12` manifest and per-building 30-day mean loss ($\downarrow$) across six Phase A arms. Lower is better; bold denotes best per building among non-oracle controllers.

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
| **$\Delta$ vs. `nmindui`** | — | — | +0.00% | +0.10% | **-0.77%** | -0.65% | +0.49% | -0.35% |

#### E.2 Direction B Per-Station Breakdown (`NB8a` / `NB8c`)

On the full Direction B stack (`15_dirb_full_clean`: Joseph Selective-Channel MAP-RLS + ACI conformal margins + L2a/L2b occupancy + H1–H3 hygiene), relative loss reductions against `nmindui_orig` are consistently negative across every climate station: Fairbanks $-1.43\%$, Denver $-1.83\%$, Atlanta $-4.59\%$, Phoenix $-1.26\%$, Singapore $-1.57\%$, Minneapolis $-1.65\%$, and unseen synthetic `building_0502/fairbanks_1` $-0.76\%$.

#### E.3 Public Leaderboard Checkpoints and Baseline Transparency Note

Verified Round 2 Public LB scores follow the monotonic local-to-LB ranking: `v6` ($0.00994$) $\to$ `v6+H2` ($0.00983$) $\to$ `V27a` ($0.00975$) $\to$ `nmindui_orig` ($0.00953$) $\approx$ `bma_v2_fixed` ($0.00953$, 0 CMA-ES) $\to$ `alifeofavibecoder` ($0.00946$, 23 CMA-ES constants; degrades $+0.49\%$ on `OOD-12`).

**Transparency note on legacy `NB4` discrepancy.** In an earlier exploratory notebook (`NB4`), the baseline arm `05_nmindui_base` was inadvertently evaluated with occupancy sensing disabled (`occ=False`), yielding a 6-scenario mean loss of $0.015597$, and Cell 7 contained a CSV-export column-alignment bug. All results reported in the main paper and Table A5 come exclusively from the corrected, fair Phase A and Direction B harnesses where `nmindui_orig` runs with `occ=True` ($0.015545$ on the same 6 scenarios) and all outputs are cross-checked against raw episode logs.
