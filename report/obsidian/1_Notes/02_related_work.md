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

## 2. Related Work

**Rule-based and model predictive control.** Conventional commercial buildings rely on rule-based controllers, including proportional-integral (PI) loops, fixed operating timetables, and preset optimal-start preheating curves [4]. ==Although training-free and computationally negligible, reacting solely to current readings and static schedules ignores slow structural heat storage, varying central boiler warm-up lag across unseen buildings, and early afternoon room departures.== Model predictive control (MPC) addresses coupled thermal lags by planning actions over future steps using a building heat model [8], and hybrid methods pair reinforcement learning (RL) with MPC to refine trajectory optimization [13]. However, calibrating accurate multi-zone models remains the main deployment bottleneck [8]. Under zero-shot transfer without site calibration, approximate model errors compound over the planning horizon (hurting large zones most severely) while coupled discrete-continuous optimization incurs excessive CPU cost [14].

**Reinforcement learning and offline parameter tuning.** Deep RL learns control policies from simulated building interaction [5], residual RL adds a neural correction over a simple baseline [6], and Jeen et al. [1] combine online system identification with model-based RL for zero-shot building control. While flexible, simulation-trained RL requires heavy CPU rollouts, struggles to transfer across unseen building topologies and climates [5], and scales poorly across dozens of coupled rooms [1]. A lighter alternative keeps a fixed physical controller and optimizes its scalar constants offline on training buildings via evolutionary black-box search with CMA-ES [7], switching between tuned constant sets by weather regime [12]. ==Because these constants are fitted offline on a fixed training set and frozen at test time, CMA-ES shares RL's vulnerability to distribution shift, often over-tightening comfort buffers or preheating schedules on unseen buildings [12].==

**Online grey-box identification and physics-based control.** To avoid both manual calibration and ==training-distribution overfitting,== grey-box thermal models pair compact heat-balance equations with parameters estimated online from live sensors [15, 16]. On this benchmark, Shieh and Fu [9] showed that online identification can replace manual floor-plan priors on unseen offices, and strong open-source controllers combine online identification with direct one-step physics inversion for fast CPU execution [10, 11]. Separately, adaptive conformal inference updates prediction intervals from recent errors to provide distribution-free uncertainty calibration on non-stationary time series [21]. Our work builds directly on the open-source heat-balance controller of [10], which pairs an area-initialized one-state zone model with symmetric error-scaled margins, linear morning preheating, and residual-based departure detection.

**Research Gaps.** Despite these advances, existing online physics-inversion controllers [9, 10, 11] leave three critical gaps. First, relying on a single fixed zone model forces a scale-dependent bias-variance trade-off across room sizes, whereas upgrading directly to a two-state Kalman filter [17] invites overnight parameter drift, and heuristic symmetric margins under-cover heavy-tailed comfort errors. Second, coupling departure detection to an adaptive control estimator causes residual masking (*state absorption*), where the filter absorbs sudden body-heat drops into its latent thermal state [20]. Third, day-to-day linear morning preheating rules ignore central boiler warm-up inertia and uncertain occupant arrival times. Closing these gaps requires excitation-gated multi-model estimation with Bayesian model averaging [18, 19] and adaptive conformal margins [21], an isolated shadow observer for occupancy sensing, and a tank-aware morning recovery scheduler.
