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

**Scheduled and predictive control.** Standard HVAC sequences combine feedback loops with operating schedules [4]. ==A fixed start time works when heating demand is predictable. Model predictive control instead compares future temperature trajectories [8], and hybrid methods can learn from previous operation [13]. A planner can misjudge how quickly an unfamiliar room will warm. Rudra et al. [14] found that a fixed prior overstated the effect of airflow in large rooms.==

**Policy learning and offline tuning.** Reinforcement learning can learn a policy from interaction [5] or correct an existing controller [6, 22]. Jeen et al. [1] combine online identification with model-based learning for zero-shot deployment. ==Policies trained in simulation may require many interactions and can lose accuracy under distribution shift [5].== An alternative retains a physical controller and tunes its constants using the covariance matrix adaptation evolution strategy (CMA-ES) [7, 12]. The implementation in [12] retains online thermal estimation from [10] and switches between two sets of constants according to weather. Buildings in the same regime can still differ in heat storage and recovery time.

**Online thermal identification.** Grey-box models estimate physical parameters from measurements [15, 16]. A Kalman filter can infer a latent thermal state from the measured air temperature [17]. ==On this benchmark, Shieh and Fu [9] study whether online identification can replace a floor-plan prior. We use floor area to initialize the heating response and ask when the data justify revising that estimate. For example, overnight cooling reveals heat exchange with the surroundings but provides little information about an idle coil's capacity.==

==**The heat-balance baseline.**== ==We build on the public Kaggle controller of nmindui [10].== ==Like the causal controller in [11], it estimates room dynamics from the measurements available at each decision. Its one-state model predicts how airflow and reheat will change room temperature. For each air-handling unit, it compares shared supply settings after solving for the local commands needed in each room. We retain this dispatcher and its rule for assigning a drop in headcount to rooms that cool more than expected.==

==The baseline also adjusts the next morning's heating lead time using past errors at opening. That feedback arrives too late to help on the first morning. More flexible forecasting [18, 19] could support planning earlier, but departure detection relies on the very errors the predictor learns to remove [20]. We therefore test forecast accuracy, departure detection and operating loss separately.==
