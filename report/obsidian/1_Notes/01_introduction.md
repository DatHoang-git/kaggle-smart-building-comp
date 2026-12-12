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

## 1. Introduction

Heating and cooling account for roughly $31\%$ of global energy use, making commercial climate control a primary lever for reducing operational carbon emissions [1, 8]. Despite this impact, most commercial buildings still rely on static rule-based sequences because per-building thermal calibration is prohibitively expensive and rarely transfers across sites [4, 8]. Closing this gap requires zero-shot HVAC controllers that can operate unseen buildings immediately without offline tuning or historical site data [1]. The NeurIPS 2026 Smart Buildings Challenge [2] formalizes this setting on the Smart Buildings Control Suite [3], requiring a single policy to manage unseen office buildings under unseen weather for 30 days at 5-minute steps using only static metadata and live telemetry.

This work addresses the problem of zero-shot commercial HVAC control under partial observability, severe building diversity, and strict CPU runtime budgets. Target buildings differ sharply in layout, zone count, construction materials, and climate, while structural heat stored in walls and floors (thermal mass) and per-room occupancy remain unobserved and sensor readings lag control actions. An online controller must therefore continuously infer hidden thermal dynamics from noisy telemetry and detect vacated rooms indirectly from subtle drops in temperature residuals once occupants stop contributing body heat. An asymmetric control objective amplifies every mistake: marginal comfort penalties heavily outweigh energy and carbon costs and grow quadratically for large deviations, leaving almost no margin for thermal misprediction or falsely releasing occupied rooms under tight runtime constraints.

Beyond these intrinsic task challenges, existing control paradigms struggle to generalize reliably at deployment time. Rule-based sequences ignore ==the slow heat release of building thermal mass== [4], offline reinforcement learning and evolutionary parameter tuning degrade under building and climate distribution shift [5, 7, 12], and iterative multi-step planners compound modeling errors under tight CPU budgets [8, 14]. Online grey-box system identification with closed-form physics inversion [9, 10, 11] offers a lightweight zero-shot alternative, yet controllers in this family still face three unresolved structural tensions. First, thermal identification confronts a scale-dependent bias-variance trade-off across rooms of widely varying capacity and excitation, where updating richer dynamics online invites parameter drift during idle nights and heavy-tailed errors outgrow heuristic or Gaussian safety margins. Second, ==existing controllers share a single online thermal estimator for both temperature control and departure detection, creating an estimation-detection conflict. Because the estimator continuously adapts its latent thermal state to track temperature changes, it absorbs the small cooling drop from departing occupants (*state absorption*), hiding true departures, whereas slow estimation drift can trigger costly false room releases.== Third, fixed morning preheating rules fail to balance early energy use against steep arrival comfort penalties because structural mass and the central hot-water tank warm gradually under uncertain occupant arrivals. Figure 1 illustrates how these three difficulties affect decisions about comfort margins, room vacancy, and preheating.

![[3_Assets/neurips2026_hvac_fig1_introduction.png]]

**Figure 1. Where heat-balance control can fail.** Panels (a) and (c) illustrate limitations of the zone model and preheating rule in [10]. Panel (b) shows how sharing an adaptive estimator across control and sensing can mask departures. The proposed changes appear below each schematic example.

We make three contributions. **(C1) Adaptive zone models and comfort margins.** We combine one-state and two-state models using each zone’s recent forecast errors. We freeze inactive parameter updates and calibrate separate margins for underheating and overheating [21]. **(C2) Decoupled departure sensing.** A separate observer measures the temperature prediction error before updating its heat-load estimate. This preserves evidence of departures even as the control model adapts. **(C3) Tank-aware preheating.** For each air-handling unit, we simulate how the water tank and rooms warm up. We select a start time and operating profile by weighing energy use against the risk of cold rooms when occupants arrive. ==We validate this controller zero-shot without offline black-box tuning across unseen out-of-distribution buildings, extreme-scale stress regimes, and freeze-protection constraints, while isolating routine physical refinements (physics hygiene) in controlled ablations.==
