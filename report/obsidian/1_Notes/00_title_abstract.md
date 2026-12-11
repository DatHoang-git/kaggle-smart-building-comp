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

# Online Structured Adaptation for Zero-Shot Commercial HVAC Control

**Authors:** Hoang Dat, Huu Canh, Thanh Hung

## Abstract

Zero-shot commercial heating, ventilation, and air-conditioning (HVAC) control across unseen buildings and climates combines unobserved structural heat and occupancy, lagged telemetry, comfort-dominated asymmetric penalties, and strict CPU limits. Online physics-inversion controllers face three tensions: scale-dependent thermal identification with overnight drift and tail errors, *state absorption* where adaptive filters hide departures, and tank-inertia-limited morning preheating under uncertain arrivals. We resolve these tensions using three online modules plus a separate physics hygiene layer, with zero offline black-box tuning. First, excitation-gated two-state Bayesian model averaging pairs with asymmetric adaptive conformal safety margins to prevent drift and bound tail risk. Second, an isolated high-pass shadow observer preserves departure signals alongside sequential holiday confirmation and bounded room relaxation. Third, a per-air-handling-unit morning recovery scheduler models boiler water inertia and stochastic arrival risk. Our controller reaches $0.00920$ Round 2 public leaderboard loss, $3.46\%$ below the open-source base ($0.00953$) and $2.75\%$ below offline evolutionary tuning ($0.00946$). It sweeps 12 of 12 unseen out-of-distribution test buildings at $-5.50\%$ aggregate loss, while evolutionary tuning regresses $+0.49\%$. On extreme-scale stress buildings, it beats evolutionary tuning 6 of 6 ($-4.81\%$) and the base controller 5 of 6 ($-2.96\%$). Multi-seed trials maintain $99.94\%$ departure precision with $40.2\%$ afternoon recall, and development-suite loss stays $0.92\%$ below the unconstrained base under a $277.15\text{ K}$ freeze-protection floor.

