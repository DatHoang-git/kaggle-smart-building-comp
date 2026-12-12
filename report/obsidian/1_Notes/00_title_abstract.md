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

Zero-shot commercial heating, ventilation, and air-conditioning (HVAC) control must generalize across unseen buildings and climates under partial observability, lagged telemetry, and tight CPU limits. Asymmetric comfort penalties heavily amplify thermal modeling and sensing errors. Online physics-inversion controllers face three tensions: scale-dependent zone modeling with overnight drift and heavy-tailed errors, *state absorption* where adaptive filters mask occupant departures, and boiler-lagged morning preheating under uncertain arrivals. We extend an open-source heat-balance baseline with three online modules and a separate layer of routine physical refinements (physics hygiene), using zero offline black-box tuning. First, online Bayesian model averaging blends one-state and excitation-gated two-state models alongside asymmetric conformal margins to curb drift and tail risk. Second, an isolated high-pass shadow observer preserves departure signals, paired with empty-holiday confirmation and a $5\text{ K}$ setback on vacated rooms. Third, a per-AHU morning recovery scheduler models hot-water tank inertia and stochastic arrival risk. On the NeurIPS 2026 Smart Buildings Challenge Round 2 public leaderboard, our controller achieves $0.00920$ loss, beating the open-source heat-balance baseline ($0.00953$, $-3.46\%$) and offline evolutionary tuning ($0.00946$, $-2.75\%$). Relative to the baseline, it improves all 12 unseen out-of-distribution buildings by $5.50\%$ aggregate loss at $6.44\text{ ms/step}$ mean latency, whereas evolutionary tuning degrades by $+0.49\%$. On extreme-scale stress buildings, it outperforms evolutionary tuning on 6 of 6 ($-4.81\%$) and the baseline on 5 of 6 ($-2.96\%$). Multi-seed occupancy trials retain $99.94\%$ departure precision with $40.2\%$ departure recall. Under a $277.15\text{ K}$ ($4^\circ\text{C}$) freeze-protection floor, development-suite loss stays $0.92\%$ below the unconstrained baseline.
