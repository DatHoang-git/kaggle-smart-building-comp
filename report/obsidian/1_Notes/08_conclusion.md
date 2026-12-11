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

## 8. Conclusion

We addressed zero-shot building control through three structured online modules and a separate physics hygiene layer, without any offline black-box tuning. Excitation-gated Bayesian model averaging with asymmetric conformal margins resolves thermal scale bias-variance and heavy-tailed risk across diverse zones. An isolated high-pass shadow observer prevents state absorption during occupancy departure attribution, while tank-inertia-aware rollout scheduling coordinates morning recovery under stochastic arrivals.

Across all locked evaluations, this unified design reduces Round 2 public leaderboard loss to $0.00920$ ($3.46\%$ below the base controller [10] and $2.75\%$ below offline CMA-ES [12]). It sweeps all twelve unseen OOD-12 buildings at $-5.50\%$ aggregate loss and sweeps all six Stress-6 buildings at $-4.81\%$ against offline CMA-ES. Multi-seed occupancy trials confirm $99.94\%$ departure precision with $40.2\%$ afternoon recall, and development-suite freeze protection ($277.15\text{ K}$) still achieves $0.92\%$ lower loss than the unconstrained base controller.

These findings demonstrate that physics-grounded online adaptation outperforms offline constant tuning when evaluated rigorously across unseen buildings, extreme scales, and multiple seeds against a measured switching-noise floor. Complete hyperparameters, cryptographic SHA-256 building hashes, and per-building logs in Appendix C support full experimental reproducibility.
