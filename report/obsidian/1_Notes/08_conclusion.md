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

### 7.3 Conclusion

We extended online heat-balance HVAC control [10] with three lightweight online adaptation modules and a separately evaluated physics hygiene layer, without offline black-box tuning. Our findings highlight three general design principles for zero-shot physical control under partial observability. First, combining simple and excitation-gated richer thermal models with asymmetric quantile safety bounds resolves the room-size bias-variance trade-off without overnight parameter drift. Second, separating fast disturbance sensing from adaptive state estimation prevents state absorption during rare event detection. Third, explicit plant-inertia and arrival-risk rollouts avoid the saturation traps of myopic preheating rules.

Relative to base [10], our full controller cuts Round 2 public leaderboard loss from $0.00953$ to $0.00920$ ($-3.46\%$) and improves all 12 unseen OOD-12 buildings ($-5.50\%$ aggregate). More broadly, our evaluation shows that offline constant tuning can gain on a public leaderboard while regressing on unseen buildings. Rigorous held-out testing across building scales and occupancy seeds, calibrated against a measured switching-noise floor, is therefore essential. Appendix C provides complete hyperparameters, building hashes, and per-building results for reproducibility.
