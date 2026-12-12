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

We presented a zero-shot commercial HVAC controller combining three online modules and a separate physics hygiene layer without offline black-box tuning. Excitation-gated two-state Bayesian model averaging with asymmetric conformal margins addresses scale bias-variance, overnight drift, and heavy-tailed risk. An isolated high-pass shadow observer prevents state absorption during departure detection, while tank-aware rollout scheduling coordinates morning recovery under stochastic arrivals.

This unified design lowers Round 2 public leaderboard loss to $0.00920$ and improves all twelve unseen OOD-12 buildings by $-5.50\%$. More broadly, our results show that offline constant tuning can gain on public leaderboards while regressing on unseen buildings. Rigorous held-out testing across scales, occupancy seeds, and a measured switching-noise floor is therefore essential. Appendix C provides complete hyperparameters, building hashes, and per-building logs for reproducibility.
