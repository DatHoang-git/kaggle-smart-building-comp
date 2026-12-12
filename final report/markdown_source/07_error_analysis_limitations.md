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

## 7. Error Analysis, Limitations, and Conclusion

### 7.1 Where the controller fails

**Cooling in Phoenix.** The only Stress-6 regression occurred in a compact Phoenix building where morning heating remained off. Of 896 released zone-steps, 46 still had occupants. The rise in comfort cost outweighed energy and carbon savings, increasing total loss by 3.20% relative to [10]. The episode exposes a local failure that pooled precision obscures. It does not establish how much of the discomfort came from incorrect releases.

**Cold starts.** ==An early scheduler tried to have rooms warm by opening regardless of when people arrived. In the Fairbanks diagnostic building, it reduced discomfort but consumed enough extra energy to raise total loss. A second prototype allowed heating to start at opening and assumed immediate boiler response. The two failure modes motivate scoring both preheating costs and the risk of late recovery (Appendix C.2).==

### 7.2 Limitations and Broader Impact

==**Scope of the evidence.** OOD-12 and Stress-6 vary layouts under familiar weather, and we inspected both during development. The sign tests describe paired outcomes on these buildings. An independent estimate of generalization would require new buildings and weather after fixing the controller. Stress-6 also pairs each climate with only one size group, so it cannot separate size from climate effects.==

==**What the comparisons leave open.** The cumulative ablation estimates the value of each change given its predecessors. A separate test removing each module from the final controller would reveal whether the ordering affects those estimates. Likewise, three occupancy seeds per scenario probe variation in arrivals and departures, while the Minneapolis check tests a different building.==

**Deployment.** ==An average over occupants can conceal recurring discomfort in one room. Vacant rooms incur no comfort penalty at all. A deployment would need room-level monitoring and independent freeze protection. Appendix C.2 reports a separate run with an overnight setpoint floor.==
