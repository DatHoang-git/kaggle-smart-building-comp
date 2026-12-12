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

==A heating, ventilation and air-conditioning (HVAC) controller must decide which rooms to heat and when to start without prior calibration in a new building. In the Smart Buildings Challenge, delayed temperatures and a single building-wide headcount leave both heat stored in the structure and room occupancy unobserved. We extend a heat-balance controller by adapting each room's thermal model, detecting departures with a separate observer and planning morning heating around boiler warm-up and likely arrivals. We evaluate the complete controller, including three operating adjustments, on generated buildings under six familiar weather traces. Relative to the original controller, mean loss falls by 5.50% across twelve buildings and by 2.96% across six buildings selected for extreme size. Scheduling accounts for the largest incremental reduction in our ablation sequence, concentrated in cold climates. With scheduling disabled, faster observer updates recover more empty rooms but barely change mean loss. These results distinguish improvements in sensing from improvements in control.==
