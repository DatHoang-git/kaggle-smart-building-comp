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

## 5. Experimental Setup

**Building and weather scenarios.** ==We constructed the local evaluations with the Smart Buildings Challenge starter kit [2, 3]. Development (Dev) pairs three supplied floor plans with six weather traces to form six scenarios. We reused those traces with generated buildings. The out-of-distribution suite (OOD-12) pairs two new buildings with each trace. Stress-6 uses one per trace, comprising three compact and three large buildings. Both suites informed configuration selection and serve as validation sets. Appendix A lists the exact pairings.==

==**Comparisons.** To test what adaptation adds beyond weather-dependent tuning, we compare the heat-balance baseline [10], its CMA-ES variant [12] and our extensions. The local runs in Tables 1–3 allow overnight temperature drift. We match building, weather and occupancy seed across controllers.==

==We compute percentage changes from unrounded mean losses. Negative values favor the candidate. We use [10] as the reference unless Table 2 specifies the preceding configuration. Two-sided sign tests exclude changes within 0.01% as ties.==

**Departure detection.** ==Table 3 repeats three Dev scenarios with three occupancy seeds each. We separately compare the two early detectors on a separate generated building under the Minneapolis trace. For each room and five-minute step (a zone-step), the evaluator checks whether the controller relaxed temperature limits and whether the room was empty.== ==Precision asks how often a released room was actually empty.== ==Afternoon recall asks how often the controller released an empty room from 13:00 onward while others were still in the building.== ==Both metrics use scheduled hours. The recall restriction excludes whole-building shutdowns, which require no room-level inference.==
