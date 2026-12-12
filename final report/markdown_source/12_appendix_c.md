---
created: 2026-12-11
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
status: draft
tags:
  - report
  - smart_buildings
  - appendix
---

## Appendix C. ==Which observations support the conclusions?==

### C.1 ==What drives the reduction in loss?==

==Table 5 compares every configuration with the same heat-balance baseline [10]. This distinguishes a shift in the comfort–energy trade-off from an improvement across all costs. Table 2 instead measures the change at each step.==

**Table 5. ==OOD-12 loss decomposition.==** ==Entries are percentage points of baseline mean loss, calculated before rounding. Negative entries reduce loss.==

| ==Controller== | ==Comfort== | ==Energy== | ==Carbon== | ==Total== |
| :--- | ---: | ---: | ---: | ---: |
| ==CMA-ES [12]== | ==+2.64== | ==−0.61== | ==−1.54== | ==+0.49== |
| ==C1 + C2== | ==−0.73== | ==−0.12== | ==−0.34== | ==−1.19== |
| ==Intermediate== | ==−0.63== | ==−0.76== | ==−0.59== | ==−1.97== |
| ==Intermediate + C3== | ==−5.23== | ==−0.24== | ==+0.36== | ==−5.11== |
| ==Full== | ==−5.30== | ==−0.40== | ==+0.21== | ==−5.50== |

==The operating adjustments save energy and carbon while giving up a small amount of comfort. Scheduling reverses that pattern. For the scheduling step, we divide the change in comfort cost by the mean total loss of Intermediate. Using the unrounded episode scores gives −4.70 percentage points on that scale.==

==To measure concentration, define $d_i$ as the loss of Intermediate minus the loss after adding C3 on building $i$. Fairbanks and Minneapolis together contribute $\sum_{i\in\mathrm{cold}}d_i/\sum_i d_i=88.2\%$, where the numerator includes the four buildings in those two cities. Both sums include regressions as negative contributions. Excluding these four buildings leaves a 1.12% reduction in mean loss across the remaining eight. This is a descriptive check after inspection.==

**Table 6. ==Sensitivity to aggregation on OOD-12.==** ==All changes are relative to [10]. The last two columns give the mean of individual percentage changes and its paired bootstrap interval. The interval applies only to that mean.==

| ==Controller== | ==Change in mean loss== | ==Mean change per building== | ==95% interval== |
| :--- | ---: | ---: | ---: |
| ==CMA-ES [12]== | ==+0.49%== | ==−0.07%== | ==[−1.60%, +1.49%]== |
| ==Intermediate== | ==−1.97%== | ==−2.98%== | ==[−5.02%, −1.45%]== |
| ==Full== | ==−5.50%== | ==−5.77%== | ==[−8.23%, −3.52%]== |

==We resample twelve paired buildings with replacement 10,000 times and report the 2.5th and 97.5th percentiles. The intervals follow the baseline comparison in== `research_plan/results/direction_b/analyze_v3.py` ==with random seed 0. They describe variation within this suite. Repeated weather traces and prior inspection of the suites limit population-level inference.==

### C.2 ==When can a better intermediate metric mislead?==

**Forecasting.** ==The two-state model's small-zone error in Figure 3a falls from 0.0482 to 0.0268 K between Early BMA and C1 + C2. The corresponding runs differ in control actions. The figure therefore compares realized trajectories and cannot isolate the effect of gating.==

**Departure detection.** ==With recovery disabled, raising the shadow rate from 0.50 to 0.80 increases correctly released afternoon zone-steps from 79,496 to 113,501 out of 278,372 eligible cases. Mean loss changes from 0.01713095 to 0.01713005. In the separate Minneapolis check, the one-state detector in Early BMA misses all 75,657 eligible cases. The blended detector correctly identifies 304 of them. Across all scheduled hours it releases 397 zone-steps, 319 correctly. These different denominators explain why its precision can reach 80.4% despite very low afternoon recall.==

**Morning recovery.** ==In the Fairbanks diagnostic, a prototype that searched for the latest feasible start reduced discomfort by 91.06% relative to [10]. Its total loss nevertheless rose from 0.05551 to 0.05922. Another prototype ignored tank warm-up and allowed a zero lead on cold days. Its loss reached 0.06639. These prototypes motivate scoring both energy and late recovery, but they differ in several settings and cannot isolate individual design choices.==

**Overnight protection.** ==Enforcing an unoccupied lower target of 277.15 K raises Full's development loss from 0.01509 to 0.01540. A setpoint alone cannot guarantee a minimum physical temperature. In the main simulations the controller averaged 6.44 ms per step on OOD-12 and 7.90 ms on Stress-6. The nine-hour budget covers both simulation and control over 259,200 steps, equivalent to 125 ms per step on average.==
