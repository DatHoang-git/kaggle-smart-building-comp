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

## 6. Results

### 6.1 ==Does the public ranking persist across building layouts?==

==Our controller (Full) has the lowest mean loss in each column of Table 1. Choosing between the two baselines by public or development score would favor CMA-ES [12]. On both sets of generated buildings, the original heat-balance controller [10] has lower mean loss.==

**Table 1. Mean episode loss (lower is better).** ==Public is the Round 2 leaderboard. Dev, OOD-12 and Stress-6 are the local suites in Section 5. Intermediate includes C1, C2 at rate 0.50 and the operating adjustments. Full adds C3 and raises the rate to 0.80.==

| Controller        |      Public |         Dev |      OOD-12 |    Stress-6 |
| :---------------- | ----------: | ----------: | ----------: | ----------: |
| Heat balance [10] |     0.00953 |     0.01555 |     0.02620 |     0.01577 |
| CMA-ES [12]       |     0.00946 |     0.01543 |     0.02633 |     0.01607 |
| Intermediate      |     0.00941 |     0.01530 |     0.02568 |     0.01540 |
| **Full**          | **0.00920** | **0.01509** | **0.02476** | **0.01530** |

==Why does the ranking reverse? CMA-ES lowers loss in seven of== ==the twelve buildings generated for OOD-12.== ==Averaging each building's percentage change gives a 0.07% improvement. Averaging losses first gives more weight to buildings with high baseline loss. The five regressions outweigh the seven gains under this measure, raising mean loss by 0.49%. This small reversal depends on aggregation (Appendix C.1).==

==Our improvement over [10] survives either calculation because loss falls in every OOD-12 building (Figure 3b, paired sign test $p=0.0005$). Better comfort accounts for 5.30 percentage points of the 5.50% reduction. The gain is primarily a comfort improvement. Carbon cost actually rises slightly.== ==On Stress-6, mean loss falls by 2.96% but one building regresses. Section 7 examines why aggregate performance can conceal a local failure.==

![One-step temperature errors and building-level loss changes on OOD-12](assets/neurips2026_hvac_fig3_diagnostics.png)

**Figure 3. Forecasting and control on OOD-12.** (a) Root mean squared residuals in the smallest and largest thirds of zones. Component errors precede the update. The blend uses weights updated with the current errors. (b) Building-level loss changes relative to [10]. Negative values favor the candidate.

### 6.2 Which changes improve closed-loop control?

**Forecast accuracy depends on zone size.** ==We first compare the one-state and two-state predictors on identical trajectories, before introducing channel gating and directional margins (Early BMA). The one-state model has lower error in small zones, while the two-state model performs better in large zones (Figure 3a). This reversal motivates combining models. The blended residual already uses the current observation to update its weights, so it cannot establish a forecasting advantage.==

==Adaptive weighting offers little additional improvement over equal weights here. Early BMA lowers OOD-12 loss by 0.77% relative to [10], compared with 0.65% for equal weights. Figure 3a also shows a 44% drop in small-zone two-state error in the later configuration. That comparison changes margins and release rules as well as gating, so it cannot tell us how much gating alone contributed.==

**Table 2. Cumulative ablation on OOD-12.** The first row compares with [10]. Each subsequent row compares with the row immediately above it. Wins count buildings with lower loss beyond the tie band. The final step changes only the shadow update rate.

| Configuration | Mean loss | Step change | Wins |
| :--- | ---: | ---: | ---: |
| C1 + C2, rate 0.50 | 0.02589 | −1.19% | 11/12 |
| ==+ Operating adjustments== | 0.02568 | −0.79% | 12/12 |
| + Recovery (C3) | 0.02486 | **−3.20%** | 9/12 |
| + Faster update (0.80) | **0.02476** | −0.41% | 10/12 |

**Where recovery helps.** ==In the sequence tested, scheduling produces the largest step in Table 2. The comfort term contributes a reduction of 4.70 percentage points relative to the intermediate controller. Higher combined energy and carbon costs leave a net reduction of 3.20%. Four buildings in Fairbanks and Minneapolis contribute 88% of the net savings (Appendix C.1). Across the other eight buildings, the mean reduction is 1.12%. The sign test for this step alone is inconclusive ($p=0.146$).==

### 6.3 Does a clearer departure signal reduce loss?

==Table 3 separates two questions. The first pair changes the source of the departure signal while keeping Early BMA in control. The second changes only the independent observer's update rate with morning recovery disabled. Comparing across pairs would confound the detector with other changes to the controller.==

**Table 3. Departure detection and control across three scenarios with three seeds each.** Precision and afternoon recall pool zone-steps. Recall excludes steps when the entire building is empty. Loss averages the nine episodes. Compare rows within each pair.

| Controller | Detector | Precision | Recall | Loss |
| :--- | :--- | ---: | ---: | ---: |
| Early BMA | Blended | 99.90% | 22.0% | 0.01738 |
| Early BMA | One-state | 99.67% | 26.2% | 0.01740 |
| Intermediate | Shadow 0.50 | 99.94% | 28.6% | 0.01713 |
| Intermediate | Shadow 0.80 | 99.97% | **40.8%** | 0.01713 |

==Using the one-state residual increases recall in development at a small cost in precision. In the separate Minneapolis check, it never releases a room across three seeds. Its precision is undefined and its recall is zero. The blended detector makes 78 errors in 397 released zone-steps. A comparison based only on false releases would reward the detector that never acts (Appendix C.2).==

==Faster shadow updates raise recall by about twelve percentage points while mean loss remains unchanged at the precision shown. One plausible explanation is that other rooms still require airflow from the same unit, leaving equipment commands unchanged. With recovery active on OOD-12, recall rises from 7.9% to 18.7%, yet loss falls by only 0.41%. Neither comparison supports using recall alone to choose a controller.==
