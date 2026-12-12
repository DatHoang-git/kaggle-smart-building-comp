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

### 7.1 Failure Anatomy and Rejected Hypotheses

**Failure anatomy.** Early morning recovery prototypes failed in three distinct ways, detailed in Appendix B. First, a two-state bisection scheduler cut Fairbanks diagnostic comfort loss sharply, yet raised total loss by $+8.86\%$ and spiked latency to $438.8\text{ ms}$. Second, omitting boiler warm-up lag or allowing zero-preheat starts on cold mornings raised loss relative to base [10] by $+7.89\%$ on the development suite and $+19.60\%$ on the Fairbanks diagnostic building. Third, unguarded scheduling on cooling days degraded development-suite Phoenix ($+1.85\%$) and Singapore ($+2.42\%$) versus Modules 1+2 + Hygiene. Adding tank inertia, cold-start guards, and the cooling fallback eliminated every recovery-induced regression. On Stress-6, our sole loss against base ($+3.20\%$) occurs on a compact cooling-only Phoenix building where recovery stays off. There, $+3.93\text{ pp}$ comfort loss, amplified by $46$ false releases out of $896$ released zone-steps, outweighs $-0.73\text{ pp}$ energy and carbon savings. Even there, our controller beats offline CMA-ES ($+8.36\%$), whose worst Stress-6 error reaches $+12.52\%$ on Denver [12]. Appendix A proves that CMA-ES locks mild-weather preheating to a rigid $44.75\text{ min}$ window, explaining its OOD comfort losses.

**Rejected hypotheses.** Four late-stage refinements stayed within switching noise and were excluded; Appendix B provides the full 19-experiment ledger. Lagged heating inputs changed development loss by only $-0.01\%$ over Joseph gating because $T_{m,z,t}$ already captures thermal lag. Widening cold release from $5.0\text{ K}$ to $7.0\text{ K}$ gave negligible gain ($-0.008\%$ with lower precision) past the quadratic penalty knee. Against Modules 1+2 + Hygiene, looser conformal risk ($\alpha_{\text{aci}} = 0.07$, without the $\sigma_{\text{BMA},z,t}$ floor) and outdoor-scaled boiler water shifted development loss by only $-0.03\%$ and $-0.04\%$.

### 7.2 Limitations and Broader Impact

Four technical limits bound our controller. First, Module 3 targets heating mornings and falls back to the base linear ramp on mild and hot days; pre-cooling rollout scheduling remains open. Second, departure attribution requires all-or-nothing integer rounding across all zones with a zero-gray-zone veto, frequently rejecting simultaneous multi-occupant exits and capping OOD-12 afternoon recall at $18.7\%$. Third, infrequent recovery rollouts create latency peaks of $53.9\text{ ms}$ on OOD-12 and $90.5\text{ ms}$ on the 65-zone Minneapolis stress building, versus $38.2\text{ ms}$ on the 78-zone Singapore stress building. While well below the $125\text{ ms/step}$ budget, these peaks narrow headroom for buildings exceeding 100 zones under hard per-step deadlines. Fourth, benchmark rewards omit freeze protection and inter-zone comfort equity, so field deployment requires independent hardware safety interlocks alongside adaptive control. On broader impact, reliable zero-shot HVAC control can reduce operational carbon emissions across commercial building stock without costly site-specific modeling.
