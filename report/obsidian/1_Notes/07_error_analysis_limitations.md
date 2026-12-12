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

## 7. Error Analysis and Limitations

**Recovery failure anatomy.** Early morning recovery prototypes failed sharply whenever they omitted boiler warm-up lag or allowed zero-preheat starts on cold mornings. Without tank inertia, late startups raised loss relative to base [10] by $+7.89\%$ on the development suite and $+19.60\%$ on the Fairbanks diagnostic building. Unguarded scheduling on cooling days also degraded Phoenix ($+1.85\%$) and Singapore ($+2.42\%$) versus Modules 1+2 with Hygiene. Adding tank inertia, cold-start guards, and the cooling fallback eliminated every regression. On Stress-6, our sole loss against base ($+3.20\%$) occurs on a compact cooling-only Phoenix building where recovery stays off. There, $+3.93\text{ pp}$ comfort loss, amplified by $46$ false releases out of $896$ released zone-steps, outweighs $-0.73\text{ pp}$ energy and carbon savings. Even there, our controller beats offline CMA-ES ($+8.36\%$), whose worst Stress-6 error reaches $+12.52\%$ on Denver [12].

**Rejected hypotheses.** Four refinements stayed within switching noise and were excluded; Appendix B provides the complete ledger. Lagged heating inputs changed development loss by only $-0.01\%$ over Joseph gating because $T_{m,z,t}$ already captures thermal lag. Widening cold release from $5.0\text{ K}$ to $7.0\text{ K}$ gave no net gain past the quadratic penalty knee. Against Modules 1+2 with Hygiene, looser conformal risk ($\alpha_{\text{aci}} = 0.07$, no variance floor) and outdoor-scaled boiler water shifted development loss by only $-0.03\%$ and $-0.04\%$. Appendix A also proves that CMA-ES locks mild-weather preheating to a rigid $44.75\text{ min}$ window, explaining its OOD comfort losses.

**Limitations and broader impact.** Four limits bound our controller. First, Module 3 targets heating mornings and skips hot days; pre-cooling rollout scheduling remains open. Second, departure attribution credits only isolated single-occupant drops per zone, missing simultaneous multi-occupant exits and capping OOD-12 afternoon recall at $18.7\%$. Third, infrequent recovery rollouts create latency peaks of $53.9\text{ ms}$ on OOD-12 and $90.5\text{ ms}$ on the 65-zone Minneapolis stress building. By contrast, the 78-zone cooling building peaks at $38.2\text{ ms}$. Fourth, benchmark rewards omit freeze protection and inter-zone comfort equity, so field deployment still requires independent hardware safety interlocks alongside adaptive control.
