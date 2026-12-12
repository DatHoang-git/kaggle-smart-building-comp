---
created: 2026-12-12
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
status: draft
tags:
  - report
  - smart_buildings
---

# Smart Buildings | NeurIPS 2026

## Figure 1. Introduction

[[01_introduction|Introduction]]

![[3_Assets/neurips2026_hvac_fig1_introduction.png]]

**Where heat-balance control can fail.** Panels (a) and (c) illustrate limitations of the zone model and preheating rule in [10]. Panel (b) shows how sharing an adaptive estimator across control and sensing can mask departures. The proposed changes appear below each schematic example.

## Figure 2. Method

[[04_method|Method]]

![[3_Assets/neurips2026_hvac_fig2_architecture.png]]

**Three contributions to heat-balance control.** **C1** gates RLS gain $K^{\mathrm{rls}}_d$ by channel activity $\chi_d$, smooths two-state weight $\tilde w_2$ into $w_2$, and calibrates asymmetric margins $(B^{\mathrm{lo}}, B^{\mathrm{hi}})$. **C2** scores departures using an isolated high-pass shadow observer ($\alpha_{\mathrm{hp}} = 0.80$). The empty-day test sets a wait of $L_{\mathrm{hol}}$ steps (clipped to 6–36), and vacated zones use a $5\text{ K}$ setback. **C3** minimizes rollout energy $\hat E$ plus arrival-weighted discomfort $L_u$ over feasible leads $\ell$ and profiles $\mu$.

## Figure 3. OOD-12 Diagnostics & Transfer

[[06_results|Results]]

![[3_Assets/neurips2026_hvac_fig3_diagnostics.png]]

**OOD-12 forecast diagnostics and zero-shot transfer.** **(a)** Mean one-step root mean squared error (RMSE, K) across the smallest and largest thirds of OOD-12 zones before and after Joseph gating. **(b)** Per-building OOD-12 relative loss change ($\Delta\%$ versus base [10]) for offline CMA-ES [12] versus our Full Controller across all 12 unseen buildings.
