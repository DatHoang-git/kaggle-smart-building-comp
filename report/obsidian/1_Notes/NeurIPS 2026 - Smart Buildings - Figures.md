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

**Three contributions to heat-balance control.** **C1** gates updates by channel activity $\chi_i$, clips and smooths $\tilde w_2$ to obtain $w_2$, and calibrates margins for $s\in\{\mathrm{lo},\mathrm{hi}\}$. **C2** scores departures using a separate observer with thermal sensitivity $S^{\mathrm{sh}}$. The empty-day test sets a wait of $d$ steps, clipped to 6–36. The 5 K setback applies to vacated zones. **C3** minimizes rollout energy cost $\hat E$ plus arrival-weighted discomfort costs $L_u$ over feasible leads $\ell$ and profiles $\mu$.
