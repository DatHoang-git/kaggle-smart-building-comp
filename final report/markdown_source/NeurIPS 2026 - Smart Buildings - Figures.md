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

![Thermal estimation, departure detection and morning recovery feed the heat-balance dispatcher](assets/neurips2026_hvac_fig2_architecture.png)

**Figure 2. From observations to HVAC commands.** C1 supplies the dispatcher and the morning planner (C3) with a shared thermal model. C2 uses a separate observer to detect departures. The arrows show the main dependencies, with representative quantities on each path. The residual trace illustrates a departure.

## Figure 3. OOD-12 Diagnostics & Transfer

[[06_results|Results]]

![[3_Assets/neurips2026_hvac_fig3_diagnostics.png]]

**OOD-12 forecast diagnostics and zero-shot transfer.** **(a)** Mean one-step root mean squared error (RMSE, K) across the smallest and largest thirds of OOD-12 zones for each configuration (realized trajectories differ, so the comparison does not isolate gating). **(b)** Per-building OOD-12 relative loss change ($\Delta\%$ versus base [10]) for offline CMA-ES [12] versus our Full Controller across all 12 unseen buildings.
