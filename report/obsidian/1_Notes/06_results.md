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

### 6.1 Offline Tuning versus Online Structured Adaptation

Table 1 compares public baselines and our incremental controllers across four benchmarks of increasing transfer difficulty. For scale context, starter-kit PI [2, 3] scores $0.07414$ on the public LB ($0.11658$ development), and the causal adaptive physics controller [11] scores $0.00994$ ($0.01585$ development). All $\Delta\%$ values are measured against base [10].

**Table 1:** Cross-benchmark results on Round 2 public LB (30 hidden episodes), development suite ($n = 6$), OOD-12 ($n = 12$), and Stress-6 ($n = 6$). $\Delta\%$ is relative to base [10]; $|Z|_{A_0} = |\Delta\%| / 0.325\%$ on OOD-12; latency is OOD-12 mean ms/step.

| Controller | Public LB | Dev suite | OOD-12 Score ($\Delta\%$) | OOD-12 W/T/L ($|Z|_{A_0}$) | Stress-6 Score ($\Delta\%$) | Stress-6 W/T/L | ms/step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base controller [10] | 0.00953 | 0.01555 | 0.02620 ($+0.00\%$) | 0/12/0 (0.00) | 0.01577 ($+0.00\%$) | 0/6/0 | 4.52 |
| Switching-noise null ($A_0$) | -- | -- | 0.02622 ($+0.10\%$) | 1/9/2 (0.29) | -- | -- | 4.60 |
| Offline CMA-ES baseline [12] | 0.00946 | 0.01543 | 0.02633 ($+0.49\%$) | 7/0/5 (1.52) | 0.01607 ($+1.94\%$) | 4/0/2 | 2.75 |
| Early BMA + shadow (no gating/ACI) | 0.00953 | 0.01553 | 0.02600 ($-0.77\%$) | 9/0/3 (2.36) | -- | -- | 3.73 |
| Modules 1+2 (no Hygiene) | -- | -- | 0.02589 ($-1.19\%$) | 11/0/1 (3.65) | -- | -- | 4.28 |
| Modules 1+2 + Hygiene | 0.00941 | 0.01530 | 0.02568 ($-1.97\%$) | 12/0/0 (6.06) | 0.01540 ($-2.30\%$) | 5/0/1 | 6.11 |
| **Full Controller (Modules 1–3 + Hygiene)** | **0.00920** | **0.01509** | **0.02476 ($-5.50\%$)** | **12/0/0 (16.91)** | **0.01530 ($-2.96\%$)** | **5/0/1** | **6.44** |

Four clear findings emerge. First, offline evolutionary tuning overfits training buildings. CMA-ES [12] cuts development loss by $-0.72\%$ and LB loss by $-0.73\%$, yet degrades OOD-12 by $+0.49\%$ ($95\%$ CI $[-1.60\%, +1.44\%]$, worst $+5.42\%$). It saves energy ($-0.61\text{ pp}$) and carbon ($-1.54\text{ pp}$) by tightening buffers, but raises aggregate comfort loss by $+2.64\text{ pp}$, worsening comfort on all 12 buildings. On Stress-6, regression widens to $+1.94\%$ (worst $+12.52\%$, comfort $+3.74\text{ pp}$).

Second, online BMA outperforms static blends, and excitation gating makes OOD gains statistically significant. Without gating, early BMA ($-0.77\%$) beats fixed $50/50$ ($-0.65\%$, $8/1/3$) and static area-prior ($-0.35\%$, $9/1/2$) blends, as detailed in Appendix C. Adding Joseph gating, conformal margins, and occupancy safeguards (Modules 1+2 without Hygiene) reaches $11/0/1$ on OOD-12 ($95\%$ CI $[-2.30\%, -0.51\%]$, $p_{\text{sign}} = 0.0063$). It reduces comfort ($-0.73\text{ pp}$), energy ($-0.12\text{ pp}$), and carbon ($-0.34\text{ pp}$) simultaneously.

Third, adding the separate physics hygiene layer beats offline tuning everywhere without offline calibration. On OOD-12, Modules 1+2 with Hygiene improves all 12 buildings ($95\%$ CI $[-5.01\%, -1.44\%]$, $p_{\text{sign}} = 0.0005$, worst $-0.21\%$). Against CMA-ES, it wins $10/0/2$ on OOD-12 ($-2.45\%$, $p_{\text{sign}} = 0.0386$) and $6/0/0$ on Stress-6 ($-4.16\%$, $p_{\text{sign}} = 0.0312$).

Fourth, adding Module 3 and high-pass sensing ($\alpha_{\text{hp}} = 0.80$) yields the largest transfer jump. Our Full Controller cuts LB loss by $3.46\%$ over base and $2.75\%$ over CMA-ES ($4.7\times$ the CMA-ES gain). On OOD-12, it improves all 12 buildings ($95\%$ CI $[-8.22\%, -3.56\%]$, $p_{\text{sign}} = 0.0005$, worst $-0.80\%$). This gain comes from $-5.30\text{ pp}$ comfort and $-0.40\text{ pp}$ energy reductions ($+0.21\text{ pp}$ carbon). Against CMA-ES, it wins $12/0/0$ on OOD-12 ($-5.96\%$, $|Z|_{A_0} = 18.34$) and $6/0/0$ on Stress-6 ($-4.81\%$, $p_{\text{sign}} = 0.0312$, worst $-0.41\%$). Mean latency stays low at $6.44\text{ ms/step}$ on OOD-12 and $7.90\text{ ms/step}$ on Stress-6. Under Track 2 freeze protection ($277.15\text{ K}$), the Full Controller reaches $0.01540$ on the development suite ($-0.92\%$ versus unconstrained base), still beating unconstrained CMA-ES ($0.01543$).

### 6.2 Module-Level Ablations

Table 2 separates core algorithmic modules from physics hygiene across the development suite, the Fairbanks diagnostic building, and OOD-12.

**Table 2:** Standalone and cumulative ablations on the development suite ($n = 6$), Fairbanks diagnostic building, and OOD-12 ($n = 12$). Asterisked W/T/L counts compare against Joseph gating; all others compare against base [10].

| Configuration | Dev Score ($\Delta\%$) | Dev W/T/L | Cold diag. $\Delta\%$ | OOD-12 Score ($\Delta\%$) | OOD-12 W/T/L |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base controller [10] | 0.01555 ($+0.00\%$) | -- | $+0.00\%$ | 0.02620 ($+0.00\%$) | 0/12/0 |
| Early BMA + shadow (no gating/ACI) | 0.01553 ($-0.10\%$) | -- | -- | 0.02600 ($-0.77\%$) | 9/0/3 |
| + Joseph-form per-channel gating | 0.01545 ($-0.58\%$) | 5/0/1 | $-0.11\%$ | -- | -- |
| *Standalone over Joseph gating:* | | | | | |
| + Online ACI + $70\text{ W}$ directional margins | 0.01538 ($-1.07\%$) | 6/0/0* | -- | -- | -- |
| + Binomial holiday test + $5.0\text{ K}$ release | 0.01543 ($-0.73\%$) | 4/2/0* | -- | -- | -- |
| + Hygiene: electric weight + evening trim | 0.01543 ($-0.76\%$) | 6/0/0* | -- | -- | -- |
| + Hygiene: guarded night flush | 0.01542 ($-0.78\%$) | 3/3/0* | -- | -- | -- |
| *Cumulative integration:* | | | | | |
| Modules 1+2 + Hygiene | 0.01530 ($-1.58\%$) | 6/0/0 | $-0.76\%$ | 0.02568 ($-1.97\%$) | 12/0/0 |
| + Morning Recovery Scheduler (Module 3) | 0.01510 ($-2.88\%$) | 6/0/0 | $-2.36\%$ | 0.02486 ($-5.11\%$) | 12/0/0 |
| **+ High-Pass Shadow ($\alpha_{\text{hp}} = 0.80$, Full)** | **0.01509 ($-2.94\%$)** | **6/0/0** | **$-2.19\%$** | **0.02476 ($-5.50\%$)** | **12/0/0** |

Eliminating overnight drift is foundational: Joseph gating alone cuts development comfort loss by $-0.28\text{ pp}$ and raises development gain from $-0.10\%$ to $-0.58\%$. Standalone over Joseph gating, every component adds positive, nearly additive savings ($-1.00\%$ combined versus $-1.03\%$ standalone sum). Online ACI with $70\text{ W}$ directional margins gives the largest single step ($-0.50\%$ over Joseph, $6/0/0$), beating CMA-ES alone. Adding Module 3 deepens OOD-12 comfort savings from $-0.63\text{ pp}$ to $-5.23\text{ pp}$, while its cooling fallback prevents regressions across all four hot OOD-12 buildings. Raising the shadow rate to $\alpha_{\text{hp}} = 0.80$ lifts OOD-12 recall from $7.9\%$ to $18.7\%$ and SNR from $9.17$ to $11.86$, completing the $-5.50\%$ gain.

### 6.3 Scale-Adaptive Forecasting and Multi-Seed State Absorption

Figure 2 diagnoses one-step forecast accuracy by zone size alongside per-building OOD-12 generalization against offline CMA-ES.

![Figure 2: OOD-12 one-step forecast error by zone size and per-building OOD-12 transfer comparison](figures/fig3_diagnostics.png)

```text
 (a) OOD-12 1-STEP RMSE BY ZONE SIZE (K)    (b) OOD-12 PER-BUILDING DELTA vs BASE (%)
 Smallest 1/3        | Largest 1/3          Climate (2 bldgs) | Offline CMA-ES | Full Controller
 No gate: j=1 0.0395 | j=1 0.0183           Fairbanks         | +1.43 / -0.64  | -11.83 / -2.41
          j=2 0.0482 | j=2 0.0156           Minneapolis       | -0.80 / +0.78  |  -4.17 / -8.70
          BMA 0.0337 | BMA 0.0122           Denver            | -6.01 / -1.51  |  -9.05 / -4.54
 Gated:   j=2 0.0268 | j=2 0.0146           Atlanta           | -0.37 / -2.83  | -14.14 / -6.54
          BMA 0.0263 | BMA 0.0115           Phoenix           | +5.42 / +1.53  |  -0.80 / -2.59
 (Overall BMA: 0.0233 -> 0.0190 K)          Singapore         | -0.48 / +2.64  |  -3.55 / -0.95
```

**Figure 2:** OOD-12 diagnostics. (a) Mean one-step root mean squared error (RMSE, K) by zone size before and after Joseph gating. (b) Per-building OOD-12 relative loss change ($\Delta\%$ versus base [10]) for offline CMA-ES [12] versus our Full Controller across all twelve unseen buildings.

OOD-12 forecast errors verify both the scale trade-off and Joseph gating. Without gating, overnight drift degrades $j = 2$ on small zones ($0.0482\text{ K}$ versus $0.0395\text{ K}$ for $j = 1$). On large zones, thermal mass dominates and $j = 2$ beats $j = 1$ ($0.0156\text{ K}$ versus $0.0183\text{ K}$). Online BMA raises large-zone $w_2$ to $0.392$ (versus $0.215$ static area prior), cutting overall RMSE to $0.0233\text{ K}$ ($0.0252\text{ K}$ static 50/50). Joseph gating cuts small-zone $j = 2$ error by $44\%$ to $0.0268\text{ K}$ and lowers BMA RMSE to $0.0190\text{ K}$ (mean $w_2 = 0.447$). Under the Full Controller, steeper preheat ramps raise $j = 1$ error to $0.0397\text{ K}$. Meanwhile, $j = 2$ tracks them at $0.0227\text{ K}$, and BMA shifts mean $w_2$ to $0.503$.

Table 3 quantifies state absorption across three development scenarios and three occupancy seeds ($n = 9$) by varying only the detector's observer source.

**Table 3:** Multi-seed occupancy coupling matrix ($3$ scenarios $\times 3$ seeds, $n = 9$). $p_{\text{sign}}$ tests against $j = 1 \to j = 1$ (base); intermediate shadow ablations appear in Appendix C.

| Control $\to$ Detector | Score | $\Delta\%$ vs base | W/T/L ($p_{\text{sign}}$) | Precision | Recall | SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $j = 1 \to j = 1$ (base) | 0.01738 | $+0.00\%$ | 0/9/0 (1.0000) | 100.00% | 26.7% | 14.24 |
| $j = 2 \to j = 2$ (coupled) | 0.01743 | $+0.28\%$ | 0/0/9 (0.0039) | 99.59% | 11.2% | 6.60 |
| $\text{BMA} \to j = 2$ (coupled) | 0.01740 | $+0.11\%$ | 1/1/7 (0.0703) | 99.55% | 11.3% | 6.56 |
| $\text{BMA} \to \text{BMA}$ (coupled) | 0.01738 | $-0.00\%$ | 4/0/5 (1.0000) | 99.90% | 22.0% | 10.89 |
| Modules 1+2 + Hygiene $\to$ shadow | 0.01713 | $-1.44\%$ | 9/0/0 (0.0039) | 99.94% | 28.6% | 16.15 |
| **Full Controller $\to$ high-pass shadow ($\alpha_{\text{hp}} = 0.80$)** | **0.01683** | **$-3.19\%$** | **9/0/0 (0.0039)** | **99.94%** | **40.2%** | **21.97** |

Coupling sensing to $j = 2$ halves SNR and recall and loses all nine runs. Coupled $\text{BMA} \to \text{BMA}$ looks neutral in-distribution, yet fails out of distribution. Across three seeds on an unseen Minneapolis building, its precision drops to $80.4\%$ (roughly one false release in five). Isolating sensing on the shadow observer restores zero false alarms on that building ($-0.16\%$ loss). High-pass tracking ($\alpha_{\text{hp}} = 0.80$) lifts multi-seed recall to $40.2\%$ and SNR to $21.97$ at $99.94\%$ precision ($111{,}847 / 111{,}912$ zone-steps). This profile transfers cleanly, keeping $99.57\%$ precision with $18.7\%$ recall on OOD-12 and $99.48\%$ precision with $17.5\%$ recall on Stress-6.
