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

We evaluate our controller against public baselines, static model blends, and incremental system variants across four benchmarks of increasing transfer difficulty. Table 2 summarizes performance on the Round 2 public leaderboard (30 hidden episodes), the six-scenario development suite, twelve unseen buildings (OOD-12), and six extreme-scale stress buildings (Stress-6). All losses are lower-is-better aggregates, and percentage changes $\Delta\%$ are measured relative to the open-source one-state base controller [10]. The starter-kit proportional-integral baseline [2, 3] reaches $0.07414$ on the public leaderboard, whereas physics-based dispatch controllers operate near $0.009$ to $0.010$.

**Table 2:** Cross-benchmark comparison on public leaderboard, development suite, OOD-12 ($n=12$), and Stress-6 ($n=6$). $\Delta\%$ is relative to base [10]; W/T/L counts wins, ties, and losses; $|z|_{A_0}$ divides OOD-12 $|\Delta\%|$ by $\sigma_{A_0}=0.325\%$; latency is OOD-12 mean ms/step.

| Controller | Public leaderboard | Dev suite | OOD-12 Score ($\Delta\%$) | OOD-12 W/T/L ($|z|_{A_0}$) | Stress-6 Score ($\Delta\%$) | Stress-6 W/T/L | ms/step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Causal adaptive physics [11] | 0.00994 | 0.01585 | --- | --- | --- | --- | --- |
| Base controller [10] | 0.00953 | 0.01555 | 0.02620 ($+0.00\%$) | 0/12/0 (0.00) | 0.01577 ($+0.00\%$) | 0/6/0 | 4.52 |
| Switching-noise null ($A_0$) | --- | --- | 0.02622 ($+0.10\%$) | 1/9/2 (0.29) | --- | --- | 4.60 |
| Offline CMA-ES baseline [12] | 0.00946 | 0.01543 | 0.02633 ($+0.49\%$) | 7/0/5 (1.52) | 0.01607 ($+1.94\%$) | 4/0/2 | 2.75 |
| Static 50/50 blend | --- | --- | 0.02603 ($-0.65\%$) | 8/1/3 (2.00) | --- | --- | 5.55 |
| Static area-prior blend | --- | --- | 0.02611 ($-0.35\%$) | 9/1/2 (1.09) | --- | --- | 5.03 |
| Early BMA + shadow prototype | 0.00953 | 0.01553 | 0.02600 ($-0.77\%$) | 9/0/3 (2.36) | --- | --- | 3.73 |
| Modules 1+2 (no Hygiene) | --- | --- | 0.02589 ($-1.19\%$) | 11/0/1 (3.65) | --- | --- | 4.28 |
| Modules 1+2 + Hygiene | 0.00941 | 0.01530 | 0.02568 ($-1.97\%$) | 12/0/0 (6.06) | 0.01540 ($-2.30\%$) | 5/0/1 | 6.11 |
| **Full Controller (Modules 1-3 + Hygiene)** | **0.00920** | **0.01509** | **0.02476 ($-5.50\%$)** | **12/0/0 (16.91)** | **0.01530 ($-2.96\%$)** | **5/0/1** | **6.44** |

Four clear empirical patterns emerge from Table 2. First, offline black-box tuning overfits training buildings and collapses under distribution shift. Offline CMA-ES [12] lowers development-suite loss by $-0.72\%$ and reaches $0.00946$ on the public leaderboard ($-0.73\%$ versus base). On OOD-12, however, the same tuned constants raise loss by $+0.49\%$ ($95\%$ CI $[-1.60\%, +1.44\%]$, $p_{\text{sign}} = 0.7744$), with worst-building regression at $+5.42\%$. Decomposing $\Delta\%$ into percentage-point (pp) contributions exposes the failure mode. CMA-ES saves energy ($-0.61\text{ pp}$) and carbon ($-1.54\text{ pp}$) by tightening buffers, yet worsens comfort by $+2.64\text{ pp}$ across all 12 buildings. On Stress-6, this regression widens to $+1.94\%$ (worst $+12.52\%$, comfort $+3.74\text{ pp}$).

Second, online structured model averaging outperforms static blending rules, and removing parameter drift turns point gains into significant wins. Even without drift gating, online BMA reaches $-0.77\%$ on OOD-12. That beats both a fixed $w_2 = 0.50$ blend ($-0.65\%$, $|z|_{A_0} = 2.00$) and a fixed floor-area-weighted $w_2$ prior ($-0.35\%$, $|z|_{A_0} = 1.09$). Adding Joseph-form per-channel gating, online conformal margins, and decoupled occupancy safeguards yields Modules 1+2 without Hygiene. That configuration achieves $-1.19\%$ on OOD-12 with an 11/0/1 record ($95\%$ CI $[-2.30\%, -0.51\%]$, $p_{\text{sign}} = 0.0063$, $|z|_{A_0} = 3.65$). It improves comfort ($-0.73\text{ pp}$), energy ($-0.12\text{ pp}$), and carbon ($-0.34\text{ pp}$) simultaneously.

Third, pairing Modules 1+2 with the attributed physics hygiene layer outperforms offline tuning everywhere without any offline calibration. On OOD-12, it sweeps all 12 buildings ($12/0/0$, $-1.97\%$, $95\%$ CI $[-5.01\%, -1.44\%]$, $p_{\text{sign}} = 0.0005$, $|z|_{A_0} = 6.06$). Every building improves (worst $-0.21\%$), lowering comfort ($-0.63\text{ pp}$), energy ($-0.76\text{ pp}$), and carbon ($-0.59\text{ pp}$). Against CMA-ES, it wins $10/0/2$ on OOD-12 ($-2.45\%$, $p_{\text{sign}} = 0.0386$) and sweeps Stress-6 $6/0/0$ ($-4.16\%$, $p_{\text{sign}} = 0.0312$, $|z|_{A_0} = 12.80$). On the public leaderboard, it reaches $0.00941$ ($-1.26\%$ versus base, $-0.53\%$ versus CMA-ES).

Fourth, adding the arrival-aware morning recovery scheduler (Module 3) and high-pass shadow sensing ($\alpha_{\text{hp}} = 0.80$) delivers a major leap. Our Full Controller reaches $0.00920$ on the public leaderboard, reducing loss by $3.46\%$ over base and $2.75\%$ over CMA-ES ($4.7\times$ the CMA-ES leaderboard gain). On OOD-12, it sweeps $12/0/0$ at $-5.50\%$ ($0.02476$, $95\%$ CI $[-8.22\%, -3.56\%]$, $p_{\text{sign}} = 0.0005$, $|z|_{A_0} = 16.91$). Its worst building still improves ($-0.80\%$), driven by a $-5.30\text{ pp}$ comfort gain ($-0.40\text{ pp}$ energy, $+0.21\text{ pp}$ carbon). Head-to-head against CMA-ES on OOD-12, it sweeps $12/0/0$ at $-5.96\%$ ($95\%$ CI $[-8.08\%, -3.68\%]$, $p_{\text{sign}} = 0.0005$, $|z|_{A_0} = 18.34$). On Stress-6, it reaches $-2.96\%$ versus base ($5/0/1$, $95\%$ CI $[-8.24\%, -0.66\%]$, worst $+3.20\%$, $|z|_{A_0} = 9.11$). Against CMA-ES on Stress-6, it sweeps $6/0/0$ at $-4.81\%$ ($95\%$ CI $[-11.09\%, -2.72\%]$, $p_{\text{sign}} = 0.0312$, worst $-0.41\%$). Mean step latency stays well within budget at $6.44\text{ ms/step}$ on OOD-12 (peak $53.9\text{ ms}$) and $7.90\text{ ms/step}$ on Stress-6 (peak $90.5\text{ ms}$).

We also verify Track 2 freeze protection, enforcing a hard minimum zone temperature of $277.15\text{ K}$ ($4^\circ\text{C}$) during unoccupied nights. On the development suite, adding this floor to Modules 1+2 + Hygiene narrows compliance cost to $+0.28\%$ ($0.01559$ versus unconstrained base $0.01555$) while lowering comfort loss by $-0.61\text{ pp}$. Under the exact same $277.15\text{ K}$ floor, the Full Controller achieves $0.01540$ ($-0.92\%$ versus unconstrained base), outperforming both the unconstrained base controller ($0.01555$) and unconstrained CMA-ES ($0.01543$).

### 6.2 Module-Level Ablations

Table 3 separates core algorithmic modules from domain hygiene through standalone and cumulative ablations across the development suite, the Fairbanks diagnostic building, and OOD-12.

**Table 3:** Standalone and cumulative module ablations on the development suite ($n=6$), Fairbanks diagnostic building, and OOD-12 ($n=12$). Standalone rows measure single additions over Joseph gating; cumulative rows build sequentially toward the Full Controller.

| Configuration | Dev suite Score ($\Delta\%$ vs base) | Dev W/T/L | Cold diagnostic $\Delta\%$ | OOD-12 Score ($\Delta\%$) | OOD-12 W/T/L |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base controller [10] | 0.01555 ($+0.00\%$) | --- | $+0.00\%$ | 0.02620 ($+0.00\%$) | 0/12/0 |
| Early BMA + shadow prototype | 0.01553 ($-0.10\%$) | --- | --- | 0.02600 ($-0.77\%$) | 9/0/3 |
| + Joseph-form per-channel gating | 0.01545 ($-0.58\%$) | 5/0/1 | $-0.11\%$ | --- | --- |
| *Standalone over Joseph gating:* | | | | | |
| + Online ACI + $70\text{ W}$ directional margins | 0.01538 ($-1.07\%$) | 6/0/0* | --- | --- | --- |
| + Binomial holiday test + $5.0\text{ K}$ cap | 0.01543 ($-0.73\%$) | 4/2/0* | --- | --- | --- |
| + Physics Hygiene: electric weight + boundary trim | 0.01543 ($-0.76\%$) | 6/0/0* | --- | --- | --- |
| + Physics Hygiene: guarded night flush | 0.01542 ($-0.78\%$) | 3/3/0* | --- | --- | --- |
| *Cumulative integration:* | | | | | |
| Modules 1+2 (no Hygiene) | --- | --- | --- | 0.02589 ($-1.19\%$) | 11/0/1 |
| Modules 1+2 + Hygiene | 0.01530 ($-1.58\%$) | 6/0/0 | $-0.76\%$ | 0.02568 ($-1.97\%$) | 12/0/0 |
| + Morning Recovery Scheduler (Module 3) | 0.01510 ($-2.88\%$) | 6/0/0 | $-2.36\%$ | 0.02486 ($-5.11\%$) | 12/0/0 |
| **+ High-Pass Shadow ($\alpha_{\text{hp}} = 0.80$, Full)** | **0.01509 ($-2.94\%$)** | **6/0/0** | **$-2.19\%$** | **0.02476 ($-5.50\%$)** | **12/0/0** |

*Note: Asterisked W/T/L counts in standalone rows are measured against Joseph-form per-channel gating; all other W/T/L counts are measured against the base controller.*

Eliminating overnight gain drift is the essential foundation for every downstream gain. Without per-channel gating, the early prototype improves the development suite by only $-0.10\%$. Freezing inactive channels overnight with Joseph covariance updates immediately improves development-suite loss to $-0.58\%$ ($-0.11\%$ on the Fairbanks diagnostic building) and cuts comfort loss by $-0.28\text{ pp}$.

Measured independently over Joseph gating, every module and hygiene refinement adds positive, nearly additive gains. Online adaptive conformal margins with $70\text{ W}$ directional shifts deliver the largest single jump. They reach $-1.07\%$ on the development suite ($-0.50\%$ over Joseph gating, $6/0/0$), beating CMA-ES ($-0.72\%$) alone. Adding the binomial holiday test and $5.0\text{ K}$ cliff cap adds $-0.15\%$ ($4/2/0$ versus Joseph, reaching $-0.73\%$). In the separate hygiene layer, aligning electric-to-gas weights with boundary trimming adds $-0.18\%$ ($6/0/0$, reaching $-0.76\%$). Guarded night flushing adds another $-0.20\%$ on warm climates ($3/3/0$, reaching $-0.78\%$). Combining Modules 1+2 with Hygiene yields $-1.58\%$ on the development suite ($6/0/0$, $-1.00\%$ over Joseph, matching the $-1.03\%$ standalone sum). It also cuts Fairbanks diagnostic loss by $-0.76\%$ and sweeps OOD-12 at $-1.97\%$ ($12/0/0$).

Adding the morning recovery scheduler produces the largest cross-building leap. On the development suite, it deepens total gain to $-2.88\%$ ($6/0/0$) and cuts Fairbanks diagnostic loss to $-2.36\%$. On OOD-12, it advances total improvement from $-1.97\%$ to $-5.11\%$ ($12/0/0$), deepening comfort savings from $-0.63\text{ pp}$ to $-5.23\text{ pp}$ versus base. The cooling-climate fallback prevents warm-weather overshoot (dissected in Section 7), neutralizing development-suite Phoenix ($-0.02\%$) and Singapore ($+0.00\%$) and skipping all four hot OOD-12 buildings. Finally, upgrading the shadow observer to high-pass tracking ($\alpha_{\text{hp}} = 0.80$) completes the Full Controller. It extends OOD-12 gains to $-5.50\%$ ($12/0/0$) while boosting departure recall from $7.9\%$ to $18.7\%$ and SNR from $9.17$ to $11.86$.

Four additional candidate refinements stayed inside switching noise ($-0.01\%$ to $-0.04\%$) and were excluded for parsimony; Section 7 and Appendix B detail their traces.

### 6.3 Scale-Adaptive Forecasting and Multi-Seed State Absorption

We next inspect the internal mechanisms behind Modules 1 and 2: one-step forecast accuracy across room sizes and multi-seed occupancy residual masking. Figure 3 visualizes both diagnostics across OOD-12 and three-seed occupancy rollouts.

![Figure 3 placeholder](figures/fig3_diagnostics.png)

**Figure 3:** Internal mechanism diagnostics. (a) OOD-12 mean one-step forecast root mean squared error (RMSE, K) by zone size for $j=1$, $j=2$, and BMA before and after Joseph gating. (b) Multi-seed departure SNR and ground-truth recall across coupled and decoupled occupancy observer designs ($n=9$ episodes).

OOD-12 twelve-building mean one-step root mean squared error (RMSE) confirms both the scale crossover and the necessity of Joseph gating. Without per-channel gating, overnight drift degrades the two-state estimator ($j=2$) on small zones, where the one-state base model ($j=1$) wins ($0.0395\text{ K}$ versus $0.0482\text{ K}$). On large zones, thermal mass dominates and $j=2$ beats $j=1$ ($0.0156\text{ K}$ versus $0.0183\text{ K}$). Online BMA adapts large-zone weight $w_2$ to $0.392$, overriding the static area prior ($0.215$). It beats both component models in every group ($0.0337\text{ K}$ small, $0.0122\text{ K}$ large, $0.0233\text{ K}$ overall). This also improves over static 50/50 ($0.0252\text{ K}$) and the static area prior ($0.0289\text{ K}$).

Enabling Joseph-form per-channel gating eliminates overnight drift and transforms two-state accuracy. Under Modules 1+2 without Hygiene, $j=2$ error drops by $44\%$ on small zones (from $0.0482\text{ K}$ to $0.0268\text{ K}$) and improves further on large zones ($0.0146\text{ K}$). Online BMA then achieves $0.0190\text{ K}$ overall RMSE ($0.0263\text{ K}$ small, $0.0115\text{ K}$ large, mean $w_2 = 0.447$). Under the Full Controller, active morning recovery introduces steep preheat ramps that raise fixed-coupling $j=1$ error to $0.0397\text{ K}$ ($0.0545\text{ K}$ small, $0.0248\text{ K}$ large). Meanwhile, $j=2$ tracks those transients sharply at $0.0227\text{ K}$ ($0.0302\text{ K}$ small, $0.0153\text{ K}$ large), and BMA shifts mean $w_2$ upward to $0.503$.

Table 4 quantifies state absorption directly across three random occupancy seeds on three development scenarios ($n=9$ episodes) by varying only which observer feeds the departure detector.

**Table 4:** Multi-seed occupancy coupling matrix ($3$ scenarios $\times 3$ seeds, $n=9$). Precision and recall evaluate credited departures against ground-truth zone occupancy; $p_{\text{sign}}$ is the exact two-sided sign test against $j=1 \to j=1$ (base).

| Control $\to$ Detector | Score | $\Delta\%$ vs base | W/T/L ($p_{\text{sign}}$) | Precision | Recall | SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $j=1 \to j=1$ (base) | 0.01738 | $+0.00\%$ | 0/9/0 (1.0000) | 100.00% | 26.7% | 14.24 |
| $j=2 \to j=2$ (coupled) | 0.01743 | $+0.28\%$ | 0/0/9 (0.0039) | 99.59% | 11.2% | 6.60 |
| $\text{BMA} \to j=2$ (coupled) | 0.01740 | $+0.11\%$ | 1/1/7 (0.0703) | 99.55% | 11.3% | 6.56 |
| $\text{BMA} \to \text{BMA}$ (coupled) | 0.01738 | $-0.00\%$ | 4/0/5 (1.0000) | 99.90% | 22.0% | 10.89 |
| $\text{BMA} \to \text{shadow}$ (early) | 0.01740 | $+0.08\%$ | 2/0/7 (0.1797) | 99.67% | 26.2% | 16.04 |
| BMA + Joseph gating $\to$ shadow | 0.01728 | $-0.59\%$ | 6/1/2 (0.2891) | 99.84% | 29.8% | 18.30 |
| Modules 1+2 + Hygiene $\to$ shadow | 0.01713 | $-1.44\%$ | 9/0/0 (0.0039) | 99.94% | 28.6% | 16.15 |
| **Full Controller $\to$ high-pass shadow ($\alpha_{\text{hp}} = 0.80$)** | **0.01683** | **$-3.19\%$** | **9/0/0 (0.0039)** | **99.94%** | **40.2%** | **21.97** |

Coupling departure sensing to the adaptive two-state estimator confirms severe residual masking. Whenever the detector reads $j=2$ innovations ($j=2 \to j=2$ or $\text{BMA} \to j=2$), SNR drops by over half (from $14.24$ to $6.60$ and $6.56$). Recall collapses from $26.7\%$ to $11.2\%$ and $11.3\%$, and $j=2 \to j=2$ loses all nine episodes ($+0.28\%$, $p_{\text{sign}} = 0.0039$). Reading blended BMA innovations ($\text{BMA} \to \text{BMA}$) looks benign in-distribution ($-0.00\%$, SNR $10.89$), yet fails out of distribution. On an unseen Minneapolis building across three seeds, coupled BMA precision plunges to $80.4\%$, making roughly one in five releases a false alarm.

Decoupling sensing onto an isolated shadow observer removes this transfer hazard immediately. Even the early shadow prototype raises in-distribution SNR to $16.04$. On unseen Minneapolis, it triggers zero releases (zero false alarms, $0.0\%$ recall) and lowers loss by $-0.16\%$ ($0.01734$ versus $0.01737$). Adding Joseph per-channel gating lowers three-seed loss to $-0.59\%$ ($18.30$ SNR), while Modules 1+2 with Hygiene reaches $-1.44\%$ ($9/0/0$, $p_{\text{sign}} = 0.0039$) at $99.94\%$ precision. Finally, enabling high-pass tracking ($\alpha_{\text{hp}} = 0.80$) in the Full Controller delivers $-3.19\%$ across all nine episodes ($0.01683$, $9/0/0$, $p_{\text{sign}} = 0.0039$). Recall surges to $40.2\%$ and SNR to $21.97$, while precision holds at $99.94\%$ ($111{,}847 / 111{,}912$ zone-steps). This precision-recall profile transfers cleanly, keeping $99.57\%$ precision with $18.7\%$ recall on OOD-12 and $99.48\%$ precision with $17.5\%$ recall on Stress-6.
