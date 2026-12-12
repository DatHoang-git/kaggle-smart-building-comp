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

## Appendix A: Problem Anatomy, Sensor Latency, and Audit of Offline Black-Box Tuning

This appendix documents structural properties of the Smart Buildings Control Suite (Round 2), which adds boiler tank energy balance, mass-flow return-air mixing, and generator seed fixes [2, 3]. It also verifies telemetry delays and audits the offline CMA-ES baseline [12]. Iterative exploration and rejected experiments are documented in Appendix B.

### A.1 Climate Cost Anatomy, Physical Plant Floors, and Dual-Track Operation

Across the development and OOD-12 pools covering all six climates, loss concentrates sharply in cold climates and early-morning hours. Extremely cold Fairbanks accounts for $43\%$ to $50\%$ of aggregate loss (with boiler gas carbon making up $60\%$ to $67\%$ of Fairbanks loss), while Minneapolis contributes roughly $23\%$ to $26\%$. By contrast, hot-climate Phoenix and Singapore losses are roughly $80\%$ electric energy cost. Temporally, morning preheating and the first occupied hours (01:00 to 08:00 on workdays) account for $61\%$ of total loss in Fairbanks and $73\%$ in Atlanta. In Fairbanks, $42\%$ of total gas is burned between 04:00 and 06:59.

Hard simulator limits create strict physical floors that bound control headroom [2, 3]. Active AHUs provide cooling only (coefficient of performance $\text{COP} = 3.5$) and cap recirculation fraction at $f_{\text{rec}} \le 0.70$, forcing at least $30\%$ outdoor air whenever an AHU runs. All space heating therefore passes through zone reheat coils supplied by the central boiler. Coils obey discharge air limits $T_{\text{dis,max}} = 308.15\text{ K}$ ($35^\circ\text{C}$), active damper floors of $0.10$, and active fan static-pressure bounds $\Delta P \in [200, 2{,}000]\text{ Pa}$. With volumetric airflow $\dot{V}$ scaling as $\sqrt{\Delta P}$ at fixed damper opening and fan efficiency $\eta_{\text{fan}} = 0.90$, fan power $P_{\text{fan}} = \dot{V}\,\Delta P\,(2 - f_{\text{rec}}) / \eta_{\text{fan}}$ scales as $\Delta P^{1.5}$. Running at $2{,}000\text{ Pa}$ thus draws $31.6\times$ the fan power of $200\text{ Pa}$. In hot climates and large buildings, these clamps leave virtually zero cooling-energy headroom beyond minimum-airflow operation.

In the base controller [10], unoccupied night periods turn every AHU off, allowing zone temperatures in extreme cold to float freely below $277.15\text{ K}$ ($4^\circ\text{C}$). Enforcing a $277.15\text{ K}$ unoccupied setpoint floor (Track 2) on early base-controller prototypes adds $+2.35\%$ loss across the seven-scenario development-plus-diagnostic pool and $+1.15\%$ across the six colder OOD-12 buildings. As shown in Section 6.1 and Appendix C, our full three-module controller with the $277.15\text{ K}$ floor still achieves $0.01540$ on the six-scenario development suite ($-0.92\%$ versus unconstrained base [10]).

### A.2 Sensor Latency Verification

Empirical correlation probes against simulator ground-truth state confirm two distinct telemetry lags.

**Zone air temperature (`zone_air_temperature_sensor`).** Zone temperature telemetry exhibits a one-action in-flight lag. The reading $T_{z,t}$ returned at step $t$ reflects the plant response to action $a_{t-2}$, while $a_{t-1}$ is still in flight. Every thermal observer therefore aligns $(T_{z,t} - T_{z,t-1})$ with $a_{t-2}$ and rolls $T_{z,t}$ forward once with $a_{t-1}$ before dispatch.

**Building-wide occupant count (`num_occupants`).** Cross-correlation against internal simulator occupancy yields a lag-1 Pearson correlation of $1.0000$ (one 5-minute step). Both the base controller [10] and Module 2 buffer one additional step ($N_{t-1} - N_{t-2}$) to align count drops with the delayed step-$t$ temperature residual. Total departure attribution delay is therefore two steps ($10\text{ min}$).

### A.3 Five-Group Audit of Offline CMA-ES and Proof of Mild-Regime Lock

The offline CMA-ES baseline [12] (Public LB $0.00946$, Apache-2.0 fork of [10]) keeps the exact algorithm of [10] unchanged. It tunes $23$ scalar constants offline across two weather regimes (`mild` and `cold`). Regime switching uses a 24-hour outdoor-air exponential moving average (EMA) centered at $-16^\circ\text{C}$ ($257.15\text{ K}$) with $4\text{ K}$ hysteresis ($\pm 2\text{ K}$). Table A1 partitions all $23$ constants into five physical groups: margins and objective weights (G1), thermal observer (G2), occupancy release (G3), boiler and setbacks (G4), and morning lead time (G5). Notably, $19$ constants are identical across regimes, only the four morning lead constants (`LEAD_*`) differ, and two setback constants in G4 are dead code under free-float night shutdown.

**Table A1:** Complete audit of all $23$ offline CMA-ES constants in [12] versus the base controller [10].

| Grp | Constant Name | Base [10] | `mild` | `cold` | Physical Role and Audit Finding |
| :---: | :--- | ---: | ---: | ---: | :--- |
| G1 | `BASE_MARGIN` | 0.060 | 0.000 | 0.000 | Zeroed static comfort buffer (OOD risk) |
| G1 | `MARGIN_SIGMA` | 2.500 | 1.373 | 1.373 | Halved residual-scaled safety margin |
| G1 | `MAX_MARGIN` | 0.500 | 0.366 | 0.366 | Tightened upper comfort margin cap |
| G1 | `ELECTRIC_WEIGHT` | 1.900 | 2.232 | 2.232 | Near true elec./gas ratio ($\approx 2.20$ across climates) |
| G1 | `COMFORT_W_PER_K` | 30,000 | 34,146 | 34,146 | Marginal comfort-versus-energy trade-off |
| G2 | `ZONE_J_PER_M2K` | 3620.0 | 3892.3 | 3892.3 | Areal air thermal capacity prior |
| G2 | `MASS_W_PER_M2K` | 8.000 | 12.469 | 12.469 | Air-to-structure coupling prior |
| G2 | `MASS_RATE` | 0.022 | 0.0260 | 0.0260 | Structural moving-average decay rate |
| G2 | `DISTURBANCE_RATE` | 0.500 | 0.8471 | 0.8471 | Fast disturbance tracking |
| G2 | `GAIN_RATE` | 0.040 | 0.0434 | 0.0434 | Online gain adaptation step size |
| G2 | `GAIN_STEP_W_PER_M2` | 8.000 | 6.290 | 6.290 | Scheduled internal-gain step prior |
| G3 | `EMPTY_CONFIRM_HOURS` | 1.000 | 0.250 | 0.250 | Aggressive empty-day confirmation ($15\text{ min}$) |
| G3 | `OCC_RELEASE_COLD` | 3.000 | 7.150 | 7.150 | Deeper release past $5\text{ K}$ quadratic knee |
| G3 | `OCC_RELEASE_WARM` | 10.000 | 10.464 | 10.464 | Cooling release setback |
| G4 | `HOT_WATER_ACTIVE` | 332.0 | 319.85 | 319.85 | Lower active boiler supply setpoint |
| G4 | `HOT_WATER_IDLE` | 310.0 | 313.51 | 313.51 | Elevated idle boiler supply setpoint |
| G4 | `HOT_WATER_BOOST` | 350.0 | 350.00 | 350.00 | Unchanged peak boiler boost ceiling |
| G4 | `SETBACK_COLD`† | 12.00 | 13.20 | 13.20 | Dead code (idle AHUs turn off) |
| G4 | `SETBACK_WARM`† | 10.00 | 12.41 | 12.41 | Dead code (idle AHUs turn off) |
| G5 | `LEAD_BASE_HOURS` | 0.200 | 0.13784 | 0.200 | Regime-split base morning lead time |
| G5 | `LEAD_HOURS_PER_K` | 0.110 | 0.00000 | 0.110 | Zeroed gap slope in `mild` regime |
| G5 | `LEAD_MIN_HOURS` | 0.500 | 0.74577 | 0.500 | Lower clip ($44.75\text{ min}$ lock in `mild`) |
| G5 | `LEAD_MAX_HOURS` | 3.000 | 4.12790 | 3.000 | Upper clip (unreachable in `mild`) |

*†Dead parameters in default free-float night operation ($2$ of $23$ tuned constants have zero trajectory effect).*

**Algebraic proof of the $44.75$-minute mild-regime preheat lock.** In [10] and [12], morning lead time $L_{\text{lead}}$ (in hours, distinct from step lead $\ell$ in Section 4.4) depends on signed shortfall $\text{gap} \in \mathbb{R}$ and multiplier $s_{\text{lead}} \in [0.5, 4.0]$:

$$
L_{\text{lead}} = \operatorname{clip}\!\Bigl(\bigl(\text{LEAD\_BASE\_HOURS} + \text{LEAD\_HOURS\_PER\_K}\cdot\max(\text{gap}, 0)\bigr)\cdot s_{\text{lead}},\; \text{LEAD\_MIN\_HOURS},\; \text{LEAD\_MAX\_HOURS}\Bigr). \tag{A1}
$$

Under the CMA-ES `mild` constants ($\text{LEAD\_BASE\_HOURS} = 0.13784$, $\text{LEAD\_HOURS\_PER\_K} = 0.0$, $\text{LEAD\_MIN\_HOURS} = 0.74577\text{ h}$) and the hard upper bound $s_{\text{lead}} \le 4.0$:

$$
\bigl(0.13784 + 0\cdot\max(\text{gap}, 0)\bigr)\cdot s_{\text{lead}} \le 0.13784 \times 4.0 = 0.55136\text{ h} < 0.74577\text{ h} = \text{LEAD\_MIN\_HOURS}. \tag{A2}
$$

Whenever the controller operates in the `mild` regime (starting above $-16^\circ\text{C}$, exiting only below $-18^\circ\text{C}$, and re-entering above $-14^\circ\text{C}$), the lower clip binds for every temperature gap and building mass. Morning preheating is locked to $L_{\text{lead}} \equiv 0.74577\text{ h} = 44.75\text{ min}$ (effectively $40\text{ min}$, or $8$ five-minute steps, on the discrete grid), leaving `LEAD_MAX_HOURS` unreachable. On cold mornings inside the `mild` regime (such as unseen Denver and Minneapolis buildings, including small Stress-6 `0815/denver_2` at $+12.52\%$), this lock delays morning warm-up. Zeroed `BASE_MARGIN` and halved `MARGIN_SIGMA` also hurt hot climates such as Phoenix ($+5.42\%$) and Singapore ($+2.64\%$). Together, these effects explain the $+2.64\text{ pp}$ OOD-12 and $+3.74\text{ pp}$ Stress-6 comfort regressions in Section 6.1. Related failure modes of offline parameter search and evolutionary strategies are cataloged in Appendix B.
