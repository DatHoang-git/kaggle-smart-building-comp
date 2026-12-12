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

## 4. Method

### 4.1 From delayed measurements to equipment commands

Unexpected cooling can call for opposite actions. Cold walls increase heating demand, whereas a departing occupant may leave a room that no longer needs heating.

We retain the heat-balance dispatcher of [10]. Figure 2 shows how C1 estimates the thermal response, C2 identifies rooms eligible for relaxed targets, and C3 schedules morning heating.

![Thermal estimation, departure detection and morning recovery feed the heat-balance dispatcher](assets/neurips2026_hvac_fig2_architecture.png)

**Figure 2. From observations to HVAC commands.** C1 supplies the dispatcher and the morning planner (C3) with a shared thermal model. C2 uses a separate observer to detect departures. The arrows show the main dependencies, with representative quantities on each path. The residual trace illustrates a departure.

**The inherited decision rule.** For zone $z$ served by AHU $k$, let $G_{z,t}$ denote airflow heat conductance, $T_{\mathrm{sa},k,t}$ supply temperature, and $Q_{z,t}$ reheat power. The one-state model in [10] predicts air temperature as

$$
\hat{T}_{z,t+1} = \frac{T_{z,t} + g_z \left( G_{z,t} T_{\text{sa},k,t} + Q_{z,t} + \psi_{z,t} \right)}{1 + g_z \left( G_{z,t} + U_z \right)}. \tag{2}
$$

The thermal gain $g_z$ starts inversely proportional to floor area. The passive input $\psi_{z,t}=q_{z,t}+U_z\bar T_{m,z,t}$ combines an estimated disturbance $q_{z,t}$ with heat exchange at conductance $U_z$. A moving average of past air temperatures $\bar T_{m,z,t}$ approximates the structure's temperature.

Fix a target $T^\star$ and suppress zone and time indices. Rearranging Eq. (2) gives the required net heat input
$G(T_{\mathrm{sa}}-T^\star)+Q=(T^\star-T)/g+UT^\star-\psi$.
The right side depends only on the room and its target. For each shared supply setting, the dispatcher can therefore compute local damper and reheat commands directly. It compares feasible operating points with shutdown, accounting for equipment costs and residual comfort violations.

**Timing.** Equations (2) and (3) index a single physical transition. In the control loop, measurements arrive with a delay. We score forecasts against the reading at step $t$ using $a_{t-2}$, the action that produced it. We then propagate the reading through $a_{t-1}$ to estimate the initial temperature for $a_t$. This prevents the estimator from attributing an observed change to an action still in flight.

### 4.2 C1. Learning the thermal response of each zone

**Thermal storage.** A short burst of heating can warm the air while leaving the walls cold. Alongside the one-state model ($j=1$), we estimate a latent mass temperature $T_{m,z,t}$ in a second model ($j=2$). Its coefficients $\kappa_{\mathrm{ext},z}$ and $\kappa_{\mathrm{am},z}$ couple room air to outdoors and thermal mass.

$$
\begin{aligned}
\hat{T}^{(2)}_{z,t+1} &= \frac{T_{z,t} + g^{(2)}_z \left(G_{z,t} T_{\text{sa},k,t} + Q_{z,t}\right) + \kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}}{1 + g^{(2)}_z G_{z,t} + \kappa_{\text{ext},z} + \kappa_{\text{am},z}}, \\
T_{m,z,t+1} &= (1 - \alpha_m - \alpha_{me})\, T_{m,z,t} + \alpha_m T_{z,t} + \alpha_{me} T_{\text{oat},t}.
\end{aligned} \tag{3}
$$

Here $g_z^{(2)}$ is the learned thermal gain and $T_{\mathrm{oat},t}$ is outdoor temperature. The rates $\alpha_m$ and $\alpha_{me}$ govern heat exchange between the mass, room air and outdoors. A Kalman filter [17] uses air-temperature errors to correct the estimated air and mass temperatures. The drift $q_{\mathrm{base},z,t}$ comprises a constant load, a scheduled load and a rapidly updated bias.

**Learning only from informative inputs.** ==To distinguish heat delivered by equipment from heat exchanged with the walls, we fit the observed temperature change. Clearing the denominator in Eq. (3) makes that change linear in the unknown coefficients (Appendix B.1). Its five coefficients capture equipment response, outdoor and wall coupling, and constant and scheduled loads. Recursive least squares (RLS) [16] updates these coefficients after each measurement without storing the full temperature history.==

==At night the intercept remains active even when airflow and reheat vanish. Regularizing every coefficient then pulls the heating gain toward its prior without any new evidence about heating.==

We mask both gain and shrinkage for inactive channels and preserve their variances. ==We update the scheduled load just after daytime operation begins, when the change in schedule helps separate it from the constant load.== ==Appendix B.1 gives the masked covariance update.==

**Choosing between forecasts.** Each zone assigns more weight to the predictor with lower recent errors [18, 19]. Let $\epsilon^{(j)}_{z,t}$ denote the pre-update residual (observed minus predicted temperature), clipped to $[-3,3]$ K. We use an error-based weighting rule inspired by Bayesian model averaging (BMA).

$$
\begin{aligned}
\text{MSE}_{j,z,t} &= (1 - \beta)\,\text{MSE}_{j,z,t-1} + \beta\,\big(\epsilon^{(j)}_{z,t}\big)^2, \\
\tilde{w}_{2,z,t} &= \operatorname{sigmoid}\!\left(\tau \ln \frac{\max(\text{MSE}_{1,z,t}, \varepsilon_0)}{\max(\text{MSE}_{2,z,t}, \varepsilon_0)}\right), \\
w_{2,z,t} &= (1 - \gamma)\,w_{2,z,t-1} + \gamma\,\operatorname{clip}(\tilde{w}_{2,z,t},\ w_{\min},\ w_{\max}).
\end{aligned} \tag{4}
$$

Here $\beta$ and $\gamma$ smooth errors and weights, $\tau$ controls sensitivity and $\varepsilon_0$ prevents division by zero. The weight recursion starts at step 24. Before then, we phase in the two-state predictor using an area-dependent prior ==(Appendix B.2).== We set $w_1=1-w_2$ and suppress weight indices.

We update the weights with both observed errors before computing the blended residual for calibration. We then average the two forecasts for the pending action. For candidate actions the two denominators differ, complicating inversion. We instead combine the heat-balance coefficients.

$$
\begin{aligned}
g_{\text{eff},z} &= w_1 g^{(1)}_z + w_2 g^{(2)}_z, \\
U_{\text{eff},z} &= \frac{w_1 g^{(1)}_z U^{(1)}_z + w_2 \left(\kappa_{\text{ext},z} + \kappa_{\text{am},z}\right)}{g_{\text{eff},z}}, \\
\psi_{\text{eff},z,t} &= \frac{w_1 g^{(1)}_z \psi^{(1)}_{z,t} + w_2 \left(\kappa_{\text{ext},z} T_{\text{oat},t} + \kappa_{\text{am},z} T_{m,z,t} + q_{\text{base},z,t}\right)}{g_{\text{eff},z}}.
\end{aligned} \tag{5}
$$

Blending $gU$ avoids cross-products between models. The dispatcher substitutes all three coefficients in Eq. (5) into the inversion in Section 4.1. Figure 2 shows only $g_{\mathrm{eff}}$ on this path.

**From errors to targets.** Overprediction risks insufficient heating, while underprediction risks overheating. We update separate quantiles of the positive and negative parts of the blended error, following adaptive conformal inference [21]. Eligibility follows the action that produced the reading and excludes idle periods and released zones.

Each margin uses the larger of its directional quantile and a measure of uncertainty combining recent errors with disagreement between models. ==We then add a share of the temperature change predicted for a single occupant emitting 70 W [3].== The upper margin receives more weight during arrivals and the lower margin during departures. The resulting target interval is $[T^{\mathrm{lo}}+B^{\mathrm{lo}},T^{\mathrm{hi}}-B^{\mathrm{hi}}]$. ==Appendix B.2 specifies the bounds and update rates.==

### 4.3 C2. Preserving evidence of departures

A departure removes a heat source. The estimator in C1 can explain the resulting cooling by revising its mass temperature or background load. The next forecast may improve while the departure becomes harder to detect [20].

**An independent observer.** We maintain a separate copy of the one-state model. Let $S_z$ be its predicted temperature change per watt, obtained from Eq. (2) as $S_z=g_z/[1+g_z(G_z+U_z)]$. We measure $\epsilon^{\mathrm{sh}}_z=T_z-\hat T^{\mathrm{sh}}_z$ before correcting the load and clip it to $[-3,3]$ K for both correction and attribution. Away from schedule transitions, the correction is $\alpha_{\mathrm{hp}}\epsilon^{\mathrm{sh}}_z/S_z$. With fixed sensitivity, a persistent load error leaves approximately $1-\alpha_{\mathrm{hp}}$ of its initial residual on the next step. A fast correction thus shortens the tail of a disturbance while preserving its onset. We use $\alpha_{\mathrm{hp}}=0.80$ and test the effect of this choice separately in Section 6.

**From headcount to rooms.** For a net headcount drop $N_{t-2}-N_{t-1}>0$, the departure signal at $t$ is $-\epsilon^{\mathrm{sh}}_{z,t}/(70S_z)$. We subtract the AHU median to remove common disturbances, using the building median for groups smaller than four. Isolated single-person events calibrate the expected signal.

We retain the attribution rule of [10]. It rejects the entire event when background variation is high, any zone is ambiguous, or the integer credits fail to account for the count drop. Multiple departures can be credited together. Once a zone accumulates $\max(1,\lceil N_{\max}/V\rceil)$ credits, based on peak headcount $N_{\max}$, we widen its target interval to $[T^{\mathrm{lo}}-5\,\mathrm{K},T^{\mathrm{hi}}+10\,\mathrm{K}]$. Figure 2 highlights the lower target because it coincides with the change in penalty slope in Eq. (1).

**Empty mornings.** No departure signal is available on a day when nobody arrives. ==As a planning assumption, we spread arrivals over a three-hour window (36 steps). With independent arrival trials of probability $1/36$ per step,== the probability of observing no arrival for $L$ steps is $(35/36)^{L\hat N_{\mathrm{occ}}}$. We estimate the population as $\hat N_{\mathrm{occ}}=\max(0.7V,N_{\max})$. Solving for a nominal probability of $10^{-3}$ and limiting the wait to 6–36 steps gives

$$
L_{\text{hol}} = \operatorname{clip}\!\left(\left\lceil \frac{\ln(10^{-3})}{\hat{N}_{\text{occ}} \ln(35/36)} \right\rceil,\ 6,\ 36\right). \tag{6}
$$

This check uses the building count independently of zone attribution. Once $L_{\mathrm{hol}}$ steps have elapsed since opening, a zero headcount switches the building to idle targets until arrivals resume.

### 4.4 C3. Choosing when to start heating

The baseline [10] scales lead time with the current temperature gap and adjusts it using past opening errors. At the same gap, a cold tank limits coil output while a cold structure absorbs heat after opening. We initialize each AHU's forecast from the measured tank temperature and the thermal state estimated by C1.

**Rollout dynamics.** The dispatcher can treat the passive input in Eq. (5) as fixed for one step. Over a morning rollout, the structure warms and changes that input. We therefore pass C1's blended coefficients $\theta_{\mathrm{roll}}$ to the simulator, keeping outdoor and mass coupling separate so that the mass temperature evolves with the air temperature ==(Appendix B.3).==

**Candidate schedules.** We first simulate unheated zones until opening. If any zone would miss its lower target by more than 0.5 K, the minimum lead is three steps or the remaining time, whichever is shorter. We pair up to six lead times $\ell$ with three profiles $\mu$. One ramps gradually. Two request the target immediately, with or without a fan pressure cap. AHUs with little heating demand or mild outdoor temperatures retain the baseline ramp.

**Scoring a start.** Each rollout covers $H$ steps until opening and $W=24$ steps afterwards. ==Our rollout approximates boiler warm-up by closing one quarter of the gap to 340 K per step under active coil demand.== At post-opening step $u$, the arrival model gives $P_{\mathrm{any}}(u)=1-(35/36)^{u\hat N_{\mathrm{occ}}}$. Heating aims for $T^{\mathrm{lo}}+B^{\mathrm{lo}}$, but we score $\delta_{z,u}=\max(0,T^{\mathrm{lo}}-\hat T_{z,u})$ before each step's heating.

$$
J(\ell, \mu) = \sum_{t'=1}^{H+W} \hat{E}_{k,t'} + \sum_{u=1}^{W} P_{\text{any}}(u)\, C_{\text{comf}} \sum_{z \in \mathcal{G}_k} 5\,s(\delta_{z,u}). \tag{7}
$$

Here $\hat E_{k,t'}$ combines weighted fan power and reheat demand. In $C_{\mathrm{comf}}=C_0\,10/(V/K)$, $C_0$ converts the temperature penalty to equivalent power. Dividing by the average number of zones per AHU, $V/K$, normalizes the sum to a ten-zone reference. Equation (7) uses a building-wide arrival probability as a proxy for the unknown room occupancies that determine actual discomfort in Eq. (1).

For each AHU, we cache the pair $(\ell^*,\mu^*)$ with the lowest $J$ among the simulated candidates. It sets the start time, target trajectory and pressure cap. We stagger regular replanning across AHUs. Dispatch still selects actions every five minutes.

### 4.5 ==Operating adjustments evaluated separately==

==Changes to dispatch could otherwise be mistaken for gains from better prediction. We therefore evaluate three operating rules together. We penalize electricity more heavily to discourage costly fan operation. Delayed commands would take effect after closing, so we stop one step earlier. After cooling-intensive days, we use cool outdoor air to remove residual heat.== ==Table 2 adds these changes together before introducing morning scheduling.==
