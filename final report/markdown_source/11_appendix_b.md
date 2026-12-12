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

## Appendix B. ==How can the controller be reproduced?==

==The reference implementation is== `notebook/nb_sub_dirb_v3_final_clean.ipynb` ==at revision== `6e75dbe`. ==It contains the controller evaluated as Full. The following choices affect the behavior of Eqs. (2)–(7) even when two implementations share the same physical model.==

### B.1 ==Estimating the thermal response==

==For each zone, let $T$ be the current reading, $T^-$ the previous reading and $T_m^-$ the prior mass estimate. Use the inputs associated with $a_{t-2}$. The measured change $T-T^-$ is regressed on the following five terms, with the final term $h$ indicating daytime operation. The regression intercept and schedule coefficient enter Eq. (3) as $q_{\rm base}=q_0+hq_{\rm sch}+b$, where $b$ tracks short-term load changes.==

$$
x=\left[\frac{G(T_{\rm sa}-T)+Q}{1000},\
\frac{T_{\rm oat}-T}{20},\
\frac{T_m^- -T}{5},\ 1,\ h\right]^\top .
\tag{8}
$$

==Clip the second and third entries to $[-5,5]$. Skip nonfinite transitions and changes exceeding 4 K in magnitude. With area $A_z$ in square metres, set $\tilde A_z=\operatorname{clip}(A_z/100,0.25,4)$ and $g_0=300/(3620A_z)$. Scale the first three fitted coefficients back by dividing by 1000, 20 and 5, respectively. The remaining coefficients represent the constant and scheduled loads.==

==For the first three entries, enable updates when $|x_d|>0.05$. Keep the intercept active and admit the scheduled load only during the first six steps after entering daytime operation. Let $M$ be the diagonal mask, $u=Mx$, $P$ the prior covariance and $b$ the current bias. Compute the correction from the full prediction error, even though the gain is masked.==

$$
\begin{aligned}
K^{\rm rls} &= MPu/(1+u^\top Pu),\quad D=I-K^{\rm rls}u^\top,\\
\theta'&=\theta+K^{\rm rls}\,\operatorname{clip}(T-T^- -b-x^\top\theta,-2.5,2.5),\\
P'&=DPD^\top+K^{\rm rls}(K^{\rm rls})^\top .
\end{aligned}\tag{9}
$$

==Shrink active coefficients other than the intercept toward their initial values at rate $0.001\tilde A_z$, then apply the parameter bounds in the reference implementation. Divide active covariance diagonals below 10 by 0.996. A masked channel has zero gain and retains its variance. With the bounded coefficients $\theta_{\rm final}$, update the bias as $b^+=\operatorname{clip}(0.8b+0.2\operatorname{clip}(T-T^- -x^\top\theta_{\rm final},-3,3),-2,2)$.==

==The Kalman filter starts both temperatures at the first reading. Its initial covariance is $\operatorname{diag}(0.04,1.5)$, process covariance is $\operatorname{diag}(0.04^2,0.06^2)$ and observation variance is $0.03^2$. Score the forecast from the previous air reading before the regression update. For the state correction, propagate Eq. (3) from the filtered air temperature with the updated coefficients. Only air temperature is observed.==

### B.2 ==Combining models and detecting departures==

==Initialize both mean squared errors at $0.003$ K². Before step 24, use $w_2=\operatorname{clip}((t-6)/12,0,1)/(1+\tilde A_z)$. Thereafter Eq. (4) uses $\beta=0.04$, $\gamma=0.10$, $\tau=2$, $\varepsilon_0=10^{-8}$ and weight bounds $[0.05,0.95]$. These weights include the current errors when computing the blended diagnostic in Figure 3.==

==For each side of the comfort interval, initialize the error quantile $\zeta$ at 0.08 K. With blended residual $\epsilon^{\mathrm{eff}}$, use $v=\max(0,-\epsilon^{\mathrm{eff}})$ on the cold side and $v=\max(0,\epsilon^{\mathrm{eff}})$ on the hot side. Update only during scheduled hours with a nonempty building, and only for zones not released at the action step.==

$$
\zeta\leftarrow\operatorname{clip}\bigl(\zeta+0.015(\mathbf{1}[v>\zeta]-0.04),0,0.50\bigr).
\tag{10}
$$

==The uncertainty floor is $\sqrt{w_1\mathrm{MSE}_1+w_2\mathrm{MSE}_2+w_1w_2(\epsilon^{(1)}-\epsilon^{(2)})^2}$. Add the directional allowance in Section 4.2 to the larger of this floor and $\zeta$. Use 0.25 and 0.50 of the one-person temperature change on the cold and hot sides before the workday midpoint, then reverse them. Clip final margins to 0.02–0.50 K. The target exceedance rate is a design choice, with no coverage guarantee after clipping.==

==The independent observer changes the disturbance estimate after recording the residual. The intermediate and final rates are 0.50 and 0.80. Require eight isolated calibration events before assigning departures. The estimated capacity per zone limits cumulative credits. The decision uses the delayed building count, while the room labels used in Appendix A remain unavailable to the controller.==

### B.3 ==From estimates to heating commands==

==The dispatcher compares shutdown with 360 combinations of nine pressures, ten supply temperatures and four recirculation settings. The scheduler instead propagates the structure's temperature through each candidate trajectory. For schedule flag $h$, let $q^{(1)}(h)$ denote the one-state disturbance in watts. Use the following coefficients with $g_{\mathrm{eff}}$ from Eq. (5).==


$$
\begin{aligned}
c_e &= w_2\kappa_{\mathrm{ext}}, & c_m &= w_1g^{(1)}U^{(1)}+w_2\kappa_{\mathrm{am}}, \\
r_m &= w_1(0.022)+w_2\alpha_m, & r_e &= w_2\alpha_{me}, \\
q_r(h) &= w_1g^{(1)}q^{(1)}(h)+w_2(q_0+hq_{\mathrm{sch}}+b).
\end{aligned} \tag{11}
$$

==In Eq. (3), substitute $(c_e,c_m,q_r,r_m,r_e)$ for the two couplings, base load and two mass rates. Use $h=0$ before opening and $h=1$ afterwards. For the free-running check and the interval before any candidate heats, advance the mass with the newly computed air temperature. During active rollouts use the air temperature at the start of the step.==

==Plan only within 3.5 hours before opening, extended to 4.5 hours when any zone's shortfall below the lower comfort bound exceeds 10 K. Retain the baseline ramp for gaps at most 0.25 K or outdoor temperatures at least 288.15 K. Simulate at 0.5 K below the observed outdoor temperature. At coil loads above 100 W, the tank moves one quarter of the way to 340 K per step. Otherwise it closes 3% of the gap to 310 K. The pressure-limited profile caps pressure at 800 Pa. Equation (7) uses $C_0=30{,}000$ W/K.==

==The operating adjustments increase the electricity weight from 1.90 to 2.20 and trim the final five-minute interval before closing. After a cooling-dominated day, the controller can admit outdoor air during the four hours before opening. The unit must be idle and not already engaged in morning recovery and outdoor air below 304 K and more than 3.22 K cooler than the group mean. Every zone must exceed $T^{\rm lo}+0.5$ K and at least one must exceed $T^{\rm lo}+1$ K. The reference implementation records this airflow so the next update can account for it.==
