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

## 3. Problem Formulation

Each episode of the Smart Buildings Control Suite [2, 3] lasts 30 days ($T=8{,}640$ five-minute steps). ==In zero-shot operation, the controller receives the building metadata but no prior calibration runs on that building.== ==It learns from measurements during the episode and discards the learned state at the end.== The floor plan gives the area $A_z$ of each of $V$ zones and the set $\mathcal G_k$ served by each of $K$ air-handling units (AHUs). A central boiler supplies hot water for zone reheat.

At step $t$, the observation $o_t$ comprises zone and outdoor air temperatures, equipment readings, schedules and total headcount. The action $a_t$ switches AHUs and the boiler pump, sets air and water conditions, and adjusts zone dampers and reheat valves. Zone temperature $T_{z,t}$ reflects action $a_{t-2}$ while $a_{t-1}$ is still in flight. Headcount $N_t=\sum_z n_{z,t-1}$ lags by one step. The controller cannot observe zone occupancy $n_{z,t}$ or wall and floor temperatures.

For scoring, let $\delta_{z,t}$ be the distance in kelvin from the true zone temperature to the comfort interval $[T^{\text{lo}},T^{\text{hi}}]$, zero inside it. The simulator averages the discomfort penalty over occupants.

$$
s(\delta) = \begin{cases} \delta / 5, & \delta \le 5\text{ K}, \\ 1 + \left(\frac{\delta - 5}{5}\right)^2, & \delta > 5\text{ K}, \end{cases}
\qquad
p_t = \begin{cases} \dfrac{\sum_{z=1}^V n_{z,t}\, s(\delta_{z,t})}{\sum_{z=1}^V n_{z,t}}, & \sum_{z=1}^V n_{z,t} > 0, \\ 0, & \sum_{z=1}^V n_{z,t} = 0 \end{cases}. \tag{1}
$$

For a policy $\pi$, the loss in episode $i$ is $\mathcal L_i(\pi)=T^{-1}\sum_{t=1}^T(0.6p_t+0.2e_t+0.2c_t)$, where $e_t$ and $c_t$ are normalized energy and carbon costs [2, 3]. The benchmark averages loss over 30 hidden episodes under a shared nine-hour CPU budget [2].

The controller must act before it observes the effect of its last command. It must also choose zone targets without the occupancy counts used to score them. Before opening, heating incurs an immediate cost even when $p_t=0$, while waiting can leave rooms cold after people arrive. These timing differences determine which quantities the controller must predict for dispatch, departure sensing and morning recovery.
