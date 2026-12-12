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

We study zero-shot commercial HVAC control on the Smart Buildings Control Suite [2, 3]. Each evaluation episode pairs an unseen office building with unseen weather over $T = 8{,}640$ five-minute steps ($\Delta t = 300\text{ s}$, 30 days), resetting controller state between episodes. A building contains $V$ thermal zones indexed by $z \in \{1, \dots, V\}$ across $K$ air-handling units (AHUs), where $\mathcal{G}_k \subset \{1, \dots, V\}$ denotes zones served by AHU $k$, plus one central hot-water boiler plant. Static metadata provide a 2D floor map (yielding zone floor areas $A_z$), the comfort band $[T^{\text{lo}}, T^{\text{hi}}]$, and the partition $\{\mathcal{G}_k\}_{k=1}^K$.

At step $t$, the controller observes $o_t$: zone air temperatures $T_{z,t}$ in Kelvin, outdoor air temperature $T_{\text{oat},t}$, time and schedule flags, AHU and boiler telemetry, and building-wide headcount $N_t$. The policy outputs a hybrid action $a_t = (a_t^{\text{disc}}, a_t^{\text{cont}})$. Discrete switches $a_t^{\text{disc}} \in \{0, 1\}^{K+1}$ toggle the $K$ AHUs and the central boiler pump. Normalized continuous setpoints $a_t^{\text{cont}} \in [-1, 1]^{3K + 2 + 2V}$ control three setpoints per AHU (supply temperature, static pressure, recirculation), two boiler setpoints (water temperature, pump pressure), and $2V$ zone dampers and reheat valves. Both the simulator's 2D wall- and floor-temperature field and per-zone occupant counts $n_{z,t}$ are unobserved. Moreover, $T_{z,t}$ reflects $a_{t-2}$ while $a_{t-1}$ is still in flight, and $N_t = \sum_{z=1}^V n_{z,t-1}$ lags true occupancy by one step.

Letting $\delta_{z,t} = \max(0,\, T^{\text{lo}} - T^{\text{true}}_{z,t},\, T^{\text{true}}_{z,t} - T^{\text{hi}})$ be zone $z$'s comfort band deviation on the simulator's true step-$t$ air temperature $T^{\text{true}}_{z,t}$, occupant discomfort averages a piecewise linear-quadratic penalty over present occupants:

$$
s(\delta) = \begin{cases} \delta / 5, & \delta \le 5\text{ K}, \\ 1 + \left(\frac{\delta - 5}{5}\right)^2, & \delta > 5\text{ K}, \end{cases}
\qquad
p_t = \begin{cases} \dfrac{\sum_{z=1}^V n_{z,t}\, s(\delta_{z,t})}{\sum_{z=1}^V n_{z,t}}, & \sum_{z=1}^V n_{z,t} > 0, \\ 0, & \sum_{z=1}^V n_{z,t} = 0 \end{cases}. \tag{1}
$$

Discomfort combines with normalized energy $e_t \ge 0$ and carbon $c_t \ge 0$ into step reward $r_t = -(0.6\, p_t + 0.2\, e_t + 0.2\, c_t)$ [2, 3]. A policy $\pi$ is scored by episode mean loss $\mathcal{L}_i(\pi) = -\frac{1}{T}\sum_{t=1}^{T} r_t$ (lower is better), averaged over hidden episodes $i \in \{1, \dots, 30\}$ under a 9-hour CPU runtime budget [2].
