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

==### 3.1 Problem Formulation==

We study zero-shot commercial HVAC control on the Smart Buildings Control Suite [2, 3]. Each evaluation episode pairs an unseen office building with unseen weather over $T = 8{,}640$ five-minute steps ($\Delta t = 300\text{ s}$, 30 days), with controller state reset between episodes. A building contains $V$ thermal zones partitioned across $K$ air-handling units (AHUs), where $\mathcal{G}_k \subset \{1, \dots, V\}$ denotes the zones served by AHU $k$, plus one central hot-water plant. At step $t$, the controller observes $o_t$: zone air temperatures $T_{z,t}$ (in Kelvin), outdoor temperature $T_{\text{oat},t}$, time and schedule indicators, AHU/plant telemetry, and building-wide occupant count $N_t$, alongside static metadata giving zone floor areas $A_z$, the comfort band $[T^{\text{lo}}, T^{\text{hi}}]$, and $\{\mathcal{G}_k\}_{k=1}^K$. Both the latent structural thermal mass temperatures and per-zone occupant counts $n_{z,t}$ are unobserved; moreover, $T_{z,t}$ reflects action $a_{t-2}$ (one-step in-flight lag) and $N_t = \sum_{z=1}^V n_{z,t-1}$ lags true occupancy by one step.

==At each step, the policy outputs a hybrid action $a_t = (a_t^{\text{disc}}, a_t^{\text{cont}})$, comprising binary AHU and pump switches $a_t^{\text{disc}} \in \{0, 1\}^{K+1}$ and normalized continuous setpoints $a_t^{\text{cont}} \in [-1, 1]^{3K + 2 + 2V}$ for AHUs, the boiler plant, and zone dampers and reheat valves. Simulator-specific hardware limits (cooling-only AHUs, boiler warm-up lag, fan pressure bounds, per-occupant heat gains, and unscheduled holidays [3]) are introduced directly in the method subsections that model them.== Letting $\delta_{z,t} = \max(0,\, T^{\text{lo}} - T_{z,t},\, T_{z,t} - T^{\text{hi}})$ be zone $z$'s comfort shortfall, occupant discomfort is evaluated via a piecewise linear-quadratic penalty averaged over present occupants:

$$
s(\delta) = \begin{cases} \delta / 5, & \delta \le 5\text{ K}, \\ 1 + \left(\frac{\delta - 5}{5}\right)^2, & \delta > 5\text{ K}, \end{cases}
\qquad
p_t = \begin{cases} \dfrac{\sum_{z=1}^V n_{z,t}\, s(\delta_{z,t})}{\sum_{z=1}^V n_{z,t}}, & \sum_{z=1}^V n_{z,t} > 0, \\ 0, & \sum_{z=1}^V n_{z,t} = 0 \end{cases}. \tag{1}
$$

Discomfort combines with per-AHU normalized energy $e_t \ge 0$ and carbon $c_t \ge 0$ into step reward $r_t = -(0.6\, p_t + 0.2\, e_t + 0.2\, c_t)$ [3]. A policy $\pi$ is scored by episode mean loss $\mathcal{L}_i(\pi) = -\frac{1}{T}\sum_{t=1}^{T} r_t$ (lower is better), averaged over 30 hidden episodes under a 9-hour CPU runtime budget [2].
