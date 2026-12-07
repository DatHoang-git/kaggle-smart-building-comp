"""Probe controller for occupancy-detectability experiments (E0).

Not a competition entry. It is a deliberately simple, *stable* per-zone
controller whose only job is to hold every zone at a fixed target during comfort
hours, so that a person entering or leaving a zone shows up as a step in that
zone's control effort (reheat valve in heating, damper in cooling). That is the
signal a real occupancy estimator would have to read.

Uses only the observation vector and building metadata (the same interface a
submission gets). Ground truth for scoring the detector is logged separately by
``run_probe.py`` from the simulator, never fed back to the policy.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import numpy as np


def _suffix(name: str) -> int:
    return int(re.findall(r"(\d+)", name)[-1])


class ProbePolicy:
    name = "probe"

    def __init__(self, md: Mapping[str, Any], action_spec: Any = None,
                 heat_target: float = 294.6, cool_target: float = 296.4,
                 kp: float = 0.35, ki: float = 0.02, static_pa: float = 700.0,
                 water_k: float = 338.0, sat_k: float = 287.0) -> None:
        self.md = md
        self.n_c = int(md["n_continuous_action"])
        self.n_d = int(md["n_discrete_action"])
        names = list(md["observation_field_names"])
        self.idx = {n: i for i, n in enumerate(names)}
        self.norm = md["observation_normalization_metadata"]
        self.vavs = sorted(md["zone_action_indices"].keys(), key=_suffix)
        self.z_temp = np.array([self.idx[f"{v}_zone_air_temperature_sensor"] for v in self.vavs])
        self.a_damp = np.array([md["zone_action_indices"][v]["supply_air_damper_percentage_command"] for v in self.vavs])
        self.a_valve = np.array([md["zone_action_indices"][v]["reheat_valve_percentage_command"] for v in self.vavs])
        self.occ_i = self.idx["num_occupants"]
        self.cm_i = self.idx["comfort_mode_now"]
        self.cms_i = self.idx["comfort_mode_soon"]
        self.hod = [self.idx[f"hod_sin_000"], self.idx[f"hod_cos_000"]]
        self.oat_i = [i for n, i in self.idx.items() if n.endswith("outside_air_temperature_sensor")][0]
        zt = self.norm["zone_air_temperature_sensor"]
        self.zt_mu, self.zt_sd = zt["sample_mean"], math.sqrt(zt["sample_variance"])
        self.heat_target, self.cool_target = heat_target, cool_target
        self.kp, self.ki = kp, ki
        self.static_pa, self.water_k, self.sat_k = static_pa, water_k, sat_k
        self.I_h = np.zeros(len(self.vavs))
        self.I_c = np.zeros(len(self.vavs))
        an = md["action_normalization_metadata"]
        self._an = an

    # ----------------------------------------------------------------- helpers
    def _norm(self, key: str, native: float) -> float:
        a = self._an[key]
        lo, hi = a["min_native_value"], a["max_native_value"]
        return float(np.clip(2.0 * (native - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    def _oat_k(self, obs: np.ndarray) -> float:
        # AHU-prefixed OAT sensors are raw Kelvin (not z-scored); guard both.
        v = float(obs[self.oat_i])
        return v if v > 150.0 else 295.0 + 10.0 * v

    def _hour(self, obs: np.ndarray) -> float:
        ang = math.atan2(float(obs[self.hod[0]]), float(obs[self.hod[1]]))
        return (ang % (2 * math.pi)) / (2 * math.pi) * 24.0

    # ------------------------------------------------------------------ action
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        T = self.zt_mu + self.zt_sd * obs[self.z_temp].astype(float)
        comfort = obs[self.cm_i] > 0.0 or obs[self.cms_i] > 0.0
        cont = np.full(self.n_c, -1.0, dtype=np.float32)
        disc = np.zeros(self.n_d, dtype=np.int32)

        hour = self._hour(obs)
        preheat = 2.5 <= hour < 19.0 and self._oat_k(obs) < 285.0
        if comfort or preheat or T.min() < 283.0:
            disc[:] = 1
            e_h = self.heat_target - T          # >0: too cold
            e_c = T - self.cool_target          # >0: too warm
            self.I_h = np.clip(self.I_h + self.ki * e_h, -0.2, 1.0)
            self.I_c = np.clip(self.I_c + self.ki * e_c, -0.2, 1.0)
            valve = np.clip(self.kp * e_h + self.I_h, 0.0, 1.0)
            # In heating the coil is capped at the discharge limit, so once the
            # valve saturates more heat needs more air: open the damper too.
            self.I_dh = getattr(self, "I_dh", np.zeros_like(T))
            sat = valve >= 0.98
            self.I_dh = np.clip(self.I_dh + np.where(sat, self.ki * e_h, -0.02), 0.0, 0.85)
            damp = np.clip(0.15 + self.kp * e_c + self.I_c + self.I_dh, 0.15, 1.0)
            cont[self.a_valve] = 2.0 * valve - 1.0
            cont[self.a_damp] = 2.0 * damp - 1.0
            for k, (ti, pi, ri) in enumerate(zip(self.md["temp_indices"],
                                                  self.md["pressure_indices"],
                                                  self.md["recirculation_indices"])):
                ahu = f"ahu_{k + 1}"
                cont[ti] = self._norm(f"{ahu}_supply_air_temperature_setpoint", self.sat_k)
                cont[pi] = self._norm(f"{ahu}_supply_air_static_pressure_setpoint", self.static_pa)
                cont[ri] = self._norm(f"{ahu}_recirculation_percentage_command", 0.7)
            wi = self.md["water_indices"][0]
            cont[wi] = self._norm("supply_water_temperature_setpoint", self.water_k)
            dpi = self.md["pressure_indices"][-1]
            cont[dpi] = self._norm("differential_pressure_setpoint", 12.0)
        else:
            self.I_h[:] = 0.0
            self.I_c[:] = 0.0
            self.I_dh = np.zeros_like(T)
        return {"continuous_action": cont, "discrete_action": disc}
