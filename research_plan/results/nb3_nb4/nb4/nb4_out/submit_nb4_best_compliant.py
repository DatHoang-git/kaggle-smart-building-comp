# Auto-generated Kaggle Submission from NB4 -> {"kind": "recovery_2st", "kwargs": {"observer_mode": "bma_2state", "occ_enabled": true, "occ_innov_source": "m2", "recovery_enabled": true, "standby_floor_k": 277.0}}
import sys
from pathlib import Path
candidates = [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'), Path('/kaggle/input/neurips-2026-smart-buildings')]
DATA_ROOT = next((p for p in candidates if (p / 'smart_buildings').exists()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach neurips-2026-smart-buildings')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT / 'kaggle_evaluation'))

"""Heat-Balance Dispatch controller for the Smart Buildings challenge.

Written from scratch against the public simulator equations. Three layers:

1. ZoneObserver   - one heat-balance equation per zone, identified online, used
                    to bridge the one-step-old temperature readings.
2. Dispatch       - for every air handler, enumerate operating points
                    (pressure, supply setpoint, recirculation, or OFF), solve
                    each zone's cheapest damper and coil duty in closed form,
                    and keep the cheapest point in fuel-weighted watts.
3. OccupancySense - attribute each head-count drop to the zone whose temperature
                    shows the matching one-occupant heat step, and release zones
                    that are provably empty.

Only the supplied metadata and current or past observations are used.
"""

import math
import re

import numpy as np


def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class HeatBalanceDispatchPolicy:
    name = "heat_balance_dispatch"

    # --- plant constants published in the simulator source ---
    AIR_WK = 1.2 * 1006.0            # W/K per m3/s of air
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K of water per unit valve at 1 bar
    DISCHARGE_LIMIT = 308.15         # K, hottest air a VAV box may discharge
    DESIGN_PRESSURE = 2000.0         # Pa at which a full damper gives rated flow
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # --- tuning ---
    ELECTRIC_WEIGHT = 1.9            # one W of electricity costs about 1.9 W of gas in reward
    COMFORT_W_PER_K = 30000.0        # reward value of one zone-kelvin outside the band
    ZONE_J_PER_M2K = 3620.0          # room air heat capacity per m2 of floor (3 m ceiling)
    MASS_W_PER_M2K = 8.0             # coupling of room air to slab, furnishings and partitions
    MASS_RATE = 0.022                # share of the air-to-mass gap the mass closes per step
    GAIN_STEP_W_PER_M2 = 8.0         # schedule-driven internal gain step at mode changes
    BASE_MARGIN = 0.06
    MARGIN_SIGMA = 2.5
    MAX_MARGIN = 0.50
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    HOT_WATER_ACTIVE = 332.0
    HOT_WATER_IDLE = 310.0
    HOT_WATER_BOOST = 350.0
    EMPTY_CONFIRM_HOURS = 1.0
    LEAD_BASE_HOURS = 0.20
    LEAD_HOURS_PER_K = 0.11
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 3.0

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    # --- occupancy sensing ---
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 8
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    # ------------------------------------------------------------------ setup
    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array([index_of[str(room).replace("room_", "VAV_")] for room in assignments[ahu]
                              if str(room).replace("room_", "VAV_") in index_of], dtype=int)
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(self._find(f"ahs_{ahu}_outside_air_temperature_sensor",
                                               "outside_air_temperature_sensor"))
        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # operating-point grid, flattened to one axis
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        """Floor area in m2 per zone: rooms are the connected interior regions of
        the public zone map, numbered in row-major order of their first cell."""
        fallback = np.full(self.nz, 120.0)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def reset(self):
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)   # K per W per step
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)                       # W of unmodelled heat into each zone
        self.coupling = self.MASS_W_PER_M2K * self.area    # W/K between room air and its thermal mass
        self.mass = None                              # slow thermal-mass temperature
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen = None                              # last temperature reading
        self.applied = []                             # recent (G, Ts, q, mode) per step
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.hours_in_day = 0.0
        self.innovation = None
        self.sensitivity = None
        # occupancy sensing
        self.count_1 = None
        self.count_2 = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples = []
        self.stats = {"departures_seen": 0, "departures_credited": 0, "released_zone_steps": 0,
                      "ahu_on_steps": 0, "ahu_off_steps": 0, "shortfall_k": 0.0}

    # ------------------------------------------------------------- decoding
    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                             % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        """Hours until the next scheduled comfort period (Monday is day 0)."""
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ------------------------------------------------------------- observer
    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling))

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading):
        """Fold one new (one step old) reading into the zone heat balances."""
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]                 # the action that produced this reading
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                # The schedule switched internal gains: learn the step itself.
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                                / (drive * drive + 400.0 ** 2), 0.35 * self.gain0, 3.0 * self.gain0)
        self.seen = reading.copy()

    # ----------------------------------------------------- occupancy sensing
    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return
        credit = np.zeros(self.nz, dtype=int)
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= self.OCC_ONE[0]:
                if value <= self.OCC_ONE[1]:
                    credit[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(value))
                else:
                    return
            elif value > self.OCC_GRAY:
                return
        capacity = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
            return
        self.departures += credit
        self.stats["departures_credited"] += moved
        self.released |= self.departures >= capacity

    # -------------------------------------------------------------- targets
    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                # Self-tuning start: late zones lengthen tomorrow's lead, early ones shorten it.
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True
        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                             self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    # ------------------------------------------------------------- dispatch
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        """Cheapest operating point for one air handler. Returns a dict of commands."""
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass                       # everything that is not the air handler or coil
        need_low = (low - temp) / gain + tie * low - pull     # W needed to reach the lower limit
        need_high = (high - temp) / gain + tie * high - pull  # W allowed before crossing the upper limit
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
               "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
               "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
        if cost_off <= 0.0 or not engaged:
            return off
        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]                       # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]   # (C, Z)
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]
        # heating branch: least air that lets the coil cover the need at the discharge limit
        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        # The pump tops out at 20 bar, so a coil cannot give more than this however much
        # air passes it; air beyond the point where that heat reaches the discharge
        # limit only dilutes it with cold supply air.
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)       # (C, 1)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                       np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))
        # cooling branch: just enough air at this supply temperature
        cool = least * (supply - hi) > nh
        g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                          np.where(supply < temp[None, :], full, least))
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :]))
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = (self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
                + self.COMFORT_W_PER_K * miss.sum(axis=1))
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                "coil": coil[best], "miss": float(miss[best].sum())}

    # --------------------------------------------------------------- action
    def get_action(self, obs):
        """Never let one bad step end the episode: on any error repeat the last action."""
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if getattr(self, "last_action", None) is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {"continuous_action": continuous, "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
        # Bridge the reading delay: replay the action that is still in flight.
        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())
        outside = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                            for c in self.outside_col])
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(group, estimate[group], low[group], high[group], load[group], mass_now[group],
                                  float(outside[a]), water, max_flow[group], engaged)
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]
        # Hot water: one pump pressure for the hungriest coil, each valve its own share.
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
                               conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0))
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36        # coils near their limit: run the loop hotter
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)
        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                "discrete_action": discrete.astype(np.int32)}

    def experiment_diagnostics(self):
        return {**{"occupancy_" + key: value for key, value in self.stats.items()},
                "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
                "occupancy_capacity": self._capacity(), "occupancy_day_disabled": 0.0,
                "occupancy_lead_scale": self.lead_scale}

"""Reusable 3-Pillar Policy Architecture on top of HeatBalanceDispatchPolicy (nmindui).

Implements:
- Pillar 1 (E3b): ScaleAdaptive2StatePolicy
    Scale-adaptive MAP 2-state RLS (air + hidden thermal mass via 2x2 Kalman filter)
    + Online Bayesian Model Averaging (BMA) weighted by causal prequential MSE
    to combine M2 (low-variance heat-balance on large zones) and M3 (2-state RLS+Kalman
    on small zones).
- Pillar 2 (H5): Innovation source selection ("m2" vs "kalman") & step-wise release
    mask logging for multi-seed 30-day verification and ground-truth precision/recall.
- Pillar 3 (E4b): RecoveryScheduledPolicy
    Per-AHU 2-state precomputed-idle bisection recovery scheduler optimizing start time
    and recovery trajectory (linear / cap / two_stage) under a comfort-inclusive
    objective (avoiding NB2's saturation metric trap), cached every 30 min (<1 ms/step).
- SafePolicyWrapper: NaN/exception/bounds guard around any policy.
"""

from collections import deque
import math
import re
import time

import numpy as np




class ScaleAdaptive2StatePolicy(HeatBalanceDispatchPolicy):
    """Pillar 1 + Pillar 2 closed-loop policy on HeatBalanceDispatchPolicy."""

    VALID_MODES = ("m2_only", "rls2_raw", "rls2_adapt", "bma_2state")
    VALID_OCC_SOURCES = ("m2", "kalman")

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        observer_mode="bma_2state",
        occ_enabled=False,
        occ_innov_source="m2",
        standby_floor_k=None,
        alpha_m=0.018,
        alpha_me=0.0025,
    ):
        if observer_mode not in self.VALID_MODES:
            raise ValueError(f"Invalid observer_mode: {observer_mode}")
        if occ_innov_source not in self.VALID_OCC_SOURCES:
            raise ValueError(f"Invalid occ_innov_source: {occ_innov_source}")
        self.observer_mode = str(observer_mode)
        self.OCC_ENABLED = bool(occ_enabled)
        self.occ_innov_source = str(occ_innov_source)
        self.standby_floor_k = None if standby_floor_k is None else float(standby_floor_k)
        self.alpha_m = float(alpha_m)
        self.alpha_me = float(alpha_me)
        super().__init__(building_meta_data, action_spec)

    def _floor_geometry(self, zone_map):
        """Extract both floor area (m2) and exterior UA proxy (W/K) from zone_map."""
        fallback_area = np.full(self.nz, 120.0)
        fallback_ua = 0.5 * np.sqrt(fallback_area) * 3.0
        if zone_map is None:
            return fallback_area, fallback_ua
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback_area, fallback_ua
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback_area, fallback_ua

            # Pad with exterior cells (=2) by 2 pixels to avoid wrap-around on exposed edges.
            p_grid = np.pad(grid, 2, mode="constant", constant_values=2)
            p_lab = np.pad(label, 2, mode="constant", constant_values=0)
            edges = np.zeros(len(sizes) + 1, dtype=np.float64)
            for axis in (0, 1):
                for shift in (-1, 1):
                    adj = np.roll(p_grid, shift, axis=axis)
                    bey = np.roll(p_grid, shift * 2, axis=axis)
                    exposed = ((adj == 2) | ((adj == 1) & (bey == 2))) & (p_lab > 0)
                    edges += np.bincount(p_lab[exposed], minlength=len(sizes) + 1)

            area_out = fallback_area.copy()
            ua_out = fallback_ua.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    area_out[i] = max(4.0, 0.04 * sizes[number])
                    ua_out[i] = max(0.5, float(edges[number + 1]) * 0.6 * 1.3)
            return area_out, ua_out
        except Exception:
            return fallback_area, fallback_ua

    def _floor_areas(self, zone_map):
        area, ua = self._floor_geometry(zone_map)
        self.ua = ua
        return area

    def reset(self):
        if not hasattr(self, "ua"):
            self.ua = 0.5 * np.sqrt(self.area) * 3.0
        super().reset()

        n = self.nz
        self.scale_z = np.clip(self.area / 100.0, 0.25, 4.0)
        q33, q67 = np.percentile(self.area, [33.33, 66.67])
        self._small_mask = self.area <= q33
        self._large_mask = self.area >= q67

        # Physical floor-plan prior for 2-state RLS
        g_prior = 0.75 * np.clip(
            300000.0 / (3800.0 * self.area + 21000.0 * np.sqrt(self.area)), 0.08, 2.5
        )
        self.g_prior = g_prior
        self.theta0 = np.zeros((n, 5), dtype=np.float64)
        self.theta0[:, 0] = g_prior
        self.theta0[:, 1] = np.clip(g_prior * self.ua * 0.022, 0.005, 2.0)
        self.theta0[:, 2] = np.clip(5.0 * (g_prior / 1000.0) * 6.0 * self.area, 0.08, 6.0)
        self.theta0[:, 3] = 0.0
        self.theta0[:, 4] = np.clip(g_prior * self.area * 0.008, 0.01, 1.0)
        self.rls_theta = self.theta0.copy()
        self.rls_bias = np.zeros(n, dtype=np.float64)

        base_p0 = np.diag([0.80, 0.40, 1.00, 0.25, 0.30])
        if self.observer_mode == "rls2_raw":
            self.rls_P = np.broadcast_to(base_p0, (n, 5, 5)).copy()
            self.rls_exc_thresh = np.full(n, 1e-4, dtype=np.float64)
            self.rls_ridge = np.zeros(n, dtype=np.float64)
        else:
            self.rls_P = base_p0[None, :, :] / np.sqrt(self.scale_z)[:, None, None]
            self.rls_exc_thresh = 1e-4 * self.scale_z
            self.rls_ridge = 0.0010 * self.scale_z
        self.rls_lam = 0.996

        # 2x2 Kalman Filter state for [T_a, T_m]
        self.x_kf = None
        self.P_kf = np.broadcast_to(np.diag([0.04, 1.5]), (n, 2, 2)).copy()
        self.Q_kf = np.diag([0.04 ** 2, 0.06 ** 2])
        self.R_kf = 0.03 ** 2

        # Prequential error & online BMA weights
        self.applied_oat = []
        self.bma_w3 = 1.0 / (1.0 + self.scale_z)
        self.mse_m2 = np.full(n, 0.003, dtype=np.float64)
        self.mse_m3 = np.full(n, 0.003, dtype=np.float64)
        self.last_w3 = np.zeros(n, dtype=np.float64)
        self._last_outside_obs = np.full(n, 290.0, dtype=np.float64)

        # Diagnostics
        self._p1_sq_m2 = np.zeros(n, dtype=np.float64)
        self._p1_sq_m3 = np.zeros(n, dtype=np.float64)
        self._p1_sq_eff = np.zeros(n, dtype=np.float64)
        self._p1_eval_steps = 0
        self._p1_w3_sum = np.zeros(n, dtype=np.float64)
        self._p1_w3_n = 0
        self._occ_spread_sum = 0.0
        self._occ_spread_n = 0
        self._occ_snr_ratio_sum = 0.0
        self._occ_snr_ratio_n = 0
        self.last_release_active = False
        self.last_released_mask = np.zeros(n, dtype=bool)
        self.last_comfort_now = True

    def _m3_step_state(self, ta, tm, G, SA, Q, oat, mode_f):
        g = np.clip(self.rls_theta[:, 0] / 1000.0, 0.25 * self.gain0, 3.5 * self.gain0)
        c_ext = self.rls_theta[:, 1] / 20.0
        c_am = self.rls_theta[:, 2] / 5.0
        q_base = self.rls_theta[:, 3] + self.rls_theta[:, 4] * float(mode_f) + self.rls_bias
        denom = 1.0 + g * G + c_ext + c_am
        ta_next = (ta + g * (G * SA + Q) + c_ext * oat + c_am * tm + q_base) / denom
        tm_next = (1.0 - self.alpha_m - self.alpha_me) * tm + self.alpha_m * ta + self.alpha_me * oat
        return ta_next, tm_next, denom, c_am, g

    def _current_w3(self):
        if self.observer_mode == "m2_only":
            return np.zeros(self.nz, dtype=np.float64)
        ramp = min(1.0, max(0.0, (self.k - 6) / 12.0))
        if self.observer_mode in ("rls2_raw", "rls2_adapt"):
            return np.full(self.nz, ramp, dtype=np.float64)
        return self.bma_w3 * ramp

    def _update_m3(self, t_prev, t_curr, rec, oat_prev):
        G, SA, Q, mode_flag, _ = rec
        mode_f = 1.0 if mode_flag else 0.0
        if self.x_kf is None:
            self.x_kf = np.column_stack([t_prev, t_prev]).astype(np.float64)
        tm_prev = self.x_kf[:, 1].copy()

        # Pre-update 1-step M3 forecast for causal prequential comparison & Kalman swap
        ta_pred_pre, _, denom_pre, _, g_pre = self._m3_step_state(
            t_prev, tm_prev, G, SA, Q, oat_prev, mode_f
        )
        e_m3 = np.clip(t_curr - ta_pred_pre, -3.0, 3.0)

        # 1) Bounded MAP-RLS update with conditional forgetting
        x = np.column_stack([
            (G * (SA - t_curr) + Q) / 1000.0,
            np.clip((oat_prev - t_curr) / 20.0, -5.0, 5.0),
            np.clip((tm_prev - t_curr) / 5.0, -5.0, 5.0),
            np.ones(self.nz),
            np.full(self.nz, mode_f),
        ])
        dy = t_curr - t_prev
        good = np.isfinite(x).all(axis=1) & np.isfinite(dy) & (np.abs(dy) <= 4.0)
        if good.any():
            idx_g = np.where(good)[0]
            p = self.rls_P[idx_g]
            xg = x[idx_g]
            norm = np.max(np.sum(np.abs(p), axis=2), axis=1)
            p *= np.minimum(1.0, 20.0 / np.maximum(norm, 1e-9))[:, None, None]

            px = np.einsum("nij,nj->ni", p, xg)
            xpx = np.sum(xg * px, axis=1)
            lam_vec = np.where(xpx > self.rls_exc_thresh[idx_g], self.rls_lam, 1.0)
            k = px / (lam_vec + xpx)[:, None]
            innov = np.clip(dy[idx_g] - self.rls_bias[idx_g] - np.sum(xg * self.rls_theta[idx_g], axis=1), -2.5, 2.5)
            prop = self.rls_theta[idx_g] + k * innov[:, None]
            if np.any(self.rls_ridge > 0.0):
                prop = prop - self.rls_ridge[idx_g, None] * (prop - self.theta0[idx_g])

            lo = np.zeros_like(prop)
            hi = np.broadcast_to([4.0, 4.0, 15.0, 2.0, 3.0], prop.shape).copy()
            lo[:, 0] = 0.25 * self.g_prior[idx_g]
            hi[:, 0] = np.maximum(3.50 * self.g_prior[idx_g], 3.0)
            lo[:, 2] = 0.02
            lo[:, 3] = -2.0
            self.rls_theta[idx_g] = np.clip(prop, lo, hi)

            p_new = (p - np.einsum("ni,nj->nij", k, px)) / lam_vec[:, None, None]
            self.rls_P[idx_g] = 0.5 * (p_new + p_new.transpose(0, 2, 1))

            res = np.clip(dy - np.sum(x * self.rls_theta, axis=1), -3.0, 3.0)
            self.rls_bias = np.clip(0.80 * self.rls_bias + 0.20 * res, -2.0, 2.0)

        # 2) 2x2 Kalman Filter Predict + Update for [T_a, T_m]
        ta_pred, tm_pred, denom, c_am, _ = self._m3_step_state(
            self.x_kf[:, 0], tm_prev, G, SA, Q, oat_prev, mode_f
        )
        a11 = 1.0 / denom
        a12 = c_am / denom
        a21 = np.full(self.nz, self.alpha_m)
        a22 = np.full(self.nz, 1.0 - self.alpha_m - self.alpha_me)

        p00, p01, p11 = self.P_kf[:, 0, 0], self.P_kf[:, 0, 1], self.P_kf[:, 1, 1]
        ap00 = a11 * p00 + a12 * p01
        ap01 = a11 * p01 + a12 * p11
        ap10 = a21 * p00 + a22 * p01
        ap11 = a21 * p01 + a22 * p11

        pp00 = ap00 * a11 + ap01 * a12 + self.Q_kf[0, 0]
        pp01 = ap00 * a21 + ap01 * a22
        pp11 = ap10 * a21 + ap11 * a22 + self.Q_kf[1, 1]

        S = pp00 + self.R_kf
        K0 = pp00 / S
        K1 = pp01 / S
        y_err = np.clip(t_curr - ta_pred, -4.0, 4.0)

        self.x_kf[:, 0] = ta_pred + K0 * y_err
        self.x_kf[:, 1] = np.clip(tm_pred + K1 * y_err, 240.0, 330.0)
        self.P_kf[:, 0, 0] = np.maximum((1.0 - K0) * pp00, 1e-6)
        self.P_kf[:, 0, 1] = (1.0 - K0) * pp01
        self.P_kf[:, 1, 0] = self.P_kf[:, 0, 1]
        self.P_kf[:, 1, 1] = np.maximum(pp11 - K1 * pp01, 1e-5)

        return e_m3, g_pre / np.maximum(denom_pre, 1e-9)

    def _observe(self, reading):
        prev_seen = None if self.seen is None else self.seen.copy()
        noise_before = self.noise.copy()
        super()._observe(reading)

        need_m3 = (self.observer_mode != "m2_only") or (self.occ_innov_source == "kalman")
        if not need_m3:
            self.last_w3 = np.zeros(self.nz, dtype=np.float64)
            return

        if self.x_kf is None:
            self.x_kf = np.column_stack([reading, reading]).astype(np.float64)

        if prev_seen is not None and len(self.applied) >= 2 and len(self.applied_oat) >= 2:
            rec = self.applied[-2]
            oat_prev = self.applied_oat[-2]
            e_m2 = self.innovation.copy()
            e_m3, sens_m3 = self._update_m3(prev_seen, reading, rec, oat_prev)

            # Update causal EWMA MSEs and BMA weights
            self.mse_m2 = 0.96 * self.mse_m2 + 0.04 * (e_m2 * e_m2)
            self.mse_m3 = 0.96 * self.mse_m3 + 0.04 * (e_m3 * e_m3)
            if self.k >= 24:
                raw_w3 = (self.mse_m2 + 1e-4) / (self.mse_m2 + self.mse_m3 + 2e-4)
                self.bma_w3 = 0.90 * self.bma_w3 + 0.10 * np.clip(raw_w3, 0.05, 0.95)
            w3 = self._current_w3()
            self.last_w3 = w3
            e_eff = (1.0 - w3) * e_m2 + w3 * e_m3

            if self.k >= 144:
                self._p1_sq_m2 += e_m2 * e_m2
                self._p1_sq_m3 += e_m3 * e_m3
                self._p1_sq_eff += e_eff * e_eff
                self._p1_eval_steps += 1
                self._p1_w3_sum += w3
                self._p1_w3_n += 1

            if self.observer_mode != "m2_only":
                self.noise = 0.95 * noise_before + 0.05 * np.minimum(np.abs(e_eff), 1.0)

            if self.occ_innov_source == "kalman" and self.k >= 12:
                self.innovation = e_m3
                self.sensitivity = sens_m3

    def _sense(self, obs):
        prev_c1, prev_c2 = self.count_1, self.count_2
        super()._sense(obs)
        if prev_c2 is not None and prev_c1 is not None and self.innovation is not None and self.sensitivity is not None:
            change = prev_c1 - prev_c2
            if abs(change) >= 0.5:
                raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
                surprise = raw - np.median(raw)
                for group in self.members:
                    if group.size >= 4:
                        surprise[group] = raw[group] - np.median(raw[group])
                spread = 1.4826 * float(np.median(np.abs(surprise)))
                self._occ_spread_sum += spread
                self._occ_spread_n += 1
                if round(abs(change)) == 1 and self.nz >= 3:
                    best = float(np.max(surprise))
                    self._occ_snr_ratio_sum += best / max(spread, 1e-6)
                    self._occ_snr_ratio_n += 1

    def _targets_per_ahu(self, obs, estimate, hour, day, outside, water, max_flow):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.last_comfort_now = bool(now)
        count_val = float(obs[self.count_col]) if self.count_col is not None else 1.0
        empty_building = np.isfinite(count_val) and count_val == 0.0 and ((hour - self.day_start) % 24.0) >= self.EMPTY_CONFIRM_HOURS
        self.last_release_active = bool(
            now
            and (not empty_building)
            and self.OCC_ENABLED
            and (not self.sense_dead)
            and (not self.day_off)
            and self.leaving
            and self.released.any()
        )
        self.last_released_mask = self.released.copy() if self.last_release_active else np.zeros(self.nz, dtype=bool)

        engaged_ahu = np.full(self.na, bool(engaged), dtype=bool)
        if (not engaged) and (self.standby_floor_k is not None):
            floor_low = np.full(self.nz, self.standby_floor_k)
            low = floor_low
            for a, group in enumerate(self.members):
                if group.size and np.any(estimate[group] < floor_low[group] + 1.0):
                    engaged_ahu[a] = True
        return low, high, now, engaged_ahu

    def _dispatch_eff(self, group, temp, low, high, gain, tie, pull, outside, water, max_flow, engaged):
        """Exact closed-form fuel-weighted dispatch using blended (gain, tie, pull)."""
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum()),
        }
        if cost_off <= 0.0 or not engaged:
            return off
        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(
            nl + g_heat * (lo - supply), 0.0,
            np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
        )
        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp[None, :], full, least),
        )
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * miss.sum(axis=1)
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {
            "run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best], "miss": float(miss[best].sum()),
        }

    def _effective_model_params(self, now_flag, outside_z, tm_now, mass_now):
        load_m2 = self._mode_load(now_flag)
        g2 = self.gain
        tie2 = self.coupling
        pull2 = load_m2 + tie2 * mass_now

        if self.observer_mode == "m2_only":
            return g2, tie2, pull2

        w3 = self._current_w3()
        self.last_w3 = w3
        mode_f = 1.0 if now_flag else 0.0
        g3 = np.clip(self.rls_theta[:, 0] / 1000.0, 0.25 * self.gain0, 3.5 * self.gain0)
        c_ext = self.rls_theta[:, 1] / 20.0
        c_am = self.rls_theta[:, 2] / 5.0
        q_base = self.rls_theta[:, 3] + self.rls_theta[:, 4] * mode_f + self.rls_bias
        tie3 = (c_ext + c_am) / np.maximum(g3, 1e-9)
        pull3 = (c_ext * outside_z + c_am * tm_now + q_base) / np.maximum(g3, 1e-9)

        g_eff = (1.0 - w3) * g2 + w3 * g3
        tie_eff = (1.0 - w3) * tie2 + w3 * tie3
        pull_eff = (1.0 - w3) * pull2 + w3 * pull3
        return g_eff, tie_eff, pull_eff

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        outside_z = outside[self.zone_ahu] if self.na > 0 else np.full(self.nz, 290.0)
        self._last_outside_obs = outside_z.copy()
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        # Bridge the 1-step sensor reading delay
        est_m2 = reading
        if self.applied:
            est_m2 = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            est_m2 = np.clip(est_m2, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (est_m2 - self.mass)

        if self.observer_mode == "m2_only":
            estimate = est_m2
            tm_now = mass_now
        else:
            tm_now = self.x_kf[:, 1] if self.x_kf is not None else mass_now
            if self.applied and self.applied_oat:
                rec1 = self.applied[-1]
                oat1 = self.applied_oat[-1]
                est_m3, tm_next_m3, _, _, _ = self._m3_step_state(
                    reading, tm_now, rec1[0], rec1[1], rec1[2], oat1, 1.0 if rec1[3] else 0.0
                )
                est_m3 = np.clip(est_m3, reading - 6.0, reading + 6.0)
                w3 = self._current_w3()
                estimate = (1.0 - w3) * est_m2 + w3 * est_m3
                tm_now = tm_next_m3
            else:
                estimate = est_m2

        self._tm_now_est = tm_now
        low, high, now, engaged_ahu = self._targets_per_ahu(
            obs, estimate, hour, day, outside, water, max_flow
        )
        g_eff, tie_eff, pull_eff = self._effective_model_params(now_flag, outside_z, tm_now, mass_now)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch_eff(
                group, estimate[group], low[group], high[group],
                g_eff[group], tie_eff[group], pull_eff[group],
                float(outside[a]), water, max_flow[group], bool(engaged_ahu[a]),
            )
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        self.applied_oat.append(outside_z.copy())
        if len(self.applied) > 4:
            del self.applied[0]
        if len(self.applied_oat) > 4:
            del self.applied_oat[0]

        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }

    def experiment_diagnostics(self):
        out = super().experiment_diagnostics()
        n = max(self._p1_eval_steps, 1)
        out["p1_eval_steps"] = float(self._p1_eval_steps)
        out["p1_rmse1_m2"] = float(np.sqrt(np.mean(self._p1_sq_m2 / n))) if self._p1_eval_steps else 0.0
        out["p1_rmse1_m3"] = float(np.sqrt(np.mean(self._p1_sq_m3 / n))) if self._p1_eval_steps else 0.0
        out["p1_rmse1_eff"] = float(np.sqrt(np.mean(self._p1_sq_eff / n))) if self._p1_eval_steps else 0.0
        if self._p1_eval_steps and self._small_mask.any():
            out["p1_rmse1_m2_small"] = float(np.sqrt(np.mean(self._p1_sq_m2[self._small_mask] / n)))
            out["p1_rmse1_m3_small"] = float(np.sqrt(np.mean(self._p1_sq_m3[self._small_mask] / n)))
            out["p1_rmse1_eff_small"] = float(np.sqrt(np.mean(self._p1_sq_eff[self._small_mask] / n)))
        if self._p1_eval_steps and self._large_mask.any():
            out["p1_rmse1_m2_large"] = float(np.sqrt(np.mean(self._p1_sq_m2[self._large_mask] / n)))
            out["p1_rmse1_m3_large"] = float(np.sqrt(np.mean(self._p1_sq_m3[self._large_mask] / n)))
            out["p1_rmse1_eff_large"] = float(np.sqrt(np.mean(self._p1_sq_eff[self._large_mask] / n)))
        if self._p1_w3_n:
            w3_mean_z = self._p1_w3_sum / self._p1_w3_n
            out["p1_bma_w3_mean"] = float(np.mean(w3_mean_z))
            out["p1_bma_w3_small"] = float(np.mean(w3_mean_z[self._small_mask])) if self._small_mask.any() else 0.0
            out["p1_bma_w3_large"] = float(np.mean(w3_mean_z[self._large_mask])) if self._large_mask.any() else 0.0
        else:
            out["p1_bma_w3_mean"] = 0.0
            out["p1_bma_w3_small"] = 0.0
            out["p1_bma_w3_large"] = 0.0
        out["occ_mean_spread"] = float(self._occ_spread_sum / self._occ_spread_n) if self._occ_spread_n else 0.0
        out["occ_mean_snr_ratio"] = float(self._occ_snr_ratio_sum / self._occ_snr_ratio_n) if self._occ_snr_ratio_n else 0.0
        return out


class RecoveryScheduledPolicy(ScaleAdaptive2StatePolicy):
    """Pillar 3 (E4b): Per-AHU 2-state precomputed-idle bisection recovery scheduler."""

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        observer_mode="bma_2state",
        occ_enabled=True,
        occ_innov_source="m2",
        standby_floor_k=None,
        recovery_enabled=True,
        recompute_every=12,
        max_lookahead_hours=8.0,
        oat_guard_k=1.5,
        cold_oat_thresh_k=285.15,
        **kwargs,
    ):
        self.recovery_enabled = bool(recovery_enabled)
        self.recompute_every = int(recompute_every)
        self.max_lookahead_hours = float(max_lookahead_hours)
        self.oat_guard_k = float(oat_guard_k)
        self.cold_oat_thresh_k = float(cold_oat_thresh_k)
        super().__init__(
            building_meta_data,
            action_spec=action_spec,
            observer_mode=observer_mode,
            occ_enabled=occ_enabled,
            occ_innov_source=occ_innov_source,
            standby_floor_k=standby_floor_k,
            **kwargs,
        )

    def reset(self):
        super().reset()
        self._ahu_plan_cache = {}
        self._p3_sched_ms_total = 0.0
        self._p3_sched_calls = 0
        self._p3_mode_picks = {"linear": 0, "cap": 0, "two_stage": 0}
        self._p3_saturated_starts = 0

    def _ahu_night_params(self, group):
        """Extract 2-state night dynamics (night mode=0) for an AHU group."""
        w3 = self._current_w3()[group]
        if self.observer_mode == "m2_only":
            g = self.gain[group]
            c_ext = np.zeros_like(g)
            c_am = g * self.coupling[group]
            q0 = g * self.load[group]
            am = np.full_like(g, self.MASS_RATE)
            ame = np.zeros_like(g)
        else:
            g2 = self.gain[group]
            c_ext2 = np.zeros_like(g2)
            c_am2 = g2 * self.coupling[group]
            q02 = g2 * self.load[group]

            g3 = np.clip(self.rls_theta[group, 0] / 1000.0, 0.25 * self.gain0[group], 3.5 * self.gain0[group])
            c_ext3 = self.rls_theta[group, 1] / 20.0
            c_am3 = self.rls_theta[group, 2] / 5.0
            q03 = self.rls_theta[group, 3] + self.rls_bias[group]

            g = (1.0 - w3) * g2 + w3 * g3
            c_ext = (1.0 - w3) * c_ext2 + w3 * c_ext3
            c_am = (1.0 - w3) * c_am2 + w3 * c_am3
            q0 = (1.0 - w3) * q02 + w3 * q03
            am = (1.0 - w3) * self.MASS_RATE + w3 * self.alpha_m
            ame = w3 * self.alpha_me
        return g, c_ext, c_am, q0, am, ame

    def _solve_ahu_recovery(self, a, group, ta0, tm0, comfort_lo_g, oat_now, water, max_flow_g, H):
        """Precompute idle trajectory once, then run fast O(log H) bisection per mode."""
        t0 = time.perf_counter()
        g, c_ext, c_am, q0, am, ame = self._ahu_night_params(group)
        keep_m = 1.0 - am - ame
        denom_off = 1.0 + c_ext + c_am
        inv_g_off = denom_off / np.maximum(g, 1e-9)
        inv_mf = 1.0 / np.maximum(max_flow_g, 0.01)
        area_g = self.area[group]
        area_w = area_g / max(float(area_g.sum()), 1e-9)
        tw = max(float(water), self.HOT_WATER_ACTIVE)
        oat_c = float(oat_now) - self.oat_guard_k
        fl = float(self.standby_floor_k) if self.standby_floor_k is not None else 200.0
        w_const = self.COIL_WK * math.sqrt(20.0)
        recirc = self.RECIRCULATION_CAP
        air_wk = self.AIR_WK
        t_dis = self.DISCHARGE_LIMIT
        e_wt = self.ELECTRIC_WEIGHT
        comf_w = self.COMFORT_W_PER_K

        base_term = c_ext * oat_c + q0
        ame_oat = ame * oat_c
        oa_term = (1.0 - recirc) * oat_c
        inv_09 = (2.0 - recirc) / 0.9

        def step_control(ta, tm, tgt_vec):
            ta_off = (ta + base_term + c_am * tm) / denom_off
            if (ta_off >= tgt_vec).all():
                tm_n = keep_m * tm + am * ta + ame_oat
                return ta_off, tm_n, 0.0
            t_ret = float(np.dot(ta, area_w))
            t_sa = min(recirc * t_ret + oa_term, 305.0)
            gap_req = np.maximum(tgt_vec - ta_off, 0.0)
            q_net_req = gap_req * inv_g_off
            w_cap = w_const * max(tw - t_sa, 0.0)
            denom_air = np.maximum(t_dis - tgt_vec, 0.5)
            f_req = np.minimum(q_net_req / (air_wk * denom_air), w_cap / (air_wk * max(t_dis - t_sa, 0.5)))
            ratio = float(np.max(f_req * inv_mf))
            pressure = 200.0 if ratio <= 0.316227766 else (2000.0 if ratio >= 1.0 else 2000.0 * ratio * ratio)
            f_full = max_flow_g * math.sqrt(pressure / 2000.0)
            damper = np.clip(f_req / np.maximum(f_full, 1e-6), 0.10, 1.0)
            F = damper * f_full
            G_z = air_wk * F
            Q_coil = np.minimum(
                np.maximum(gap_req * inv_g_off + G_z * (tgt_vec - t_sa), 0.0),
                np.minimum(G_z * max(t_dis - t_sa, 0.0), w_cap),
            )
            ta_n = (ta + g * (G_z * t_sa + Q_coil) + base_term + c_am * tm) / (denom_off + g * G_z)
            tm_n = keep_m * tm + am * ta + ame_oat
            p_fan = float(F.sum()) * pressure * inv_09
            step_w = e_wt * p_fan + float(Q_coil.sum())
            return ta_n, tm_n, step_w

        # 1) Precompute idle trajectory prefix [0..H] once
        ta_idle = [ta0.copy()]
        tm_idle = [tm0.copy()]
        idle_cost = [0.0]
        if fl <= 240.0:
            for _ in range(H):
                ta_c, tm_c = ta_idle[-1], tm_idle[-1]
                ta_idle.append((ta_c + base_term + c_am * tm_c) / denom_off)
                tm_idle.append(keep_m * tm_c + am * ta_c + ame_oat)
                idle_cost.append(0.0)
        else:
            fl_vec = np.full_like(ta0, fl)
            for _ in range(H):
                ta_n, tm_n, c_step = step_control(ta_idle[-1], tm_idle[-1], fl_vec)
                ta_idle.append(ta_n)
                tm_idle.append(tm_n)
                idle_cost.append(idle_cost[-1] + c_step)

        two_stage_mid = np.minimum(comfort_lo_g - 3.5, np.maximum(fl + 4.0, 287.15))

        def sim_from(start_idx, mode):
            ta = ta_idle[start_idx].copy()
            tm = tm_idle[start_idx].copy()
            cost = idle_cost[start_idx]
            ramp_len = max(H - start_idx, 1)
            ta_start = ta.copy()
            split = start_idx + int(0.60 * ramp_len)
            for k in range(start_idx, H):
                if mode == "cap":
                    tgt = comfort_lo_g
                elif mode == "two_stage":
                    tgt = two_stage_mid if k < split else comfort_lo_g
                else:
                    frac = (k - start_idx + 1) / ramp_len
                    tgt = ta_start + frac * (comfort_lo_g - ta_start)
                ta, tm, c_step = step_control(ta, tm, tgt)
                cost += c_step
            miss_vec = np.maximum(comfort_lo_g - ta, 0.0)
            max_miss = float(np.max(miss_vec))
            # Comfort-inclusive objective (prevents NB2 saturation metric trap)
            regret_w = comf_w * float(np.sum(miss_vec + 2.0 * miss_vec * miss_vec))
            return cost + regret_w, max_miss

        best_obj = float("inf")
        best_start = 0
        best_mode = "cap"
        best_miss = float("inf")
        best_cap_start = 0
        tol_k = 0.05

        # Fast saturation check: "cap" from step 0 is the strongest possible heating trajectory.
        # If even "cap" at start=0 misses comfort, start immediately in "cap" without extra searches.
        c0_cap, m0_cap = sim_from(0, "cap")
        if m0_cap > tol_k:
            self._p3_saturated_starts += 1
            self._p3_mode_picks["cap"] = self._p3_mode_picks.get("cap", 0) + 1
            self._p3_sched_ms_total += (time.perf_counter() - t0) * 1000.0
            self._p3_sched_calls += 1
            return {
                "start_abs": self.k,
                "end_abs": self.k + H,
                "mode": "cap",
                "floor_k": fl,
                "solved_step": self.k,
                "solved_oat": float(oat_now),
            }

        # Coarse 15-min grid bisection (stride=3, max 5 evals) for ("cap", "linear")
        for rmode in ("cap", "linear"):
            c0, m0 = (c0_cap, m0_cap) if rmode == "cap" else sim_from(0, rmode)
            cand_idx, cand_obj, cand_miss = 0, c0, m0
            if m0 <= tol_k:
                lo_g, hi_g = 1, max(1, (H - 1) // 3)
                while lo_g <= hi_g:
                    mid_g = (lo_g + hi_g) // 2
                    mid = min(H - 1, mid_g * 3)
                    cm, mm = sim_from(mid, rmode)
                    if mm <= tol_k:
                        cand_idx, cand_obj, cand_miss = mid, cm, mm
                        lo_g = mid_g + 1
                    else:
                        hi_g = mid_g - 1
            if rmode == "cap":
                best_cap_start = cand_idx
            if (cand_miss <= tol_k and best_miss > tol_k) or (
                (cand_miss <= tol_k) == (best_miss <= tol_k) and cand_obj < best_obj
            ):
                best_obj = cand_obj
                best_start = cand_idx
                best_mode = rmode
                best_miss = cand_miss

        # Evaluate two_stage at 1 candidate point (30 min earlier than cap start) at near-zero cost
        if H >= 18:
            ts_start = max(0, best_cap_start - 6)
            c_ts, m_ts = sim_from(ts_start, "two_stage")
            if (m_ts <= tol_k and best_miss > tol_k) or (
                (m_ts <= tol_k) == (best_miss <= tol_k) and c_ts < best_obj
            ):
                best_obj = c_ts
                best_start = ts_start
                best_mode = "two_stage"
                best_miss = m_ts

        self._p3_mode_picks[best_mode] = self._p3_mode_picks.get(best_mode, 0) + 1
        self._p3_sched_ms_total += (time.perf_counter() - t0) * 1000.0
        self._p3_sched_calls += 1
        return {
            "start_abs": self.k + best_start,
            "end_abs": self.k + H,
            "mode": best_mode,
            "floor_k": fl,
            "solved_step": self.k,
            "solved_oat": float(oat_now),
        }

    def _targets_per_ahu(self, obs, estimate, hour, day, outside, water, max_flow):
        low, high, now, engaged_ahu = super()._targets_per_ahu(
            obs, estimate, hour, day, outside, water, max_flow
        )
        if not self.recovery_enabled or now:
            if now:
                self._ahu_plan_cache.clear()
            return low, high, now, engaged_ahu

        wait = self._hours_to_start(hour, day)
        if not (0.5 < wait <= self.max_lookahead_hours):
            if wait > self.max_lookahead_hours:
                self._ahu_plan_cache.clear()
            return low, high, now, engaged_ahu

        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        tm_now = getattr(self, "_tm_now_est", self.mass)

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            gap_a = float(np.max(comfort_low[group] - estimate[group]))
            if float(outside[a]) >= self.cold_oat_thresh_k or gap_a <= 0.25:
                continue

            H_rem = max(1, min(int(round(wait * 12.0)) - 2, int(self.max_lookahead_hours * 12)))
            plan = self._ahu_plan_cache.get(a)
            already_started = (plan is not None) and (self.k >= plan["start_abs"])
            eff_every = min(6, self.recompute_every) if (plan is not None and 0 < (plan["start_abs"] - self.k) <= 18) else self.recompute_every
            stale = (
                plan is None
                or ((not already_started) and (self.k - plan["solved_step"]) >= eff_every)
                or abs(float(outside[a]) - plan["solved_oat"]) > 3.0
                or self.k >= plan["end_abs"]
            )
            if stale and H_rem >= 2:
                plan = self._solve_ahu_recovery(
                    a, group, estimate[group], tm_now[group],
                    comfort_low[group], float(outside[a]), water, max_flow[group], H_rem,
                )
                self._ahu_plan_cache[a] = plan

            if plan is None:
                continue

            if self.k < plan["start_abs"]:
                # Stay idle (unless standby floor safety check on this AHU requires heat)
                if self.standby_floor_k is not None and np.any(estimate[group] < self.standby_floor_k + 1.0):
                    low[group] = np.full(group.size, self.standby_floor_k)
                    engaged_ahu[a] = True
                else:
                    engaged_ahu[a] = False
            else:
                self.morning_checked = False
                engaged_ahu[a] = True
                if plan["mode"] == "cap":
                    low[group] = comfort_low[group]
                elif plan["mode"] == "two_stage":
                    span = max(plan["end_abs"] - plan["start_abs"], 1)
                    if (self.k - plan["start_abs"]) < 0.60 * span:
                        low[group] = np.minimum(comfort_low[group] - 3.5, np.maximum(plan["floor_k"] + 4.0, 287.15))
                    else:
                        low[group] = comfort_low[group]
                else:
                    steps_left = max(1.0, float(plan["end_abs"] - self.k))
                    ramp_lo = np.where(
                        estimate[group] < comfort_low[group],
                        estimate[group] + (comfort_low[group] - estimate[group]) / steps_left,
                        comfort_low[group],
                    )
                    low[group] = np.minimum(ramp_lo, comfort_low[group])
                high[group] = comfort_high[group]
        return low, high, now, engaged_ahu

    def experiment_diagnostics(self):
        out = super().experiment_diagnostics()
        out["p3_sched_calls"] = float(self._p3_sched_calls)
        out["p3_sched_ms_total"] = float(self._p3_sched_ms_total)
        out["p3_sched_ms_per_call"] = float(self._p3_sched_ms_total / max(self._p3_sched_calls, 1))
        out["p3_sched_ms_amortized"] = float(self._p3_sched_ms_total / max(self.k, 1))
        out["p3_picks_linear"] = float(self._p3_mode_picks.get("linear", 0))
        out["p3_picks_cap"] = float(self._p3_mode_picks.get("cap", 0))
        out["p3_picks_two_stage"] = float(self._p3_mode_picks.get("two_stage", 0))
        out["p3_saturated_starts"] = float(self._p3_saturated_starts)
        return out


class SafeSubmissionMixin:
    """Mixin placed before Policy class in MRO to guard get_action against NaN/exceptions."""

    def get_action(self, obs):
        try:
            act = super().get_action(obs)
            cont = np.clip(np.nan_to_num(np.asarray(act["continuous_action"], dtype=np.float32), nan=-1.0), -1.0, 1.0)
            disc = np.clip(np.asarray(act["discrete_action"], dtype=np.int32), 0, 1)
            safe_act = {"continuous_action": cont, "discrete_action": disc}
            self._safe_last_action = safe_act
            return safe_act
        except Exception:
            self._safe_guarded_steps = getattr(self, "_safe_guarded_steps", 0) + 1
            if getattr(self, "_safe_last_action", None) is not None:
                return self._safe_last_action
            nc = int(getattr(self, "n_continuous", getattr(self, "nc", 1)))
            nd = int(getattr(self, "n_discrete", getattr(self, "nd", 1)))
            return {
                "continuous_action": np.zeros(nc, dtype=np.float32),
                "discrete_action": np.ones(nd, dtype=np.int32),
            }


class SafePolicyWrapper:
    """Wrap any policy to guarantee finite clipped actions without crashing episodes."""

    def __init__(self, inner_policy):
        self.inner = inner_policy
        self.last_action = None
        self.guarded_steps = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get_action(self, obs):
        try:
            act = self.inner.get_action(obs)
            cont = np.clip(np.nan_to_num(np.asarray(act["continuous_action"], dtype=np.float32), nan=-1.0), -1.0, 1.0)
            disc = np.clip(np.asarray(act["discrete_action"], dtype=np.int32), 0, 1)
            safe_act = {"continuous_action": cont, "discrete_action": disc}
            self.last_action = safe_act
            return safe_act
        except Exception:
            self.guarded_steps += 1
            if self.last_action is not None:
                return self.last_action
            nc = int(getattr(self.inner, "n_continuous", getattr(self.inner, "nc", 1)))
            nd = int(getattr(self.inner, "n_discrete", getattr(self.inner, "nd", 1)))
            return {
                "continuous_action": np.zeros(nc, dtype=np.float32),
                "discrete_action": np.ones(nd, dtype=np.int32),
            }

from kaggle_evaluation import smart_buildings_inference_server
_SPEC_KW = {'observer_mode': 'bma_2state', 'occ_enabled': True, 'occ_innov_source': 'm2', 'recovery_enabled': True, 'standby_floor_k': 277.0}
class SubmissionPolicy(SafeSubmissionMixin, RecoveryScheduledPolicy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, **_SPEC_KW)
smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=str(DATA_ROOT))
