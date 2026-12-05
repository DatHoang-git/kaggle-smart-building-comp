"""w4: v6 + zone-specific early start. Subclass of KnobPolicy (sb_knobs.py untouched).

Each weekday, when the schedule is within zs_max hours of the morning start, every zone gets its own lead time
    lead_i = clip( zs_mass * C_i * dT_i / Qex_i , 0, zs_max )   [hours]
with C_i = 3e5/theta5_i  (J/K, fast RLS capacity), dT_i = comfort_lo - T_i at window entry (latched),
Qex_i = max(Qcap_i - Qneed_i, 0.1 Qcap_i): net heat the actuators can deliver (VAV flow/water/discharge-cap model, mixed air at
rec=0.7) minus the steady heat the RLS says is needed to hold comfort_lo (unoccupied mode). zs_mass is the ratio of
real recovery capacity (slab+walls) to the fast RLS capacity. From lead_i on, zone i's lower bound ramps from eco_lo to
comfort_lo exactly like the v6 early window, and is applied on top of (max with) the v6 group early recovery.
"""
import math
import numpy as np
from sb_knobs import KnobPolicy


class ZonePolicy(KnobPolicy):
    def __init__(self, building_meta_data, action_spec, zs_mass=10., zs_max=6., **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.zs_mass = float(zs_mass)
        self.zs_max = float(zs_max)
        self.zs_lead = None
        self.zs_log = []

    def _capacity(self, tz, sa, tw, flow):
        cw = self.WATER * math.sqrt(20.)
        gmax = self.AIR * flow
        gstar = cw * np.maximum(tw - sa, 0) / np.maximum(self.DISCHARGE - sa, .5)
        best = None
        for G in (np.clip(gstar, self.AIR * .063, gmax), gmax):
            net = G * (sa - tz) + np.minimum(cw * np.maximum(tw - sa, 0), G * np.maximum(self.DISCHARGE - sa, 0))
            best = net if best is None else np.maximum(best, net)
        return best

    def _early_recovery(self, obs, t, lo, hi, now):
        lo, hi, now = super()._early_recovery(obs, t, lo, hi, now)
        hour = self._clock(obs)
        remaining = (self.start - hour) % 24
        if self.zs_max <= 0 or now or remaining > self.zs_max:
            self.zs_lead = None
            return lo, hi, now
        angle = math.atan2(obs[self.idx['dow_sin_000']], obs[self.idx['dow_cos_000']]) % (2 * math.pi)
        weekday = int(round(angle * 7 / (2 * math.pi))) % 7
        if weekday >= 5:
            return lo, hi, now
        if self.zs_lead is None:
            outside = np.array([self._read(obs, i, 'outside_air_temperature_sensor', 290.) for i in self.out_obs])[self.za]
            tin = np.zeros(self.nz)
            for g in self.groups:
                tin[g] = np.average(t[g], weights=self.area[g])
            sa = np.minimum(.7 * tin + .3 * outside, 305.)
            tw = self._read(obs, self.w_obs, 'supply_water_temperature_sensor', 340.)
            flow = np.full(self.nz, 2.)
            valid = self.flow_obs >= 0
            flow[valid] = obs[self.flow_obs[valid]]
            flow = np.where(np.isfinite(flow) & (flow > 0), np.clip(flow, .01, 100), 2.)
            tb = self.comfort[0]
            th = self.theta
            need = -(th[:, 0] + th[:, 1] * (outside - tb) / 20 + self.bias) / th[:, 5] * 1000
            cap = self._capacity(np.full(self.nz, tb), sa, tw, flow)
            ex = np.maximum(cap - np.maximum(need, 0), .1 * np.maximum(cap, 1.))
            cfast = 3e5 / th[:, 5]
            dT = np.maximum(tb - t, 0)
            self.zs_lead = np.clip(self.zs_mass * cfast * dT / ex / 3600., 0, self.zs_max)
            self.zs_log.append((self.step, self.zs_lead.copy()))
        lead = np.maximum(self.zs_lead, 1e-6)
        progress = np.clip(1 - remaining / lead, 0, 1)
        active = self.zs_lead > .05
        target = self.eco[0] + progress * (self.comfort[0] - self.eco[0]) + self.margin
        target = np.minimum(target, t + np.maximum(target - t, 0) / self.recovery)
        lo = np.where(active & (remaining <= self.zs_lead), np.maximum(lo, target), lo)
        return lo, hi, now
