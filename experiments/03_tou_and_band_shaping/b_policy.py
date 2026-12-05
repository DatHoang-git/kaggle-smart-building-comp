"""BandPolicy: multi-step band shaping on top of KnobPolicy (v6 + knobs).

mode='cool': on weekdays, while the comfort mode is on and the clock hour is in [pre_hours[0], pre_hours[1]),
             the upper band edge `hi` is lowered by pre_depth K (never below lo+0.3 K, never raised).
mode='heat': same but the lower edge `lo` is raised by pre_depth K in the window heat_hours
             (default (12, 16)), never above hi-0.3 K, never lowered.
pre_depth=0 -> targets untouched (bit-exact KnobPolicy).
"""
import math

import numpy as np

from sb_knobs import KnobPolicy


class BandPolicy(KnobPolicy):
    def __init__(self, building_meta_data, action_spec, mode='cool', pre_hours=(6, 10), pre_depth=0.,
                 heat_hours=(12, 16), **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        assert mode in ('cool', 'heat')
        self.mode, self.pre_depth = mode, float(pre_depth)
        self.pre_hours = tuple(float(x) for x in (pre_hours if mode == 'cool' else heat_hours))
        self._hour = 0
        self._weekend = False

    def _weekday_of(self, obs):
        if 'dow_sin_000' not in self.idx or 'dow_cos_000' not in self.idx:
            return 0
        angle = math.atan2(obs[self.idx['dow_sin_000']], obs[self.idx['dow_cos_000']]) % (2 * math.pi)
        return int(round(angle * 7 / (2 * math.pi))) % 7

    def _targets(self, obs, t):
        lo, hi, now = super()._targets(obs, t)
        if self.pre_depth <= 0 or not now:
            return lo, hi, now
        hour = int(self._clock(obs) + 1e-6) % 24
        self._hour = hour
        self._weekend = self._weekday_of(obs) >= 5
        if self._weekend or not (self.pre_hours[0] <= hour < self.pre_hours[1]):
            return lo, hi, now
        if self.mode == 'cool':
            hi = np.minimum(hi, np.maximum(hi - self.pre_depth, lo + 0.3))
        else:
            lo = np.maximum(lo, np.minimum(lo + self.pre_depth, hi - 0.3))
        return lo, hi, now
