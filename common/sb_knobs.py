"""Experiment knobs on top of the Causal Adaptive v6 controller.

All defaults reproduce v6 exactly (same actions bit for bit). Change one knob at a time.

Knob                Default  What it does
------------------  -------  --------------------------------------------------------------
gas_weight          0.30     weight of gas heat in the operating-point search loss
water_target        345.0    hot-water supply setpoint [K] while heating is (recently) needed
water_hold          864      steps to keep water_target after the last heating need (864 = 3 days)
water_cold          310.0    water setpoint [K] once the hold has expired
setback_frac        None     off-hours lower bound: 0 -> 274 K (v6 behaviour), 1 -> eco window low
prestart            1.0      hours of linear pre-conditioning ramp before the morning start
arrival_lead        0.25     hours (size scaled) of final recovery lead before the morning start
early_hours         2.0      v6 early-heating window [h]; 0 disables it
early_thresh        6.0      v6: a group heats early only if mean temp is this many K below comfort
margin              0.08     comfort padding [K] inside the comfort window
reserve             0.5      how strongly recent prediction error widens the padding
recovery            1.0      >1 means recover out-of-band zones more gently (divides the gap)
cold_clip           8.0      v4: clip of the predicted cold drift [K]
size_power          0.5      v4: exponent of the zone-size scaling of margins and lead
rec_max             0.7      v3 search: cap on the recirculation fraction (0.7 = at least 30% outside air)
"""
import math

import numpy as np

try:  # module mode
    from causal_base import AdaptiveHVACPolicy as _V6, Supervisor as _V4
except ImportError:  # inlined by build_submission.py (names already defined above)
    pass

# --- BEGIN KNOBS ---


class KnobPolicy(_V6):
    """v6 with extra experiment knobs. See module docstring."""

    def __init__(self, building_meta_data, action_spec, early_hours=2., early_thresh=6.,
                 setback_frac=None, water_hold=864, water_cold=310., rec_max=.7, **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.early_hours = float(early_hours)
        self.early_thresh = float(early_thresh)
        self.setback_frac = setback_frac
        self.water_hold = int(water_hold)
        self.water_cold = float(water_cold)
        self.rec_max = float(rec_max)

    # -- v6 early recovery, same structure as v6 but with the two constants exposed ----------
    def _early_recovery(self, obs, t, lo, hi, now):
        hour = self._clock(obs)
        remaining = (self.start - hour) % 24
        if self.early_hours <= 0 or now or remaining > self.early_hours:
            self.early_mask = None
            return lo, hi, now
        if 'dow_sin_000' not in self.idx or 'dow_cos_000' not in self.idx:
            return lo, hi, now
        angle = math.atan2(obs[self.idx['dow_sin_000']], obs[self.idx['dow_cos_000']]) % (2 * math.pi)
        weekday = int(round(angle * 7 / (2 * math.pi))) % 7
        if weekday >= 5:
            return lo, hi, now
        if self.early_mask is None:
            self.early_mask = np.zeros(self.nz, bool)
            for ids in self.groups:
                self.early_mask[ids] = float(np.mean(self.comfort[0] - t[ids])) > self.early_thresh
        progress = np.clip(1 - remaining / self.early_hours, 0, 1)
        target = self.eco[0] + progress * (self.comfort[0] - self.eco[0]) + self.margin
        target = np.minimum(target, t + np.maximum(target - t, 0) / self.recovery)
        lo = np.where(self.early_mask, np.maximum(lo, target), lo)
        return lo, hi, now

    # -- off-hours (setback) lower bound ------------------------------------------------------
    def _is_setback(self, obs, now):
        soon = bool(obs[self.idx['comfort_mode_soon']] > .5)
        occupied = float(obs[self.idx['num_occupants']]) if 'num_occupants' in self.idx else 1.
        hour = self._clock(obs)
        comfort_branch = now and not (occupied == 0 and .5 - 1e-6 <= (hour - self.start) % 24 < (self.end - self.start) % 24)
        prestart_branch = soon and not now
        return (not comfort_branch) and (not prestart_branch)

    def _targets(self, obs, t):
        lo, hi, now = _V4._targets(self, obs, t)          # v3 + v4 logic
        lo, hi, now = self._early_recovery(obs, t, lo, hi, now)  # v6 logic
        if self.setback_frac is not None and self._is_setback(obs, now):
            floor = 274. + float(self.setback_frac) * (float(self.eco[0]) - 274.)
            lo = np.maximum(lo, floor)
            lo = np.minimum(lo, t + np.maximum(lo - t, 0) / self.recovery)
        return lo, hi, now

    # -- operating-point search: verbatim copy of v3 _search, except the recirculation cap ------------
    def _search(self, ids, t, drift, lo, hi, flow, oat, tw):
        t,d,l,h,g,f = t[ids],drift[ids],lo[ids],hi[ids],self._response()[ids],flow[ids]
        tin = np.average(t,weights=self.area[ids])
        sat = np.arange(285.,305.01,.5)
        sat = np.r_[sat,np.clip(np.min(h)-1.5,285,305)]
        setpoint = np.repeat(sat,2)
        rec = np.full(setpoint.shape,.7)
        if oat<tin-.5:
            rec[1::2] = np.clip((sat-oat)/(tin-oat),0,self.rec_max)
        mixed = rec*tin+(1-rec)*oat
        sa = np.minimum(mixed,setpoint)[:,None]
        cool = np.maximum(t+d-h,0)*1000/g
        heat = np.maximum(l-t-d,0)*1000/g
        fc = cool[None,:]/(self.AIR*np.maximum(h[None,:]-sa,.05))
        fh = heat[None,:]/(self.AIR*np.maximum(self.DISCHARGE-l[None,:],.5))
        water_cap = self.WATER*np.sqrt(20)*np.maximum(tw-sa,0)
        fh = np.minimum(fh,water_cap/(self.AIR*np.maximum(self.DISCHARGE-sa,.1)))
        need = np.maximum(fc,fh)
        pressure = np.clip(2000*np.max(need/f[None,:],axis=1)**2,200,2000)
        damper = np.clip(need/(f[None,:]*np.sqrt(pressure[:,None]/2000)),.1,1)
        F = damper*f[None,:]*np.sqrt(pressure[:,None]/2000)
        G = self.AIR*F
        Q = np.minimum(np.maximum((l-t-d)[None,:]*1000/g[None,:]+G*(l[None,:]-sa),0),
                       np.minimum(G*np.maximum(self.DISCHARGE-sa,0),water_cap))
        pred = (t+d+g[None,:]*(G*sa+Q)/1000)/(1+g[None,:]*G/1000)
        err = np.maximum(l-pred,0)+np.maximum(pred-h,0)
        energy = F.sum(axis=1)*(pressure*(2-rec)/.9+self.AIR*np.maximum(mixed-sa[:,0],0)/3.5)
        loss = energy+self.gas_weight*Q.sum(axis=1)+65000*np.sum(err+2*err**2,axis=1)
        offerr = np.maximum(l-t-d,0)+np.maximum(t+d-h,0)
        best = np.argmin(loss)
        if 65000*np.sum(offerr+2*offerr**2)<=loss[best]:
            return 0,305.,0.,.7,np.full(len(ids),.1),np.zeros(len(ids)),np.full(len(ids),mixed[best]),np.zeros(len(ids))
        return 1,setpoint[best],pressure[best],rec[best],damper[best],G[best],np.full(len(ids),sa[best,0]),Q[best]

    # -- hot-water hold time and cold setpoint ---------------------------------------------------
    def get_action(self, obs):
        action = super().get_action(obs)
        if (self.water_hold != 864 or self.water_cold != 310.) and self.water:
            # super() already advanced self.step; the decision above used self.step - 1
            hot = (self.step - 1) - self.last_heat < self.water_hold
            target = self.water_target if hot else self.water_cold
            c = action['continuous_action']
            c[self.water[0]] = self._encode('supply_water_temperature_setpoint', target, (310, 350))
            action['continuous_action'] = np.clip(c, -1., 1.).astype(np.float32)
        return action

# --- END KNOBS ---
