"""Time-of-use aware electricity weight for the v6 operating-point search.

TouPolicy(KnobPolicy): identical to KnobPolicy except that the electric-energy term of the one-step search
(`_search`) is multiplied by w(h) = true marginal loss weight of one joule of electricity at the current hour,
divided by its mean over the weekday occupied hours 7..18.  tou=False -> multiplier exactly 1.0 (bit-exact v6).

True marginal weight of 1 W of electricity at hour h (reward code, all weights sum to 1):
    energy:  we * p(h) / (p(h)*Re + pg*Rg)      p = electricity price, pg = gas price per J (month), Re/Rg = max rates
    carbon:  wc * c(h) / (c(h)*Re + cg*Rg)      c = grid carbon rate, cg = gas carbon rate
The normalisation denominators contain the SAME price/carbon of hour h, so the price cancels partly: the weight
varies only about +-3% over the day (see _weights()).  Weekday/weekend taken from dow_sin/cos in the observation
(Mon=0 as in KnobPolicy._early_recovery); weekends use the flat 16 c/kWh price.  Gas price: annual mean (month is
not observed; July vs November changes the relative weights by < 0.3%).  Re/Rg = 320 kW / 820 kW (all scenarios
checked; they only enter through the ratio).

tou_gain g >= 0 scales the deviation from 1:  mult = 1 + g*(w-1)   (g=1 is the true weight; g>1 only a diagnostic).
precool (K) > 0 lowers the upper target band edge by that many K during weekday hours before 12:00 (cheap hours),
only while the comfort mode is on, so the building is pre-cooled with the cheaper electricity.
"""
import math

import numpy as np

from sb_knobs import KnobPolicy, _V4

CARBON = (88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183, 89.70663283, 93.97947901,
          98.85868291, 100.7853521, 101.3866866, 101.7795612, 102.5919168, 103.4403736, 104.1380294, 104.7359292,
          102.0714466, 97.04226176, 93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995)
PRICE_WD = (16.,) * 6 + (18.,) * 6 + (20.,) * 7 + (16.,) * 5
PRICE_WE = (16.,) * 24
RE, RG = 320000., 820000.                      # max electricity / gas rate [W]
GAS_PRICE = 7.5                                # $/MMBtu-ish (annual mean of GAS_PRICE_BY_MONTH_SOURCE)
KWH_PER_KFT3, J_PER_KWH, GAS_CO2 = 293.07107, 3.6e6, 53.12
WE, WC = .2, .2


def _weights(gas_price=GAS_PRICE):
    """(24,) weekday and weekend marginal loss weights per W of electricity (relative to nothing; raw)."""
    gp = gas_price / KWH_PER_KFT3 / J_PER_KWH
    gc = GAS_CO2 / KWH_PER_KFT3 / J_PER_KWH
    out = []
    for price in (PRICE_WD, PRICE_WE):
        w = []
        for h in range(24):
            p = price[h] / 100. / J_PER_KWH
            c = CARBON[h] / 1e6 / 3600.
            w.append(WE * p / (p * RE + gp * RG) + WC * c / (c * RE + gc * RG))
        out.append(np.array(w))
    return out


class TouPolicy(KnobPolicy):
    def __init__(self, building_meta_data, action_spec, tou=True, tou_gain=1., precool=0., **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.tou, self.tou_gain, self.precool = bool(tou), float(tou_gain), float(precool)
        wd, we = _weights()
        ref = wd[7:19].mean()
        self._mult = (wd / ref, we / ref)
        self._w = 1.0
        self._hour = 0
        self._weekend = False

    def _weekday_of(self, obs):
        if 'dow_sin_000' not in self.idx or 'dow_cos_000' not in self.idx:
            return 0                                      # fallback: assume weekday schedule
        angle = math.atan2(obs[self.idx['dow_sin_000']], obs[self.idx['dow_cos_000']]) % (2 * math.pi)
        return int(round(angle * 7 / (2 * math.pi))) % 7

    def get_action(self, obs):
        obs = np.asarray(obs, float)
        self._hour = int(self._clock(obs)) % 24
        self._weekend = self._weekday_of(obs) >= 5
        if self.tou:
            m = self._mult[1 if self._weekend else 0][self._hour]
            self._w = 1.0 + self.tou_gain * (m - 1.0)
        else:
            self._w = 1.0
        return super().get_action(obs)

    def _targets(self, obs, t):
        lo, hi, now = super()._targets(obs, t)
        if self.precool > 0 and now and not self._weekend and 7 <= self._hour < 12:
            hi = hi - self.precool
        return lo, hi, now

    # verbatim copy of KnobPolicy._search; the ONLY change is the factor self._w on the electric energy term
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
        energy = self._w*(F.sum(axis=1)*(pressure*(2-rec)/.9+self.AIR*np.maximum(mixed-sa[:,0],0)/3.5))
        loss = energy+self.gas_weight*Q.sum(axis=1)+65000*np.sum(err+2*err**2,axis=1)
        offerr = np.maximum(l-t-d,0)+np.maximum(t+d-h,0)
        best = np.argmin(loss)
        if 65000*np.sum(offerr+2*offerr**2)<=loss[best]:
            return 0,305.,0.,.7,np.full(len(ids),.1),np.zeros(len(ids)),np.full(len(ids),mixed[best]),np.zeros(len(ids))
        return 1,setpoint[best],pressure[best],rec[best],damper[best],G[best],np.full(len(ids),sa[best,0]),Q[best]
