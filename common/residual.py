"""Learned residual layer on top of the Causal Adaptive v6 controller (MIT).

a = clip(a_v6 + alpha * f_theta(s)) on three continuous action groups of the AHUs:
supply-air-temperature setpoint, supply static pressure, and the hot-water setpoint.
f_theta is a tiny MLP (7 -> 8 -> 3). theta = 0 (W2 = 0) reproduces v6 bit for bit.
Only the 91 numbers in theta are learned (evolution strategies, see es_train.py).
"""
import numpy as np

try:
    from sb_knobs import KnobPolicy as _Knob
except ImportError:  # inlined by the submission builder
    pass

N_IN, N_HID, N_OUT = 7, 8, 3
N_PARAMS = N_IN * N_HID + N_HID + N_HID * N_OUT + N_OUT
ALPHA = np.array([.15, .15, .0])           # max shift in normalised action units: SAT, pressure, water (water off: billing seam B1)


def theta0(seed=0):
    """Fixed random first layer, zero output layer: the layer starts as the identity on v6."""
    rng = np.random.RandomState(seed)
    th = np.zeros(N_PARAMS)
    th[:N_IN * N_HID] = rng.randn(N_IN * N_HID) / np.sqrt(N_IN)
    return th


def unpack(th):
    th = np.asarray(th, float)
    i = N_IN * N_HID
    W1 = th[:i].reshape(N_IN, N_HID); b1 = th[i:i + N_HID]; i += N_HID
    W2 = th[i:i + N_HID * N_OUT].reshape(N_HID, N_OUT); b2 = th[i + N_HID * N_OUT:]
    return W1, b1, W2, b2


class ResidualPolicy(_Knob):
    def __init__(self, building_meta_data, action_spec, theta=None, **kwargs):
        super().__init__(building_meta_data, action_spec, **kwargs)
        self.res_theta = np.zeros(N_PARAMS) if theta is None else np.asarray(theta, float)
        self._net = unpack(self.res_theta)
        self._band = (0., 0.)
        self._hod = 0.
        self.last_out = np.zeros(N_OUT)

    def _targets(self, obs, t):
        lo, hi, mode = super()._targets(obs, t)
        self._band = (float(np.mean(t - lo)), float(np.mean(hi - t)))
        return lo, hi, mode

    def _res_features(self, obs):
        ang = np.arctan2(obs[self.idx['hod_sin_000']], obs[self.idx['hod_cos_000']])
        oat = np.mean([self._read(obs, i, 'outside_air_temperature_sensor', 290.) for i in self.out_obs])
        age = min(self.step - self.last_heat, 864) / 864.
        heating = 1. if self.history and np.max(self.history[-1]['Q']) > 10 else 0.
        return np.array([np.sin(ang), np.cos(ang), (oat - 283.) / 15.,
                         np.clip(self._band[0] / 3., -2, 2), np.clip(self._band[1] / 3., -2, 2),
                         age, heating])

    def get_action(self, obs):
        obs_a = np.asarray(obs, float)
        action = super().get_action(obs)
        if not np.any(self.res_theta):
            return action
        W1, b1, W2, b2 = self._net
        x = self._res_features(obs_a)
        out = np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2) * ALPHA
        self.last_out = out
        c = action['continuous_action'].copy()
        run = [k for k in range(len(self.ahus)) if c[self.pressure[k]] > -.999]
        for k in run:
            c[self.sat[k]] += out[0]
            c[self.pressure[k]] += out[1]
        if self.water and run:
            c[self.water[0]] += out[2]
        action['continuous_action'] = np.clip(c, -1., 1.).astype(np.float32)
        return action
