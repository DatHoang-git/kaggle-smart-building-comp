"""E-ORACLE harness.  usage: o_oracle.py MODE SPEC STEPS OUT [occ_npz] [H=2 L=1 variant=A]
MODE=rec    : v6 (KnobPolicy defaults); records per-zone TRUE occupancy (via a pass-through wrapper on
              occupancy.average_zone_occupancy -> does not change the RNG call order), loss split, RLS innovations.
MODE=oracle : OraclePolicy(KnobPolicy) reads the recorded per-zone occupancy INCLUDING FUTURE (diagnostic only).
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, '.')
import numpy as np, pandas as pd
import run_sweep as rs
from es_train_w import _gin, _split
from sb_knobs import KnobPolicy
ROOT = '/kaggle/input/competitions/neurips-2026-smart-buildings'


class RecPolicy(KnobPolicy):
    """KnobPolicy defaults + read-only capture of the RLS one-step prediction error."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rec_e = []; self.rec_raw = []; self.rec_bias = []; self.rec_dy = []; self.rec_QG = []

    def _update(self, t):
        e = np.full(self.nz, np.nan); raw = np.full(self.nz, np.nan); dy = np.full(self.nz, np.nan)
        b = self.bias.copy()
        if self.last_obs is not None and len(self.history) >= 2:
            h = self.history[-2]
            f = self._features(self.last_obs, h['oat'], h['mode'], h['slow'])
            g = self.theta[:, 5] / 1000
            pred = (self.last_obs + np.sum(self.theta[:, :5] * f, axis=1) + self.bias + g * (h['G'] * h['sa'] + h['Q'])) / (1 + g * h['G'])
            e = t - pred
            power = (h['G'] * (h['sa'] - t) + h['Q']) / 1000
            x = np.column_stack([f, power]); dy = t - self.last_obs
            raw = dy - np.sum(self.theta * x, axis=1)
        self.rec_e.append(e); self.rec_raw.append(raw); self.rec_bias.append(b); self.rec_dy.append(dy)
        super()._update(t)


class OraclePolicy(KnobPolicy):
    """DIAGNOSTIC ONLY: per-zone lo/hi from recorded true occupancy (incl. future)."""
    def __init__(self, md, spec, occ, H=2., L=1., variant='A', eco_floor=0., **kw):
        super().__init__(md, spec, **kw)
        n, nz = occ.shape
        self.H = int(round(H * 12)); self.L = int(round(L * 12)); self.variant = variant; self.eco_floor = bool(eco_floor)
        nxt = np.full((n + 1, nz), 10 ** 6, float)
        for i in range(n - 1, -1, -1):
            nxt[i] = np.where(occ[i] > 1e-9, 0., nxt[i + 1] + 1)
        self.nxt = nxt

    def _targets(self, obs, t):
        lo, hi, now = super()._targets(obs, t)
        r = self.nxt[min(self.step, len(self.nxt) - 1)]
        empty_long = r > self.H
        ramp_z = (r > 0) & (r <= self.L)
        if self.variant == 'B':
            ramp_z = (r > 0) & (r <= self.H)
            prog = np.clip(1 - r / self.L, 0, 1)
        else:
            prog = np.clip(1 - r / self.L, 0, 1)
        rl = self.eco[0] + prog * (self.comfort[0] - self.eco[0]) + self.margin
        rh = self.eco[1] + prog * (self.comfort[1] - self.eco[1]) - self.margin
        rl = np.minimum(rl, t + np.maximum(rl - t, 0) / self.recovery)
        rh = np.maximum(rh, t - np.maximum(t - rh, 0) / self.recovery)
        lo = np.where(ramp_z, rl, lo); hi = np.where(ramp_z, rh, hi)
        if self.eco_floor:   # relax only to the eco window (v6 off-hours ramp start) instead of 274/307
            flo = self.eco[0] + self.margin; fhi = self.eco[1] - self.margin
        else:
            flo = 274.; fhi = 307.
        lo = np.where(empty_long, np.minimum(lo, flo), lo); hi = np.where(empty_long, np.maximum(hi, fhi), hi)
        return lo, hi, now


def main():
    mode, spec, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    rest = sys.argv[5:]
    occ_npz = None; kw = {}
    for a in rest:
        if '=' in a:
            k, v = a.split('='); kw[k] = v if k == 'variant' else float(v)
        else:
            occ_npz = a
    t0 = time.time()
    import v19_eval as ve
    ev = rs._load_evaluate(ROOT)
    scenario, start = _split(spec)
    d = rs.find_scenario_dir(ROOT, scenario)
    env = ev.load_hybrid_environment(_gin(d, start))
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    # occupancy logger (pass-through)
    occ_obj = env.building._occupancy
    calls = []
    orig = occ_obj.average_zone_occupancy
    def wrap(zone_id, start_time, end_time):
        v = orig(zone_id, start_time, end_time)
        calls.append((pd.Timestamp(start_time).strftime('%Y-%m-%d %H:%M'), zone_id, float(v)))
        return v
    occ_obj.average_zone_occupancy = wrap
    if mode == 'rec':
        pol = RecPolicy(meta, env.action_spec())
    else:
        occ = np.load(occ_npz)['occ']
        pol = OraclePolicy(meta, env.action_spec(), occ, H=kw.get('H', 2.), L=kw.get('L', 1.), variant=kw.get('variant', 'A'), eco_floor=kw.get('eco_floor', 0.))
    sim = env.building.simulator
    bo = sim._hvac.hot_water_system._heat_source
    zkeys = [z.replace('VAV_', 'room_') for z in pol.zones]
    tr.reset(); obs = tr.last_obs
    assert env.building._occupancy is occ_obj
    Tz = []; burner = []; QG = []; nocc = []; hours = []
    for _ in range(steps):
        o = np.asarray(obs, float)
        nocc.append(float(o[pol.idx['num_occupants']]) if 'num_occupants' in pol.idx else -1)
        hours.append(pol._clock(o))
        a = ev.validate_action(pol.get_action(obs), env.action_spec())
        QG.append(np.concatenate([pol.history[-1]['Q'], pol.history[-1]['G']]))
        pre = sim.building.get_zone_average_temps()
        Tz.append([pre[z] for z in zkeys])
        obs, _, term, trunc, _ = tr.step(a)
        burner.append(bo._burner_heat_rate)
        if term or trunc:
            break
    rc = tr.reward_components; n = len(rc)
    wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight); tot = wp + we + wc
    g = lambda k: np.array([float(r[k]) for r in rc])
    comfort = -g('normalized_productivity_regret') * wp / tot
    energy = g('normalized_energy_cost') * we / tot
    carbon = g('normalized_carbon_emission') * wc / tot
    loss = -g('agent_reward')
    ts = [pd.Timestamp(r['timestamp']) for r in rc]
    tsk = [t.strftime('%Y-%m-%d %H:%M') for t in ts]
    # per-zone occupancy matrix aligned to reward steps
    table = {}
    nvals = {}
    for k, z, v in calls:
        table[(k, z)] = v
        nvals.setdefault((k, z), set()).add(v)
    multi = sum(1 for s in nvals.values() if len(s) > 1)
    occm = np.full((n, len(zkeys)), np.nan)
    miss = 0
    for i, k in enumerate(tsk):
        for j, z in enumerate(zkeys):
            if (k, z) in table:
                occm[i, j] = table[(k, z)]
            else:
                miss += 1
    tot_chk = np.nansum(occm, axis=1)
    totocc = g('total_occupancy')
    np.savez(out, occ=occm, comfort=comfort, energy=energy, carbon=carbon, loss=loss, gas=g('natural_gas_energy_cost'),
             elec=g('electricity_energy_cost'), totocc=totocc, nocc_obs=np.array(nocc[:n]), hour=np.array(hours[:n]),
             ts=np.array(tsk), burner=np.array(burner[:n]), Tz=np.array(Tz[:n]), QG=np.array(QG[:n]),
             e=np.array(getattr(pol, 'rec_e', [])), raw=np.array(getattr(pol, 'rec_raw', [])),
             bias=np.array(getattr(pol, 'rec_bias', [])), dy=np.array(getattr(pol, 'rec_dy', [])), zkeys=np.array(zkeys))
    res = dict(mode=mode, spec=spec, n=n, loss=loss.mean(), comfort=comfort.mean(), energy=energy.mean(), carbon=carbon.mean(),
               gas_usd=g('natural_gas_energy_cost').sum(), elec_usd=g('electricity_energy_cost').sum(),
               occ_missing=miss, occ_multi_valued=multi, occ_sum_vs_totocc_maxabs=float(np.abs(tot_chk - totocc).max()),
               kw=kw, cpu_s=time.time() - t0, sample_zone_keys=zkeys[:3], sample_call=calls[:2])
    print(json.dumps(res, default=float), flush=True)


if __name__ == '__main__':
    main()
