"""v19 harness: run a KnobPolicy-family class on scenario spec 'building/weather[@YYYY-MM-DD]' for N steps.

Returns the loss split (comfort / energy / carbon) and, with diag=True, per-step predicted-vs-measured traces.
The diagnostic reads simulator state READ-ONLY and only for logging; policies see only `obs`.

usage: v19_eval.py spec steps [cls=KnobPolicy|V19Policy] [k=v ...]
"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, '.')
import numpy as np
import run_sweep as rs
from es_train_w import _gin, _split
from sb_knobs import KnobPolicy

ROOT = '/kaggle/input/competitions/neurips-2026-smart-buildings'


def _diag_class(base):
    class Diag(base):
        def _search(self, ids, t, drift, lo, hi, flow, oat, tw):
            out = super()._search(ids, t, drift, lo, hi, flow, oat, tw)
            run, sat, p, rec, damper, G, sa, Q = out
            self._dg.append(dict(ids=np.asarray(ids), t=t[ids].copy(), d=drift[ids].copy(), lo=lo[ids].copy(), hi=hi[ids].copy(),
                                 g=self._response()[ids].copy(), oat=float(oat), tw=float(tw), run=run, sat=sat, p=p,
                                 rec=rec, G=np.asarray(G).copy(), sa=np.asarray(sa).copy(), Q=np.asarray(Q).copy(),
                                 tin=float(np.average(t[ids], weights=self.area[ids]))))
            return out

        def get_action(self, obs):
            self._dg = []
            return super().get_action(obs)
    return Diag


def run(spec, steps, cls=KnobPolicy, diag=False, **kw):
    scenario, start = _split(spec)
    ev = rs._load_evaluate(ROOT)
    d = rs.find_scenario_dir(ROOT, scenario)
    env = ev.load_hybrid_environment(_gin(d, start))
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    pol = (_diag_class(cls) if diag else cls)(meta, env.action_spec(), **kw)
    tr.reset(); obs = tr.last_obs
    acts, trace = [], []
    if diag:
        sim = env.building.simulator
        hv = sim._hvac
        hws = hv.hot_water_system
        bo = hws._heat_source
        ahus = hv.air_handler.ahus
        room_areas = {z: len(c) for z, c in sim.building.room_dict.items()}
        zkeys = [z.replace('VAV_', 'room_') for z in pol.zones]
        ahu_ids = [a.device_id() for a in ahus]
        assert ahu_ids == list(pol.ahus), (ahu_ids, pol.ahus)
        area_sim = np.array([room_areas[z] for z in zkeys], float)
    for _ in range(steps):
        a = ev.validate_action(pol.get_action(obs), env.action_spec())
        acts.append(np.concatenate([a['continuous_action'], np.asarray(a['discrete_action'], float)]))
        if diag:
            o = np.asarray(obs, float)
            now = bool(o[pol.idx['comfort_mode_now']] > .5)
            pre = sim.building.get_zone_average_temps()
            tpre = np.array([pre[z] for z in zkeys])
            Tprev = bo._current_temperature
            ts_ = sim._current_timestamp
            amb = sim._weather_controller.get_current_temp(ts_)
        obs, _, term, trunc, _ = tr.step(a)
        if diag:
            post = sim.building.get_zone_average_temps()
            tpost = np.array([post[z] for z in zkeys])
            rt = sim._recirculation_temps(post)
            ambp = sim._weather_controller.get_current_temp(sim._current_timestamp)
            dt = sim._time_step_sec
            cap = 4186. * 1000. * bo._water_capacity if False else None
            from smart_buildings.smart_control.utils import constants as C
            cap = C.WATER_HEAT_CAPACITY * C.WATER_DENSITY * bo._water_capacity
            loss = bo.compute_thermal_dissipation_rate(Tprev, amb)
            burner = bo._burner_heat_rate
            Tnew = bo._current_temperature
            coil = burner - loss - cap * (Tnew - Tprev) / dt
            per = []
            for k, ah in enumerate(ahus):
                ids = pol.groups[k]
                af = ah.air_flow_rate
                fan = ah.compute_intake_fan_energy_rate() + ah.compute_exhaust_fan_energy_rate()
                ac = ah.compute_cooling_electrical_energy_rate(rt[ah.device_id()], ambp)
                mixed = ah.get_mixed_air_temp(rt[ah.device_id()], ambp)
                aw_post = float(np.average(tpost[ids], weights=area_sim[ids]))
                aw_pre = float(np.average(tpre[ids], weights=area_sim[ids]))
                per.append(dict(flow=af, fan=fan, ac=ac, mixed=mixed, rec=ah.recirculation, tin_flow_post=rt[ah.device_id()],
                                tin_area_post=aw_post, tin_area_pre=aw_pre, run=int(ah.run_command.value == 1) if hasattr(ah.run_command, 'value') else ah.run_command,
                                sat_sp=ah.supply_air_temperature_setpoint))
            trace.append(dict(dg=pol._dg, now=now, ts=ts_, tpre=tpre, tpost=tpost, amb=amb, burner=burner, loss=loss, coil=coil,
                              Tprev=Tprev, Tnew=Tnew, pump=hws.compute_pump_power(), per=per,
                              Qfinal=pol.history[-1]['Q'].copy(), Gfinal=pol.history[-1]['G'].copy(), dt=dt))
        if term or trunc:
            break
    rc = tr.reward_components; n = len(rc)
    wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight); tot = wp + we + wc
    g = lambda k: np.array([float(r[k]) for r in rc])
    res = dict(loss=float((-g('agent_reward')).mean()), comfort=float((-g('normalized_productivity_regret') * wp / tot).mean()),
               energy=float((g('normalized_energy_cost') * we / tot).mean()),
               carbon=float((g('normalized_carbon_emission') * wc / tot).mean()),
               gas_usd=float(g('natural_gas_energy_cost').sum()), elec_usd=float(g('electricity_energy_cost').sum()), n=n)
    return res, np.array(acts), trace


if __name__ == '__main__':
    spec, steps = sys.argv[1], int(sys.argv[2])
    cls = KnobPolicy
    kw = {}
    for a in sys.argv[3:]:
        k, v = a.split('=')
        if k == 'cls':
            import v19_policy
            cls = getattr(v19_policy, v) if hasattr(v19_policy, v) else KnobPolicy
            continue
        kw[k] = True if v == 'True' else False if v == 'False' else None if v == 'None' else float(v)
    res, acts, _ = run(spec, steps, cls=cls, **kw)
    print(json.dumps(dict(spec=spec, steps=steps, kw=kw, **res)))
