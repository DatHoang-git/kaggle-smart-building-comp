"""w3 copy of e_run.py (scenario dir + policy arg). E-ELEC harness: v6 (KnobPolicy defaults) run on a scenario, per-step capture of electricity split and per-zone physical quantities.
usage: w3_run.py SCEN_DIR POLICY(v6|pid_water) STEPS OUT.pkl      (diagnostic: reads simulator state read-only; the policy only sees obs)
"""
import os, sys, pickle, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, '.')
import numpy as np
from pathlib import Path
from sb_knobs import KnobPolicy
ROOT = '/tmp/sk_clone/starter-kit'
sys.path.insert(0, ROOT)


class Diag(KnobPolicy):
    def _search(self, ids, t, drift, lo, hi, flow, oat, tw):
        out = super()._search(ids, t, drift, lo, hi, flow, oat, tw)
        run, sat, p, rec, damper, G, sa, Q = out
        self._dg.append(dict(ids=np.asarray(ids), t=t[ids].copy(), d=drift[ids].copy(), lo=lo[ids].copy(), hi=hi[ids].copy(),
                             g=self._response()[ids].copy(), f=flow[ids].copy(), oat=float(oat), tw=float(tw), run=run, sat=sat, p=p,
                             rec=rec, damper=np.asarray(damper).copy(), G=np.asarray(G).copy(), sa=np.asarray(sa).copy(), Q=np.asarray(Q).copy(),
                             tin=float(np.average(t[ids], weights=self.area[ids]))))
        return out

    def get_action(self, obs):
        self._dg = []
        return super().get_action(obs)


def main():
    spec, polname, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    t0 = time.time()
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    os.chdir(ROOT)
    from smart_buildings import evaluate as ev
    d = Path(spec)
    env = ev.load_hybrid_environment(d / 'config.gin')
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    pol = Diag(meta, env.action_spec())     # always built: indices (zones, za, area); it is the policy itself for v6
    ref = pol
    if polname == 'pid_water':
        from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
        pol = ev.initialize_policy(PIDWaterResetPolicy, meta, env.action_spec())
        pol._dg = []
    tr.reset(); obs = tr.last_obs
    sim = env.building.simulator
    hv = sim._hvac
    hws = hv.hot_water_system
    bo = hws._heat_source
    ahus = hv.air_handler.ahus
    zkeys = [z.replace('VAV_', 'room_') for z in ref.zones]
    vavs = [hv.vavs[z] for z in ref.zones]
    ahu_ids = [a.device_id() for a in ahus]
    assert ahu_ids == list(ref.ahus)
    room_areas = {z: len(c) for z, c in sim.building.room_dict.items()}
    area_sim = np.array([room_areas[z] for z in zkeys], float)
    from smart_buildings.smart_control.utils import constants as C
    tr_list = []
    for _ in range(steps):
        a = ev.validate_action(pol.get_action(obs), env.action_spec())
        o = np.asarray(obs, float)
        now = bool(o[ref.idx['comfort_mode_now']] > .5)
        pre = sim.building.get_zone_average_temps()
        tpre = np.array([pre[z] for z in zkeys])
        wpre = hws.supply_water_temperature_sensor
        Tprev = bo._current_temperature
        ts_ = sim._current_timestamp
        amb = sim._weather_controller.get_current_temp(ts_)
        obs, _, term, trunc, _ = tr.step(a)
        post = sim.building.get_zone_average_temps()
        tpost = np.array([post[z] for z in zkeys])
        rt = sim._recirculation_temps(post)
        rt_pre = sim._recirculation_temps(pre)   # dampers now hold this step's values; pre temps = what the step used
        ambp = sim._weather_controller.get_current_temp(sim._current_timestamp)
        dt = sim._time_step_sec
        per = []
        for k, ah in enumerate(ahus):
            per.append(dict(flow=ah.air_flow_rate, fan=ah.compute_intake_fan_energy_rate() + ah.compute_exhaust_fan_energy_rate(),
                            fan_in=ah.compute_intake_fan_energy_rate(), fan_ex=ah.compute_exhaust_fan_energy_rate(),
                            ac=ah.compute_cooling_electrical_energy_rate(rt[ah.device_id()], ambp),
                            mixed=ah.get_mixed_air_temp(rt[ah.device_id()], ambp), rec=ah.recirculation,
                            Pst=ah.supply_air_static_pressure_setpoint, tret=rt[ah.device_id()], tret_pre=rt_pre[ah.device_id()],
                            sa_phys=ah.get_supply_air_temp(rt_pre[ah.device_id()], amb), mixed_phys=ah.get_mixed_air_temp(rt_pre[ah.device_id()], amb),
                            run=int(ah.run_command.value == 1) if hasattr(ah.run_command, 'value') else ah.run_command,
                            sat_sp=ah.supply_air_temperature_setpoint))
        vflow = np.array([v.flow_rate_demand for v in vavs]); vdamp = np.array([v.damper_setting for v in vavs])
        vmax = np.array([v.max_air_flow_rate for v in vavs]); vvalve = np.array([v.reheat_valve_setting for v in vavs])
        vreh = np.array([v.compute_reheat_energy_rate(per[ref.za[i]]['sa_phys'], wpre) for i, v in enumerate(vavs)])
        cap = C.WATER_HEAT_CAPACITY * C.WATER_DENSITY * bo._water_capacity
        loss = bo.compute_thermal_dissipation_rate(Tprev, amb)
        burner = bo._burner_heat_rate
        Tnew = bo._current_temperature
        tr_list.append(dict(nocc=(float(o[ref.idx['num_occupants']]) if 'num_occupants' in ref.idx else np.nan), vdamp_all=vdamp.copy(), dg=(pol._dg if polname=='v6' else []), now=now, ts=ts_, tpre=tpre, tpost=tpost, amb=amb, ambp=ambp, burner=burner, loss=loss,
                            coil=burner - loss - cap * (Tnew - Tprev) / dt, wpre=wpre, pump=hws.compute_pump_power(), per=per,
                            vflow=vflow, vdamp=vdamp, vmax=vmax, vvalve=vvalve, vreh=vreh, dt=dt, area=area_sim,
                            Qfinal=(pol.history[-1]['Q'].copy() if polname=='v6' else None), Gfinal=(pol.history[-1]['G'].copy() if polname=='v6' else None)))
        if term or trunc:
            break
    rc = tr.reward_components; n = len(rc)
    wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight); tot = wp + we + wc
    g = lambda k: np.array([float(r[k]) for r in rc])
    res = dict(spec=spec, policy=polname, n=n, loss=float((-g('agent_reward')).mean()), comfort=float((-g('normalized_productivity_regret') * wp / tot).mean()),
               energy=float((g('normalized_energy_cost') * we / tot).mean()), carbon=float((g('normalized_carbon_emission') * wc / tot).mean()),
               gas_usd=float(g('natural_gas_energy_cost').sum()), elec_usd=float(g('electricity_energy_cost').sum()), cpu_s=time.time() - t0)
    rcd = dict(elec_usd=g('electricity_energy_cost'), gas_usd=g('natural_gas_energy_cost'), loss=-g('agent_reward'),
               comfort=-g('normalized_productivity_regret') * wp / tot, energy=g('normalized_energy_cost') * we / tot,
               carbon=g('normalized_carbon_emission') * wc / tot, ts=np.array([str(r['timestamp']) for r in rc]))
    print(res, flush=True)
    pickle.dump(dict(res=res, tr=tr_list, rc=rcd, zones=ref.zones, za=ref.za, area_pol=ref.area, meta_window=meta['comfort_temp_window'], hours=(meta['morning_start_hour'], meta['evening_start_hour'])), open(out, 'wb'))


if __name__ == '__main__':
    main()
