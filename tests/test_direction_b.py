"""Comprehensive Wave 0 unit & adversarial tests for Direction B Policy Architecture.

Covers all Wave 0 local gates (a)-(i):
  (a) Bit-exact OFF parity (DirectionBPolicy vs ScaleAdaptive2StatePolicy v2_fixed over 200 steps,
      np.array_equal + SHA256 digest + full internal state equality).
  (b) 500-step idle-night zero-drift + strict PSD test (L1-Fix Joseph-Form Selective-Channel
      MAP-RLS, d=5 & d=6) + daytime x3/x4 collinearity break (j=4 frozen after 6 transition steps).
  (c) L1a Exogenous Orthogonalized Lagged Heat math, zero-EIV verification, symmetric ratio clip
      [-0.45*theta0, +0.45*theta0], and _m3_step_state / _effective_model_params g3 consistency.
  (d) L1b Online ACI Conformal update-scope (0 updates on unoccupied/preheat/holiday/released),
      heavy-tail asymmetric adaptation, and directional 70 W flip at 0.5*(day_start + day_end).
  (e) L2-Inv (m2_slow) isolation invariance under all DirB flags + L2a Binomial holiday [6, 36]
      with Day-1 guard + L2b OCC_RELEASE_COLD=5.0 K cliff knee.
  (f) L3a_v2 Arrival-Aware Late-Start: P_any(0) ~= 0.816 (N=60), K/n_z scaling, 3 modes
      (paced / mid_cap <= 800 Pa / full_cap), Monday 4.5 h cold extension (max gap > 10 K),
      Dual Track (standby_floor_k=None vs 277.15 K), and Saturation Canary.
  (g) H2 18:55 phase-aligned trim & H3 guarded per-zone Night Flush + exact `applied` logging.
  (h) 120z / 8 AHU (and 120z / 12 AHU) latency benchmark over 200 steps incl. preheat entry
      (assert avg <= 5.0 ms/step and max <= 10.0 ms/step).
  (i) `run_jobs` timeout drain logic (no dropped in-flight completed episodes, no new submissions
      after budget hit) + RegimeDirectionBPolicy reset/override checks.

Run:  python3 -m pytest tests/test_pillars_v2.py tests/test_direction_b.py -v
"""

import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = ROOT / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from direction_b_policy import DirectionBPolicy, RegimeDirectionBPolicy  # noqa: E402
from pillars_policy import ScaleAdaptive2StatePolicy  # noqa: E402
from regime_hbd import REGIME_PARAMS, RegimeScaleAdaptive2StatePolicy  # noqa: E402


# ------------------------------------------------------------------ Synthetic Builders
def make_zone_map_for_counts(pixel_counts):
    """Build a compact 2D zone_map with len(pixel_counts) connected interior rooms."""
    heights, widths = [], []
    for c in pixel_counts:
        h = int(math.isqrt(c))
        while h > 1 and c % h != 0:
            h -= 1
        heights.append(h)
        widths.append(c // h)
    max_h = max(heights) + 4
    total_w = sum(w + 2 for w in widths) + 2
    grid = np.full((max_h, total_w), 2, dtype=np.int32)
    col = 1
    for h, w in zip(heights, widths):
        grid[1 : 1 + h + 2, col : col + w + 2] = 1
        grid[2 : 2 + h, col + 1 : col + 1 + w] = 0
        col += w + 2
    return grid


def make_scalable_meta(nz=6, na=2, pixel_counts=None, day_start=6, day_end=19, with_zone_map=True):
    """Create a synthetic building_meta_data dict supporting arbitrary (nz, na)."""
    zones = [f"VAV_{i + 1}" for i in range(nz)]
    ahus = [f"AHU_{a + 1}" for a in range(na)]

    obs_names = []
    for z in zones:
        obs_names.append(f"{z}_zone_air_temperature_sensor")
    for z in zones:
        obs_names.append(f"{z}_supply_air_flowrate_setpoint")
    for ahu in ahus:
        obs_names.append(f"ahs_{ahu}_outside_air_temperature_sensor")
    obs_names.extend([
        "hws_supply_water_temperature_sensor",
        "comfort_mode_now",
        "num_occupants",
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
    ])

    zone_action_indices = {}
    for i, z in enumerate(zones):
        zone_action_indices[z] = {
            "supply_air_damper_percentage_command": i,
            "reheat_valve_percentage_command": nz + i,
        }

    # Layout: [0..nz-1] dampers, [nz..2*nz-1] valves,
    # [2*nz..2*nz+na-1] SAT, [2*nz+na..2*nz+2*na] pressures (AHU + HWS),
    # [2*nz+2*na+1..2*nz+3*na] recirc, [2*nz+3*na+1] HWS water temp
    base = 2 * nz
    temp_indices = list(range(base, base + na))
    pressure_indices = list(range(base + na, base + 2 * na + 1))
    recirc_indices = list(range(base + 2 * na + 1, base + 3 * na + 1))
    water_indices = [base + 3 * na + 1]
    n_cont = base + 3 * na + 2

    ahu_zone_assignments = {ahu: [] for ahu in ahus}
    per_ahu = int(math.ceil(nz / na))
    for i in range(nz):
        a = min(na - 1, i // per_ahu)
        ahu_zone_assignments[ahus[a]].append(f"room_{i + 1}")

    act_norm = {
        f"{ahu}_supply_air_static_pressure_setpoint": {
            "min_native_value": 0.0,
            "max_native_value": 2000.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        }
        for ahu in ahus
    }

    zmap = None
    if with_zone_map:
        if pixel_counts is None:
            if nz == 6:
                pixel_counts = (300, 500, 1500, 2500, 5000, 8000)
            else:
                # Cycle diverse room sizes from 20 m^2 to 320 m^2
                pattern = (500, 1000, 2000, 4000, 6000, 8000)
                pixel_counts = tuple(pattern[i % len(pattern)] for i in range(nz))
        zmap = make_zone_map_for_counts(pixel_counts)

    return {
        "n_continuous_action": n_cont,
        "n_discrete_action": na + 1,
        "observation_field_names": obs_names,
        "observation_normalization_metadata": {},
        "action_normalization_metadata": act_norm,
        "zone_action_indices": zone_action_indices,
        "ahu_zone_assignments": ahu_zone_assignments,
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "recirculation_indices": recirc_indices,
        "water_indices": water_indices,
        "comfort_temp_window": [293.15, 297.15],
        "morning_start_hour": day_start,
        "evening_start_hour": day_end,
        "zone_map": zmap,
    }


def build_obs_generic(
    meta, temps, oat_k=278.15, water_k=330.0, hour=9.0, day=1, occ_count=None, comfort_now=1.0, max_flow=1.5
):
    names = meta["observation_field_names"]
    col = {n: i for i, n in enumerate(names)}
    nz = len(temps)
    obs = np.zeros(len(names), dtype=np.float64)
    mf_arr = np.broadcast_to(np.asarray(max_flow, dtype=np.float64), (nz,))
    for i in range(nz):
        obs[col[f"VAV_{i + 1}_zone_air_temperature_sensor"]] = temps[i]
        obs[col[f"VAV_{i + 1}_supply_air_flowrate_setpoint"]] = mf_arr[i]
    for ahu in meta["ahu_zone_assignments"]:
        k_name = f"ahs_{ahu}_outside_air_temperature_sensor"
        if isinstance(oat_k, (list, tuple, np.ndarray)):
            idx_a = int(ahu.split("_")[-1]) - 1
            obs[col[k_name]] = float(oat_k[idx_a])
        else:
            obs[col[k_name]] = float(oat_k)
    obs[col["hws_supply_water_temperature_sensor"]] = float(water_k)
    obs[col["comfort_mode_now"]] = float(comfort_now)
    obs[col["num_occupants"]] = float(nz if occ_count is None else occ_count)
    ang_h = 2.0 * math.pi * (hour / 24.0)
    ang_d = 2.0 * math.pi * (day / 7.0)
    obs[col["hod_sin_000"]] = math.sin(ang_h)
    obs[col["hod_cos_000"]] = math.cos(ang_h)
    obs[col["dow_sin_000"]] = math.sin(ang_d)
    obs[col["dow_cos_000"]] = math.cos(ang_d)
    return obs


def run_closed_loop(policy, meta, steps=200, start_hour=2.0, day=1, oat_fn=None, seed=42, init_temp=289.0):
    rng = np.random.default_rng(seed)
    nz = len(meta["zone_action_indices"])
    na = len(meta["ahu_zone_assignments"])
    areas = getattr(policy, "area", np.full(nz, 120.0))
    ta = np.full(nz, init_temp, dtype=np.float64)
    tm = np.full(nz, init_temp + 0.5, dtype=np.float64)
    actions = []
    step_ms = []
    for k in range(steps):
        total_h = start_hour + k / 12.0
        hour = total_h % 24.0
        cur_day = (day + int(total_h // 24.0)) % 7
        comfort_now = 1.0 if (cur_day < 5 and 6.0 <= hour < 19.0) else 0.0
        occ = float(nz) if comfort_now > 0.5 else 0.0
        if comfort_now > 0.5 and hour >= 15.0:
            occ = max(0.0, float(nz) - int((hour - 15.0) * 2.0))
        oat_k = float(oat_fn(k, hour)) if oat_fn is not None else 270.15 + 3.0 * math.sin(k / 30.0)
        obs = build_obs_generic(meta, ta, oat_k=oat_k, hour=hour, day=cur_day, occ_count=occ, comfort_now=comfort_now)
        t0 = time.perf_counter()
        act = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        cont, disc = act["continuous_action"], act["discrete_action"]
        assert np.all(np.isfinite(cont)) and np.all((cont >= -1.0) & (cont <= 1.0))
        assert np.all(np.isfinite(disc)) and np.all((disc >= 0) & (disc <= 1))
        assert getattr(policy, "stats", {}).get("guarded_steps", 0) == 0, f"Guarded exception at step {k}"
        actions.append(act)

        dampers = 0.5 * (cont[:nz] + 1.0)
        valves = 0.5 * (cont[nz : 2 * nz] + 1.0)
        any_ahu = float(np.any(disc[:na] > 0))
        q_heat = valves * 3000.0 * float(disc[-1])
        q_cool = -dampers * 350.0 * (ta - 289.0) * any_ahu
        cap = 3620.0 * areas
        dt_a = 300.0 * (q_heat + 0.1 * q_cool + 8.0 * areas * (tm - ta) + 0.6 * np.sqrt(areas) * (oat_k - ta)) / cap
        ta = np.clip(ta + dt_a + rng.normal(0.0, 0.015, size=nz), 255.0, 320.0)
        tm = tm + 0.02 * (ta - tm) + 0.002 * (oat_k - tm)
    return actions, np.asarray(step_ms, dtype=np.float64)


def _actions_bytes_and_array(actions):
    flat = np.concatenate([
        np.r_[a["continuous_action"].astype(np.float64), a["discrete_action"].astype(np.float64)]
        for a in actions
    ])
    sha = hashlib.sha256(flat.tobytes()).hexdigest()
    return flat, sha


# ------------------------------------------------------------------ (a) Bit-Exact OFF Parity
def test_a_bit_exact_off_parity_200_steps():
    meta = make_scalable_meta(nz=6, na=2)

    for src in ("m2", "m2_slow"):
        p_phase_a = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True, occ_innov_source=src)
        p_dirb_off = DirectionBPolicy(meta, observer_mode="bma_2state", occ_enabled=True, occ_innov_source=src)
        a_pa, _ = run_closed_loop(p_phase_a, meta, steps=200, start_hour=3.0, seed=101)
        a_db, _ = run_closed_loop(p_dirb_off, meta, steps=200, start_hour=3.0, seed=101)
        arr_pa, sha_pa = _actions_bytes_and_array(a_pa)
        arr_db, sha_db = _actions_bytes_and_array(a_db)
        assert np.array_equal(arr_pa, arr_db), f"OFF parity failed for occ_innov_source={src}"
        assert sha_pa == sha_db, f"SHA256 mismatch for occ_innov_source={src}: {sha_pa} vs {sha_db}"
        for attr in ("bma_w3", "mse_m2", "mse_m3", "rls_theta", "rls_bias", "rls_P", "x_kf", "gain", "load"):
            assert np.array_equal(getattr(p_phase_a, attr), getattr(p_dirb_off, attr)), f"State {attr} diverged"

    # Also verify RegimeDirectionBPolicy (all DirB flags OFF) == RegimeScaleAdaptive2StatePolicy
    oat_switch = lambda k, h: 273.15 - 28.0 if k >= 20 else 273.15
    p_reg_pa = RegimeScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_innov_source="m2_slow")
    p_reg_db = RegimeDirectionBPolicy(meta, observer_mode="bma_2state", occ_innov_source="m2_slow")
    a_rpa, _ = run_closed_loop(p_reg_pa, meta, steps=200, start_hour=3.0, oat_fn=oat_switch, seed=102)
    a_rdb, _ = run_closed_loop(p_reg_db, meta, steps=200, start_hour=3.0, oat_fn=oat_switch, seed=102)
    arr_rpa, sha_rpa = _actions_bytes_and_array(a_rpa)
    arr_rdb, sha_rdb = _actions_bytes_and_array(a_rdb)
    assert np.array_equal(arr_rpa, arr_rdb) and sha_rpa == sha_rdb


# ------------------------------------------------------------------ (b) L1-Fix 500-Step Idle Zero-Drift, PSD & x3/x4
def test_b_l1_joseph_500_step_idle_zero_drift_psd_and_collinearity():
    meta = make_scalable_meta(nz=6, na=2)
    rng = np.random.default_rng(7)

    for lag_on in (False, True):
        pol = DirectionBPolicy(
            meta,
            observer_mode="bma_2state",
            l1_joseph_enabled=True,
            lag_heat_enabled=lag_on,
            rls_ridge_base=0.005,
        )
        d = 6 if lag_on else 5
        assert pol.rls_theta.shape == (6, d)
        assert pol.rls_P.shape == (6, d, d)

        # Inject nontrivial FULL off-diagonal symmetric PSD P (strong P[0,3], P[5,3] coupling!)
        p_full = np.zeros((6, d, d), dtype=np.float64)
        for z in range(6):
            A = rng.normal(0.0, 0.35, size=(d, d))
            p_full[z] = A @ A.T + 0.15 * np.eye(d)
        pol.rls_P = p_full.copy()

        # Displace theta away from theta0 (inside clip bounds)
        pol.rls_theta = pol.theta0.copy()
        pol.rls_theta[:, 0] = np.clip(1.6 * pol.theta0[:, 0], 0.3 * pol.gain0 * 1000.0, 3.0 * pol.gain0 * 1000.0)
        if lag_on:
            pol.rls_theta[:, 5] = 0.2 * pol.rls_theta[:, 0]
        pol.x_kf = np.full((6, 2), 290.0, dtype=np.float64)

        theta0_init = pol.rls_theta[:, 0].copy()
        p00_init = pol.rls_P[:, 0, 0].copy()
        theta5_init = pol.rls_theta[:, 5].copy() if lag_on else None
        p55_init = pol.rls_P[:, 5, 5].copy() if lag_on else None

        # Pre-seed applied history with 0 heat so u_lag == 0 on idle night
        zero_rec = (np.zeros(6), np.full(6, 290.0), np.zeros(6), False, np.full(6, 290.0))
        pol.applied = [zero_rec, zero_rec, zero_rec]

        t_prev = np.full(6, 290.0, dtype=np.float64)
        for step in range(500):
            # Active intercept (x3=1.0), active OAT/mass channels, ZERO HVAC heat (G=0, Q=0), nonzero noise/dy
            t_curr = t_prev + rng.normal(-0.02, 0.05, size=6)
            oat_prev = np.full(6, 270.0 + 2.0 * math.sin(step / 20.0))
            rec_idle = (np.zeros(6), np.full(6, 285.0), np.zeros(6), False, t_prev.copy())
            pol._update_m3(t_prev, t_curr, rec_idle, oat_prev)
            t_prev = t_curr

        # Strict bit-exact 0.0 drift on frozen control channel 0 (and channel 5 for d=6)
        assert float(np.max(np.abs(pol.rls_theta[:, 0] - theta0_init))) == 0.0
        assert float(np.max(np.abs(pol.rls_P[:, 0, 0] - p00_init))) == 0.0
        if lag_on:
            assert float(np.max(np.abs(pol.rls_theta[:, 5] - theta5_init))) == 0.0
            assert float(np.max(np.abs(pol.rls_P[:, 5, 5] - p55_init))) == 0.0

        # Symmetry and strict PSD across every zone
        sym_err = float(np.max(np.abs(pol.rls_P - pol.rls_P.transpose(0, 2, 1))))
        eigs = np.linalg.eigvalsh(pol.rls_P)
        assert sym_err < 1e-12, f"Non-symmetric P: {sym_err}"
        assert float(np.min(eigs)) > 0.0, f"Non-PSD P: min_eig={np.min(eigs)}"

        # Verify boundedness over 300 excited daytime steps (no windup)
        for step in range(300):
            q_ex = 2000.0 + 1500.0 * math.sin(step / 4.0)
            rec_ex = (np.full(6, 400.0), np.full(6, 300.0), np.full(6, q_ex), True, t_prev.copy())
            pol.applied.append(rec_ex)
            if len(pol.applied) > 4:
                del pol.applied[0]
            t_curr = np.clip(t_prev + rng.normal(0.05, 0.08, size=6), 285.0, 300.0)
            pol._update_m3(t_prev, t_curr, rec_ex, np.full(6, 275.0))
            t_prev = t_curr
        eigs_ex = np.linalg.eigvalsh(pol.rls_P)
        assert float(np.min(eigs_ex)) > 0.0 and float(np.max(eigs_ex)) < 50.0

    # Daytime x3/x4 collinearity check: channel 4 updates ONLY across 6 transition steps, then freezes bit-exact!
    pol_col = DirectionBPolicy(meta, observer_mode="bma_2state", l1_joseph_enabled=True, rls_ridge_base=0.002)
    t_base = np.full(6, 293.0)
    pol_col.x_kf = np.column_stack([t_base, t_base]).astype(np.float64)
    # Prime in night mode (mode_flag=False)
    rec_n = (np.zeros(6), np.full(6, 293.0), np.zeros(6), False, t_base.copy())
    pol_col._update_m3(t_base, t_base - 0.05, rec_n, np.full(6, 275.0))
    theta4_before_trans = pol_col.rls_theta[:, 4].copy()

    # Transition to daytime (mode_flag=True) for 6 steps -> channel 4 MUST update
    rec_d = (np.full(6, 200.0), np.full(6, 298.0), np.full(6, 1200.0), True, t_base.copy())
    for _ in range(6):
        pol_col._update_m3(t_base, t_base + 0.35, rec_d, np.full(6, 275.0))
    assert float(np.max(np.abs(pol_col.rls_theta[:, 4] - theta4_before_trans))) > 1e-4, "j=4 failed to update on transition"

    # Steps 7..106 (100 consecutive daytime steps with nonzero innov) -> channel 4 MUST stay frozen bit-exact!
    theta4_after_6 = pol_col.rls_theta[:, 4].copy()
    p44_after_6 = pol_col.rls_P[:, 4, 4].copy()
    for step in range(100):
        pol_col._update_m3(t_base, t_base + 0.25 * math.sin(step + 1), rec_d, np.full(6, 275.0))
    assert float(np.max(np.abs(pol_col.rls_theta[:, 4] - theta4_after_6))) == 0.0
    assert float(np.max(np.abs(pol_col.rls_P[:, 4, 4] - p44_after_6))) == 0.0


# ------------------------------------------------------------------ (c) L1a Exogenous Lag Math & Clip Consistency
def test_c_l1a_exogenous_lag_math_and_clip_consistency():
    meta = make_scalable_meta(nz=6, na=2)
    pol = DirectionBPolicy(meta, observer_mode="bma_2state", lag_heat_enabled=True)
    assert pol.l1_joseph_enabled is True, "lag_heat_enabled must auto-enable l1_joseph_enabled"

    t_prev = np.full(6, 292.0)
    oat_prev = np.full(6, 275.0)
    pol.x_kf = np.column_stack([t_prev, t_prev - 0.5]).astype(np.float64)
    rec_prev3 = (np.full(6, 120.0), np.full(6, 297.0), np.full(6, 300.0), True, t_prev.copy())
    rec_curr2 = (np.full(6, 140.0), np.full(6, 296.0), np.full(6, 350.0), True, t_prev.copy())
    rec_last1 = (np.full(6, 110.0), np.full(6, 295.5), np.full(6, 280.0), True, t_prev.copy())
    pol.applied = [rec_prev3, rec_curr2, rec_last1]

    # Verify u_lag uses prev_seen (t_prev), NOT t_curr
    u_lag_expected = rec_prev3[0] * (rec_prev3[1] - t_prev) + rec_prev3[2]
    assert np.allclose(pol._compute_lag_heat(rec_prev3, t_prev), u_lag_expected, atol=1e-12)

    # Verify ta_pred_pre (and therefore u_t^{exog}) is strictly invariant to t_curr
    ta_pre_1, _, _, _, g_pre_1 = pol._m3_step_state(
        t_prev, pol.x_kf[:, 1], rec_curr2[0], rec_curr2[1], rec_curr2[2], oat_prev, 1.0, u_lag=u_lag_expected
    )
    # Keep t_curr near ta_pre_1 so e1/e2 stay strictly inside the [-3, +3] K clip on all 6 zones
    e1, _ = pol._update_m3(t_prev, ta_pre_1 + 0.1, rec_curr2, oat_prev)
    # Fresh identical policy with t_curr shifted by +0.5 -> e2 - e1 must equal exact +0.5 (no t_curr leak in pre-pred)
    pol2 = DirectionBPolicy(meta, observer_mode="bma_2state", lag_heat_enabled=True)
    pol2.x_kf = np.column_stack([t_prev, t_prev - 0.5]).astype(np.float64)
    pol2.applied = [rec_prev3, rec_curr2, rec_last1]
    e2, _ = pol2._update_m3(t_prev, ta_pre_1 + 0.6, rec_curr2, oat_prev)
    assert np.allclose(e2 - e1, 0.5, atol=1e-12), f"Pre-update prediction leaked t_curr! diff={e2 - e1}"

    # Verify symmetric ratio clip [-0.45 * theta0, +0.45 * theta0] under strong positive & negative shocks
    for dy_shock in (3.0, -3.0):
        p_sh = DirectionBPolicy(meta, observer_mode="bma_2state", lag_heat_enabled=True)
        p_sh.x_kf = np.column_stack([t_prev, t_prev]).astype(np.float64)
        p_sh.applied = [
            (np.full(6, 500.0), np.full(6, 305.0), np.full(6, 5000.0), True, t_prev.copy()),
            (np.zeros(6), np.full(6, 290.0), np.zeros(6), True, t_prev.copy()),
            (np.zeros(6), np.full(6, 290.0), np.zeros(6), True, t_prev.copy()),
        ]
        for _ in range(40):
            p_sh._update_m3(t_prev, t_prev + dy_shock, p_sh.applied[-2], oat_prev)
            assert np.all(p_sh.rls_theta[:, 5] <= 0.45 * p_sh.rls_theta[:, 0] + 1e-12)
            assert np.all(p_sh.rls_theta[:, 5] >= -0.45 * p_sh.rls_theta[:, 0] - 1e-12)

    # Verify _m3_step_state and _effective_model_params produce identical g3 AND consistent 1-step temperature prediction
    p_cons = DirectionBPolicy(meta, observer_mode="rls2_adapt", lag_heat_enabled=True)
    p_cons.k = 100  # ramp = 1.0 -> w3 == 1.0
    p_cons.rls_theta[:, 0] = 1.5 * p_cons.gain0 * 1000.0
    p_cons.rls_theta[:, 5] = np.array([0.8, -0.9, 0.3, -0.2, 0.45, -0.45]) * p_cons.rls_theta[:, 0]
    p_cons.applied = [rec_last1]
    est = np.full(6, 293.0)
    tm_now = np.full(6, 292.0)
    G_test = np.full(6, 300.0)
    SA_test = np.full(6, 301.0)
    Q_test = np.full(6, 1200.0)
    u_lag_disp = p_cons._compute_lag_heat(rec_last1, est)

    ta_m3, _, _, _, g_m3 = p_cons._m3_step_state(est, tm_now, G_test, SA_test, Q_test, oat_prev, 1.0, u_lag=u_lag_disp)
    g_eff, tie_eff, pull_eff = p_cons._effective_model_params(True, oat_prev, tm_now, tm_now, estimate=est)
    assert np.allclose(g_eff, g_m3, rtol=1e-12, atol=1e-12), "g3 mismatch between _m3_step_state and _effective_model_params"

    ta_disp = (est + g_eff * (Q_test + G_test * SA_test + pull_eff)) / (1.0 + g_eff * (G_test + tie_eff))
    assert np.allclose(ta_disp, ta_m3, rtol=1e-11, atol=1e-11), "pull3 lag folding mismatch vs _m3_step_state"


# ------------------------------------------------------------------ (d) L1b ACI Scope, Heavy Tails & Directional 70W
def test_d_l1b_aci_scope_heavy_tails_and_directional_70w():
    meta = make_scalable_meta(nz=6, na=2, day_start=6, day_end=19)
    pol = DirectionBPolicy(meta, observer_mode="bma_2state", aci_margin_enabled=True, late_start_v2_enabled=True)

    # 1) Unoccupied night + morning preheat (hours 01:00..05:55) -> ZERO ACI updates
    q_lo_init = pol.aci_q_lo.copy()
    q_hi_init = pol.aci_q_hi.copy()
    temps = np.full(6, 286.0)
    for k in range(60):
        hour = 1.0 + k / 12.0  # 01:00 .. 05:55
        obs = build_obs_generic(meta, temps, oat_k=265.0, hour=hour, day=1, occ_count=0.0, comfort_now=0.0)
        pol.get_action(obs)
        temps = temps + 0.15  # artificial recovery ramp error
    assert pol._aci_updates == 0, f"ACI updated during night/preheat! updates={pol._aci_updates}"
    assert np.array_equal(pol.aci_q_lo, q_lo_init) and np.array_equal(pol.aci_q_hi, q_hi_init)

    # 2) Holiday (comfort_now=1, occ_count=0, elapsed >= confirm_h) -> ZERO ACI updates
    pol_hol = DirectionBPolicy(meta, observer_mode="bma_2state", aci_margin_enabled=True)
    for k in range(30):
        hour = 8.0 + k / 12.0  # elapsed >= 2h > 1.0h EMPTY_CONFIRM_HOURS
        obs = build_obs_generic(meta, np.full(6, 293.0 + 0.1 * (k % 3)), oat_k=275.0, hour=hour, day=1, occ_count=0.0, comfort_now=1.0)
        pol_hol.get_action(obs)
    assert pol_hol._aci_updates == 0, f"ACI updated on empty holiday! updates={pol_hol._aci_updates}"

    # 3) Released zone must NOT update ACI while non-released zones DO update
    pol_rel = DirectionBPolicy(meta, observer_mode="bma_2state", aci_margin_enabled=True, occ_enabled=True)
    pol_rel.leaving = True
    pol_rel.released[0] = True  # zone 0 released
    for k in range(12):
        hour = 14.0 + k / 12.0
        obs = build_obs_generic(meta, np.full(6, 293.5 - 0.1 * k), oat_k=275.0, hour=hour, day=1, occ_count=5.0, comfort_now=1.0)
        pol_rel.get_action(obs)
    assert pol_rel._aci_updates > 0
    assert pol_rel.aci_q_lo[0] == 0.08 and pol_rel.aci_q_hi[0] == 0.08, "Released zone 0 ACI was mutated!"
    assert not np.allclose(pol_rel.aci_q_lo[1:], 0.08), "Occupied non-released zones failed to update ACI!"

    # 4) Heavy-tailed downward shocks during occupied daytime -> asymmetric convergence (q_lo rises, q_hi drops)
    pol_ht = DirectionBPolicy(meta, observer_mode="bma_2state", aci_margin_enabled=True, aci_alpha=0.04, aci_eta=0.015)
    t_ref = np.full(6, 294.0)
    rng = np.random.default_rng(19)
    # Prime buffers with occupied eligibility
    for _ in range(4):
        obs = build_obs_generic(meta, t_ref, oat_k=280.0, hour=10.0, day=1, occ_count=6.0, comfort_now=1.0)
        pol_ht.get_action(obs)
    # Inject 250 steps with 15% heavy cold shocks (-0.25 K) and tiny +0.005 K warm noise directly via _observe
    covered_lo = []
    for step in range(250):
        shock = -0.25 if (rng.random() < 0.15) else rng.normal(0.0, 0.01)
        e_vec = np.full(6, shock)
        pol_ht._last_e_m2 = e_vec
        pol_ht._last_e_m3 = e_vec
        pol_ht.last_w3 = np.full(6, 0.5)
        pol_ht._aci_elig_q = [np.ones(6, dtype=bool), np.ones(6, dtype=bool)]
        # Emulate exact ACI block inside _observe
        s_lo = np.maximum(0.0, -e_vec)
        s_hi = np.maximum(0.0, e_vec)
        if step >= 100:
            covered_lo.append(float(np.mean(s_lo <= pol_ht.aci_q_lo)))
        pol_ht.aci_q_lo = np.clip(pol_ht.aci_q_lo + pol_ht.aci_eta * ((s_lo > pol_ht.aci_q_lo) - pol_ht.aci_alpha), 0.0, 0.5)
        pol_ht.aci_q_hi = np.clip(pol_ht.aci_q_hi + pol_ht.aci_eta * ((s_hi > pol_ht.aci_q_hi) - pol_ht.aci_alpha), 0.0, 0.5)
    assert float(np.mean(pol_ht.aci_q_lo)) > 0.20, f"aci_q_lo failed to absorb cold shocks: {pol_ht.aci_q_lo}"
    assert float(np.mean(pol_ht.aci_q_hi)) < 0.03, f"aci_q_hi failed to decay without warm shocks: {pol_ht.aci_q_hi}"
    assert float(np.mean(covered_lo)) >= 0.90, f"Heavy-tail coverage too low: {np.mean(covered_lo)}"

    # 5) Directional 70 W flip cleanly at mid = 0.5 * (day_start + day_end)
    for d_start, d_end in ((6, 19), (7, 19)):
        m_dir = make_scalable_meta(nz=6, na=2, day_start=d_start, day_end=d_end)
        p_dir = DirectionBPolicy(m_dir, observer_mode="bma_2state", aci_margin_enabled=True)
        p_dir.aci_q_lo[:] = 0.10
        p_dir.aci_q_hi[:] = 0.10
        p_dir.mse_m2[:] = 1e-4
        p_dir.mse_m3[:] = 1e-4
        mid = 0.5 * (d_start + d_end)
        g_eff = p_dir.gain.copy()
        tie_eff = p_dir.coupling.copy()
        dt_occ = p_dir.PERSON_W / (1.0 / g_eff + tie_eff + p_dir.AIR_WK * p_dir.last_flow)

        m_lo_am, m_hi_am = p_dir._compute_comfort_margins(mid - 0.1, g_eff=g_eff, tie_eff=tie_eff)
        m_lo_pm, m_hi_pm = p_dir._compute_comfort_margins(mid + 0.1, g_eff=g_eff, tie_eff=tie_eff)
        assert np.all(m_hi_am > m_lo_am)
        assert np.all(m_lo_pm > m_hi_pm)
        assert np.allclose(m_hi_am - m_lo_am, 0.25 * dt_occ, atol=1e-12)
        assert np.allclose(m_lo_pm - m_hi_pm, 0.25 * dt_occ, atol=1e-12)


# ------------------------------------------------------------------ (e) L2-Inv m2_slow Isolation + L2a/b
def test_e_l2_m2_slow_isolation_invariance_and_l2ab():
    meta = make_scalable_meta(nz=6, na=2)

    # 1) m2_slow shadow observer invariance when fed identical (reading, applied) regardless of DirB flags
    p_pa = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True, occ_innov_source="m2_slow")
    p_db = DirectionBPolicy(
        meta,
        observer_mode="bma_2state",
        occ_enabled=True,
        occ_innov_source="m2_slow",
        l1_joseph_enabled=True,
        lag_heat_enabled=True,
        aci_margin_enabled=True,
        binomial_holiday_enabled=True,
        occ_release_cold_k=5.0,
        late_start_v2_enabled=True,
        electric_weight_override=2.20,
        evening_trim_enabled=True,
        night_flush_enabled=True,
    )
    rng = np.random.default_rng(31)
    t_vec = np.full(6, 294.5)
    for step in range(40):
        rec = (np.full(6, 250.0), np.full(6, 292.0), np.full(6, 800.0), True, t_vec.copy())
        oat = np.full(6, 278.0)
        for p in (p_pa, p_db):
            p.applied.append(rec)
            p.applied_oat.append(oat)
            p._slow_applied_mass.append(t_vec.copy() if p._slow_mass is None else p._slow_mass.copy())
            if len(p.applied) > 4:
                del p.applied[0]
                del p.applied_oat[0]
                del p._slow_applied_mass[0]
        t_vec = t_vec + rng.normal(0.0, 0.02, size=6)
        p_pa._observe(t_vec)
        p_db._observe(t_vec)
        p_pa.k += 1
        p_db.k += 1

    assert np.allclose(p_pa.innovation, p_db.innovation, atol=1e-14)
    assert np.allclose(p_pa.sensitivity, p_db.sensitivity, atol=1e-16)

    # Inject clean single-occupant departure (-70 W on zone 2) -> both must credit zone 2 identically!
    for p in (p_pa, p_db):
        p.samples = [1.0] * 12
        p.peak = 6.0
        p.count_2 = 6.0
        p.count_1 = 6.0
        # Set innovation matching exact -1 occupant on zone 2
        p.innovation = np.zeros(6)
        p.innovation[2] = -p.PERSON_W * p.sensitivity[2]
    obs_dep = build_obs_generic(meta, t_vec, hour=15.0, day=1, occ_count=5.0, comfort_now=1.0)
    # First call shifts count_1->5, count_2->6 (previous=6, older=6 -> no change yet); second triggers change=-1
    p_pa._sense(obs_dep)
    p_db._sense(obs_dep)
    p_pa._sense(obs_dep)
    p_db._sense(obs_dep)
    assert np.array_equal(p_pa.departures, p_db.departures)
    assert np.array_equal(p_pa.released, p_db.released)
    assert p_db.released[2] and int(p_db.released.sum()) == 1

    # 2) L2a Binomial holiday confirm hours: k in [6, 36] + Day-1 guard (0.7*nz)
    for nz_test, peak_val, expected_k_range in (
        (6, 0.0, (36, 36)),      # tiny building -> capped at 36 (3.0 h)
        (30, 0.0, (11, 13)),     # Day-1 guard N_est = 21 -> k = ceil(ln(1e-3)/(21*ln(35/36))) = 12
        (30, 60.0, (6, 6)),      # after peak=60 seen -> k = max(6, ceil(4.09)) = 6 (0.5 h)
        (120, 0.0, (6, 6)),      # large building -> floor clipped at 6 (0.5 h)
    ):
        m_h = make_scalable_meta(nz=nz_test, na=max(1, nz_test // 10), with_zone_map=False)
        p_h = DirectionBPolicy(m_h, binomial_holiday_enabled=True)
        p_h.peak = peak_val
        k_val = int(round(p_h._holiday_confirm_hours() * 12.0))
        assert 6 <= k_val <= 36, f"k_holiday out of [6, 36]: {k_val}"
        assert expected_k_range[0] <= k_val <= expected_k_range[1], f"nz={nz_test}, peak={peak_val} -> k={k_val}"

    # 3) L2b OCC_RELEASE_COLD = 5.0 K cliff knee
    p_5k = DirectionBPolicy(meta, occ_enabled=True, occ_release_cold_k=5.0, binomial_holiday_enabled=True)
    p_5k.leaving = True
    p_5k.released[1] = True
    obs_pm = build_obs_generic(meta, np.full(6, 294.0), hour=15.0, day=1, occ_count=5.0, comfort_now=1.0)
    low, high, now, _ = p_5k._targets_per_ahu(
        obs_pm, np.full(6, 294.0), 15.0, 1, np.full(2, 275.0), 330.0, np.full(6, 1.5)
    )
    assert now is True
    assert abs(low[1] - (p_5k.comfort[0] - 5.0)) < 1e-12
    assert low[0] >= p_5k.comfort[0]


# ------------------------------------------------------------------ (f) L3a_v2 Late-Start, Dual Track & Saturation Canary
def test_f_l3a_v2_arrival_aware_late_start_dual_track_and_saturation_canary():
    # 1) Exact P_any(0) ~= 0.816 for N_est=60 & exact K/n_z scaling
    p_any_0 = 1.0 - (35.0 / 36.0) ** 60.0
    assert abs(p_any_0 - 0.81558) < 1e-3

    m_small = make_scalable_meta(nz=6, na=2, with_zone_map=False)
    m_std = make_scalable_meta(nz=40, na=4, with_zone_map=False)
    m_big = make_scalable_meta(nz=120, na=12, with_zone_map=False)
    for m_x, exp_ratio in ((m_small, 10.0 * 2 / 6), (m_std, 1.0), (m_big, 1.0)):
        px = DirectionBPolicy(m_x, late_start_v2_enabled=True)
        c_comf = px.c0_comf_w_per_k * (10.0 * max(float(px.na), 1.0) / max(float(px.nz), 1.0))
        assert abs(c_comf - 10000.0 * exp_ratio) < 1e-6

    # 2) Verify mid_cap strictly caps dispatch pressure <= 800 Pa
    meta = make_scalable_meta(nz=6, na=2)
    p_cap = DirectionBPolicy(meta, late_start_v2_enabled=True, late_start_mid_cap_pa=800.0)
    g0 = p_cap.members[0]
    plan_capped = p_cap._dispatch_eff(
        g0,
        np.full(g0.size, 282.0),
        np.full(g0.size, 293.5),
        np.full(g0.size, 297.0),
        p_cap.gain[g0],
        p_cap.coupling[g0],
        p_cap.coupling[g0] * 283.0,
        255.0,
        335.0,
        np.full(g0.size, 1.5),
        True,
        max_pressure_cap=800.0,
    )
    assert plan_capped["run"] == 1 and plan_capped["pressure"] <= 800.0 + 1e-6

    # 3) Monday 4.5 h cold extension when max(gap) > 10 K vs standard 3.5 h when <= 10 K
    p_mon = DirectionBPolicy(meta, late_start_v2_enabled=True)
    p_mon.mass = np.full(6, 280.0)
    p_mon._tm_now_est = np.full(6, 280.0)
    # Wait = 4.0 h (02:00 Monday, day=0), max(gap) = 293.2 - 280 = 13.2 K > 10 K -> MUST trigger monday_ext
    obs_mon_cold = build_obs_generic(meta, np.full(6, 280.0), oat_k=255.0, hour=2.0, day=0, occ_count=0.0, comfort_now=0.0)
    p_mon._targets_per_ahu(obs_mon_cold, np.full(6, 280.0), 2.0, 0, np.full(2, 255.0), 330.0, np.full(6, 1.5))
    assert p_mon._l3v2_monday_exts == 1 and p_mon._l3v2_sched_calls > 0

    # Same 02:00 Monday, mild gap = 5 K <= 10 K -> MUST NOT trigger monday_ext or scheduler
    p_mon_mild = DirectionBPolicy(meta, late_start_v2_enabled=True)
    p_mon_mild.mass = np.full(6, 288.5)
    p_mon_mild._tm_now_est = np.full(6, 288.5)
    obs_mon_mild = build_obs_generic(meta, np.full(6, 288.5), oat_k=270.0, hour=2.0, day=0, occ_count=0.0, comfort_now=0.0)
    p_mon_mild._targets_per_ahu(obs_mon_mild, np.full(6, 288.5), 2.0, 0, np.full(2, 270.0), 330.0, np.full(6, 1.5))
    assert p_mon_mild._l3v2_monday_exts == 0 and p_mon_mild._l3v2_sched_calls == 0

    # 4) Dual Track: Track 1 (None) free-floats overnight; Track 2 (277.15 K) protects freeze floor
    obs_deep_night = build_obs_generic(meta, np.full(6, 275.0), oat_k=248.0, hour=22.0, day=1, occ_count=0.0, comfort_now=0.0)
    p_t1 = DirectionBPolicy(meta, late_start_v2_enabled=True, standby_floor_k=None)
    p_t2 = DirectionBPolicy(meta, late_start_v2_enabled=True, standby_floor_k=277.15)
    for pt in (p_t1, p_t2):
        pt.mass = np.full(6, 275.0)
        pt._tm_now_est = np.full(6, 275.0)
    _, _, _, eng_t1 = p_t1._targets_per_ahu(obs_deep_night, np.full(6, 275.0), 22.0, 1, np.full(2, 248.0), 330.0, np.full(6, 1.5))
    low_t2, _, _, eng_t2 = p_t2._targets_per_ahu(obs_deep_night, np.full(6, 275.0), 22.0, 1, np.full(2, 248.0), 330.0, np.full(6, 1.5))
    assert not np.any(eng_t1), "Track 1 (None) should free-float at 22:00"
    assert np.all(eng_t2) and np.allclose(low_t2, 277.15), "Track 2 (277.15 K) failed freeze protection"

    # 5) Saturation Canary: feasible cold large-room AHU (AHU_2: 100/200/320 m^2) starts before 06:00,
    #    while severely energy-starved/saturated AHU where extra early gas outweighs expected comfort avoids
    #    Pillar 3 v1's blind start=0 trap!
    p_sat = DirectionBPolicy(meta, observer_mode="m2_only", late_start_v2_enabled=True, c0_comf_w_per_k=3514.0)
    p_sat.peak = 60.0
    g1 = p_sat.members[1]  # large rooms [100, 200, 320 m^2] that cannot jump +10 K in 1 step
    p_sat.load[g1] = -2500.0
    plan_feas = p_sat._solve_ahu_late_start_v2(
        1, g1, np.full(g1.size, 283.0), np.full(g1.size, 284.0),
        np.full(g1.size, 293.2), 258.15, 332.0, np.full(g1.size, 1.2), H=36
    )
    assert plan_feas["mode"] in ("paced", "mid_cap", "full_cap")
    assert 0 < (plan_feas["start_abs"] - p_sat.k) < 36, f"Expected late start in (0, 36), got {plan_feas}"

    # Saturation Canary (exact building_0502 / 0504 VAV_40 trap): 1 undersized zone on a 10-zone AHU cannot
    # reach comfort at -30 C while the other 9 zones are warm. Pillar 3 v1's hard tol_k=0.05 started at t=0
    # (+8.86% loss); L3a_v2's exact-reward objective MUST NOT blindly start at max horizon (t=0)!
    m40 = make_scalable_meta(nz=40, na=4, with_zone_map=False)
    p_sat_hard = DirectionBPolicy(m40, observer_mode="m2_only", late_start_v2_enabled=True, c0_comf_w_per_k=3514.0)
    p_sat_hard.peak = 80.0
    g_sat = p_sat_hard.members[0]
    ta_sat = np.full(g_sat.size, 293.2)
    ta_sat[0] = 289.5
    mf_sat = np.full(g_sat.size, 1.5)
    mf_sat[0] = 0.02
    p_sat_hard.load[g_sat] = -100.0
    p_sat_hard.load[g_sat[0]] = -1500.0
    plan_hard = p_sat_hard._solve_ahu_late_start_v2(
        0, g_sat, ta_sat, ta_sat.copy(), np.full(g_sat.size, 293.2), 243.15, 332.0, mf_sat, H=42
    )
    assert (plan_hard["start_abs"] - p_sat_hard.k) > 0, (
        f"Saturation Trap regression! Saturated AHU blindly started at max horizon (t=0): {plan_hard}"
    )


# ------------------------------------------------------------------ (g) H2 18:55 Trim & H3 Night Flush
def test_g_h2_evening_trim_and_h3_night_flush_applied_logging():
    meta = make_scalable_meta(nz=6, na=2, day_start=6, day_end=19)

    # 1) H2 18:55 trim disengages at 18:55 (hour=18.9167), does NOT disengage at 18:50 (hour=18.8333)
    p_h2 = DirectionBPolicy(meta, evening_trim_enabled=True)
    obs_1850 = build_obs_generic(meta, np.full(6, 290.0), oat_k=265.0, hour=18.0 + 50.0 / 60.0, day=1, occ_count=6.0, comfort_now=1.0)
    act_1850 = p_h2.get_action(obs_1850)
    assert p_h2._h2_trim_steps == 0 and np.any(act_1850["discrete_action"][:2] == 1)

    obs_1855 = build_obs_generic(meta, np.full(6, 290.0), oat_k=265.0, hour=18.0 + 55.0 / 60.0, day=1, occ_count=6.0, comfort_now=1.0)
    act_1855 = p_h2.get_action(obs_1855)
    assert p_h2._h2_trim_steps == 1
    assert np.all(act_1855["discrete_action"] == 0), f"H2 failed to disengage at 18:55: {act_1855['discrete_action']}"

    # 2) H3 Night Flush gating + per-zone damper + chiller OFF + exact `applied` logging
    p_h3 = DirectionBPolicy(meta, night_flush_enabled=True)
    # Prime temperatures: AHU_1 has zone 0 cool (294.0 <= 293.15+1.0), zones 1,2 warm (296.0, 297.0 > 294.15)
    # AHU_2 has zone 3 too cold (293.3 <= 293.15+0.5) -> AHU_2 MUST NOT flush!
    temps_nf = np.array([294.0, 296.0, 297.0, 293.3, 296.5, 297.0])
    oat_cool = 290.0  # mean(AHU_1)=295.67 -> diff 5.67 > 3.22 K, < 304 K

    # Guard 1: Without prior cooling day -> MUST NOT flush
    p_h3._prev_day_cooling_net = False
    obs_nf = build_obs_generic(meta, temps_nf, oat_k=oat_cool, hour=3.0, day=2, occ_count=0.0, comfort_now=0.0, max_flow=1.5)
    act_no = p_h3.get_action(obs_nf)
    assert p_h3._h3_flush_ahu_steps == 0 and np.all(act_no["discrete_action"] == 0)

    # Guard 2: With prior cooling day, but wait > 4.0 h (hour=1.0 -> wait=5.0 h) -> MUST NOT flush
    p_h3.reset()
    p_h3._prev_day_cooling_net = True
    obs_early = build_obs_generic(meta, temps_nf, oat_k=oat_cool, hour=1.0, day=2, occ_count=0.0, comfort_now=0.0, max_flow=1.5)
    p_h3.get_action(obs_early)
    assert p_h3._h3_flush_ahu_steps == 0

    # Guard 3: Weekend Friday night (day=4, hour=22.0 -> wait=99.0) -> MUST NOT flush
    obs_wknd = build_obs_generic(meta, temps_nf, oat_k=oat_cool, hour=22.0, day=4, occ_count=0.0, comfort_now=0.0, max_flow=1.5)
    p_h3.get_action(obs_wknd)
    assert p_h3._h3_flush_ahu_steps == 0

    # Guard 4: Valid weekday pre-morning (hour=3.0 -> wait=3.0 h <= 4.0 h) -> AHU_1 flushes, AHU_2 stays OFF!
    p_h3.reset()
    p_h3._prev_day_cooling_net = True
    act_fl = p_h3.get_action(obs_nf)
    assert p_h3._h3_flush_ahu_steps == 1
    assert act_fl["discrete_action"][0] == 1 and act_fl["discrete_action"][1] == 0
    assert act_fl["discrete_action"][-1] == 0, "Hot-water pump must stay OFF during night flush"

    # Decode AHU_1 commands: SAT=305 K (+1.0), P=200 Pa (-0.8), recirc=0.0 (-1.0), dampers=[0.1, 1.0, 1.0]
    cont = act_fl["continuous_action"]
    assert abs(float(cont[meta["temp_indices"][0]]) - 1.0) < 1e-5       # 305 K -> chiller OFF
    assert abs(float(cont[meta["pressure_indices"][0]]) - (-0.8)) < 1e-5  # 200 Pa
    assert abs(float(cont[meta["recirculation_indices"][0]]) - (-1.0)) < 1e-5  # 0.0 recirc (100% OA)
    expected_dampers = np.array([0.10, 1.0, 1.0])
    decoded_dampers = 0.5 * (cont[:3] + 1.0)
    assert np.allclose(decoded_dampers, expected_dampers, atol=1e-5), f"Bad per-zone dampers: {decoded_dampers}"

    # Verify EXACT `applied[-1]` logging: (conductance, supply=outside, delivered=0)
    cond_log, sup_log, deliv_log, _, _ = p_h3.applied[-1]
    expected_cond_g0 = expected_dampers * p_h3.AIR_WK * 1.5 * math.sqrt(200.0 / 2000.0)
    assert np.allclose(cond_log[:3], expected_cond_g0, rtol=1e-10, atol=1e-10)
    assert np.allclose(cond_log[3:], 0.0, atol=1e-12)
    assert np.allclose(sup_log[:3], oat_cool, atol=1e-12)
    assert np.allclose(deliv_log, 0.0, atol=1e-12)


# ------------------------------------------------------------------ (h) 120z / 8 AHU Latency Benchmark
def test_h_120z_8ahu_latency_benchmark():
    meta_120 = make_scalable_meta(nz=120, na=8, with_zone_map=False)
    pol = DirectionBPolicy(
        meta_120,
        observer_mode="bma_2state",
        occ_enabled=True,
        occ_innov_source="m2_slow",
        l1_joseph_enabled=True,
        lag_heat_enabled=True,
        aci_margin_enabled=True,
        binomial_holiday_enabled=True,
        occ_release_cold_k=5.0,
        late_start_v2_enabled=True,
        electric_weight_override=2.20,
        evening_trim_enabled=True,
        night_flush_enabled=True,
    )
    # Run 200 steps from 01:30 -> 18:10 (covers cold entry into 4.5h/3.5h window, staggered replans, daytime, departures)
    _, step_ms = run_closed_loop(
        pol,
        meta_120,
        steps=200,
        start_hour=1.5,
        day=0,
        oat_fn=lambda k, h: 252.0 + 3.0 * math.sin(k / 40.0),
        seed=77,
        init_temp=281.0,
    )
    avg_ms = float(np.mean(step_ms))
    max_ms = float(np.max(step_ms))
    p99_ms = float(np.percentile(step_ms, 99))
    diag = pol.experiment_diagnostics()
    assert diag["dirb_l3v2_calls"] > 0, "L3a_v2 scheduler did not fire during 120z latency test!"
    assert avg_ms <= 5.0, f"120z/8AHU avg latency {avg_ms:.2f} ms/step > 5.0 ms ceiling"
    assert max_ms <= 10.0, f"120z/8AHU max latency {max_ms:.2f} ms/step > 10.0 ms ceiling (p99={p99_ms:.2f})"


# ------------------------------------------------------------------ (i) run_jobs Timeout Drain + RegimeDirectionB Reset
def test_i_run_jobs_timeout_drain_and_regime_reset_guards(tmp_path):
    # 1) Verify build_phase_a_notebooks.py source contains the drain loop (no early `break` dropping in-flight)
    src = (ROOT / "notebook" / "build_phase_a_notebooks.py").read_text(encoding="utf-8")
    assert "budget_hit = False" in src
    assert "draining in-flight episodes without new submissions" in src

    # 2) Execute the exact fixed drain loop logic with a deterministic mock ThreadPoolExecutor
    jsonl_path = tmp_path / "drain_test.jsonl"
    todo = [(f"scen_{i}", "arm", 0, 100) for i in range(6)]
    workers = 3
    budget_sec = 0.08
    nb_start = time.time()
    done = {}
    submitted = []

    def mock_worker(spec):
        idx = int(spec[0].split("_")[1])
        # First 3 jobs: 0 finishes fast (0.02s), 1 & 2 finish after budget_sec (0.12s, 0.15s)
        delays = [0.02, 0.12, 0.15, 0.05, 0.05, 0.05]
        time.sleep(delays[idx])
        return {"scenario": spec[0], "loss": 0.01 + 0.001 * idx, "secs": delays[idx]}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(todo)
        in_flight = {}

        def _submit_next():
            try:
                spec = next(it)
            except StopIteration:
                return False
            submitted.append(spec[0])
            in_flight[ex.submit(mock_worker, spec)] = spec
            return True

        for _ in range(workers):
            if not _submit_next():
                break

        budget_hit = False
        while in_flight:
            done_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fu in done_futs:
                spec = in_flight.pop(fu)
                r = fu.result()
                with open(jsonl_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                done[spec[0]] = r
                if (not budget_hit) and len(in_flight) < workers:
                    if (time.time() - nb_start) >= budget_sec:
                        budget_hit = True
                    else:
                        _submit_next()

    # Every submitted in-flight job MUST be drained & persisted to JSONL (0 dropped!)
    lines = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert budget_hit is True, "Test failed to hit simulated budget"
    assert len(submitted) < len(todo), f"Budget guard failed to stop new submissions: {submitted}"
    assert len(lines) == len(submitted) == len(done), (
        f"Dropped in-flight episodes! submitted={len(submitted)}, written={len(lines)}, done={len(done)}"
    )

    # 3) RegimeHBD / RegimeDirectionBPolicy reset restores mild regime AND preserves explicit DirB overrides
    meta = make_scalable_meta(nz=6, na=2)
    p_reg = RegimeDirectionBPolicy(
        meta,
        l1_joseph_enabled=True,
        late_start_v2_enabled=True,
        electric_weight_override=2.20,
        occ_release_cold_k=5.0,
    )
    obs_cold = build_obs_generic(meta, np.full(6, 290.0), oat_k=245.0, hour=10.0, day=1, occ_count=6.0, comfort_now=1.0)
    p_reg.get_action(obs_cold)
    assert p_reg.regime == "cold" and p_reg.switches == 1
    assert abs(p_reg.ELECTRIC_WEIGHT - 2.20) < 1e-12, f"Regime switch clobbered ELECTRIC_WEIGHT: {p_reg.ELECTRIC_WEIGHT}"
    assert abs(p_reg.OCC_RELEASE_COLD - 5.0) < 1e-12, f"Regime switch clobbered OCC_RELEASE_COLD: {p_reg.OCC_RELEASE_COLD}"
    p_reg.reset()
    assert p_reg.regime == "mild" and p_reg.switches == 0 and p_reg.outside_ema is None
    assert abs(p_reg.LEAD_HOURS_PER_K - REGIME_PARAMS["mild"]["LEAD_HOURS_PER_K"]) < 1e-12
    assert abs(p_reg.ELECTRIC_WEIGHT - 2.20) < 1e-12, f"reset() clobbered ELECTRIC_WEIGHT: {p_reg.ELECTRIC_WEIGHT}"
    assert abs(p_reg.OCC_RELEASE_COLD - 5.0) < 1e-12, f"reset() clobbered OCC_RELEASE_COLD: {p_reg.OCC_RELEASE_COLD}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
