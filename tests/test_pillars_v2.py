"""Pure-NumPy unit tests for canonical v2_fixed Huong A policy modules.

Tests:
1. nmindui_base.py exact fidelity vs survey/smartbuildingbynmindui.ipynb
2. bma_v2_fixed vs bma_v1_old floor-collapse fix & edge cases
3. Physical-domain blending zero cross-term error
4. Gain clip consistency & physical prior alignment across room sizes
5. Conditional rls_ridge (zero decay on unexcited steps)
6. NaN zone isolation on rls_bias & Kalman state
7. RegimeHBD & RegimeScaleAdaptive2StatePolicy -16 C regime switching (MRO hook)
8. All 7 observer modes & all 4 Pillar 2 occ_innov_sources (including m2_slow & bma)
9. 60-step smoke rollouts for every mode, source, wrapper, and exact +0.01 Pa A0 perturbation
10. legacy_v1=True bit-exact vs NB3/NB4 PILLARS_SRC; m2_only bit-exact vs nmindui
11. RegimeHBD bit-exact vs notebook; RegimeScaleAdaptive2StatePolicy(m2_only) == TunedPolicy
12. bma_v2 math (sigmoid identity, scale invariance), occ_innov_source="bma" exact blend,
    per-fix v2_fixes ablation, MRO hook ordering, A0 sign flip at the 2000 Pa bound

Run:  python3 tests/test_pillars_v2.py   or   python3 -m pytest -q tests/test_pillars_v2.py
"""

import ast
import types

import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = ROOT / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

import nmindui_base  # noqa: E402
from nmindui_base import HeatBalanceDispatchPolicy  # noqa: E402
from pillars_policy import (  # noqa: E402
    A0PerturbedPolicyWrapper,
    RecoveryScheduledPolicy,
    SafePolicyWrapper,
    ScaleAdaptive2StatePolicy,
)
from regime_hbd import (  # noqa: E402
    PARAMS,
    REGIME_PARAMS,
    RegimeHBD,
    RegimeScaleAdaptive2StatePolicy,
    TunedPolicy,
)


def make_synthetic_zone_map(pixel_counts=(300, 500, 1500, 2500, 5000, 8000)):
    """Build a 2D zone_map with 6 distinct connected interior rooms (0=interior, 1=wall, 2=exterior).

    Areas = 0.04 * pixel_counts = [12, 20, 60, 100, 200, 320] m^2.
    """
    heights = []
    widths = []
    for c in pixel_counts:
        h = int(math.isqrt(c))
        while h > 1 and c % h != 0:
            h -= 1
        heights.append(h)
        widths.append(c // h)
    assert all(w * h == c for w, h, c in zip(widths, heights, pixel_counts))

    max_h = max(heights) + 4
    total_w = sum(w + 2 for w in widths) + 2
    grid = np.full((max_h, total_w), 2, dtype=np.int32)
    col = 1
    for h, w in zip(heights, widths):
        r0 = 1
        # Surrounding wall = 1, interior = 0
        grid[r0 : r0 + h + 2, col : col + w + 2] = 1
        grid[r0 + 1 : r0 + 1 + h, col + 1 : col + 1 + w] = 0
        col += w + 2
    return grid


def make_synthetic_meta(equal_areas=False):
    """Create a complete synthetic building_meta_data dict without smart_buildings dependency."""
    nz = 6
    zones = [f"VAV_{i + 1}" for i in range(nz)]
    obs_names = []
    for z in zones:
        obs_names.append(f"{z}_zone_air_temperature_sensor")
    for z in zones:
        obs_names.append(f"{z}_supply_air_flowrate_setpoint")
    obs_names.extend([
        "ahs_AHU_1_outside_air_temperature_sensor",
        "ahs_AHU_2_outside_air_temperature_sensor",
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

    # Continuous slots layout (total = 20):
    # 0..5: dampers, 6..11: valves, 12..13: SAT, 14..15: AHU static pressure,
    # 16: HWS diff pressure, 17..18: recirc, 19: HWS water temp
    counts = (2000,) * 6 if equal_areas else (300, 500, 1500, 2500, 5000, 8000)
    meta = {
        "n_continuous_action": 20,
        "n_discrete_action": 3,
        "observation_field_names": obs_names,
        "observation_normalization_metadata": {},
        "action_normalization_metadata": {
            "AHU_1_supply_air_static_pressure_setpoint": {
                "min_native_value": 0.0,
                "max_native_value": 2000.0,
                "min_normalized_value": -1.0,
                "max_normalized_value": 1.0,
            },
            "AHU_2_supply_air_static_pressure_setpoint": {
                "min_native_value": 0.0,
                "max_native_value": 2000.0,
                "min_normalized_value": -1.0,
                "max_normalized_value": 1.0,
            },
        },
        "zone_action_indices": zone_action_indices,
        "ahu_zone_assignments": {
            "AHU_1": ["room_1", "room_2", "room_3"],
            "AHU_2": ["room_4", "room_5", "room_6"],
        },
        "temp_indices": [12, 13],
        "pressure_indices": [14, 15, 16],
        "recirculation_indices": [17, 18],
        "water_indices": [19],
        "comfort_temp_window": [293.15, 297.15],
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "zone_map": make_synthetic_zone_map(counts),
    }
    return meta


def build_obs(meta, temps, oat_k=278.15, water_k=330.0, hour=9.0, day=1, occ_count=6.0, comfort_now=1.0):
    names = meta["observation_field_names"]
    col = {n: i for i, n in enumerate(names)}
    obs = np.zeros(len(names), dtype=np.float64)
    for i, t in enumerate(temps):
        obs[col[f"VAV_{i + 1}_zone_air_temperature_sensor"]] = t
        obs[col[f"VAV_{i + 1}_supply_air_flowrate_setpoint"]] = 1.5
    obs[col["ahs_AHU_1_outside_air_temperature_sensor"]] = oat_k
    obs[col["ahs_AHU_2_outside_air_temperature_sensor"]] = oat_k
    obs[col["hws_supply_water_temperature_sensor"]] = water_k
    obs[col["comfort_mode_now"]] = comfort_now
    obs[col["num_occupants"]] = occ_count
    ang_h = 2.0 * math.pi * (hour / 24.0)
    ang_d = 2.0 * math.pi * (day / 7.0)
    obs[col["hod_sin_000"]] = math.sin(ang_h)
    obs[col["hod_cos_000"]] = math.cos(ang_h)
    obs[col["dow_sin_000"]] = math.sin(ang_d)
    obs[col["dow_cos_000"]] = math.cos(ang_d)
    return obs


def run_synthetic_rollout(policy, meta, steps=60, oat_schedule=None, seed=42):
    """Lightweight closed-loop 2-state thermal plant rollout (pure NumPy)."""
    rng = np.random.default_rng(seed)
    nz = 6
    areas = np.array([12.0, 20.0, 60.0, 100.0, 200.0, 320.0])
    ta = np.full(nz, 291.5, dtype=np.float64)
    tm = np.full(nz, 292.0, dtype=np.float64)
    actions = []
    for k in range(steps):
        hour = (5.0 + k / 12.0) % 24.0
        comfort_now = 1.0 if 6.0 <= hour < 19.0 else 0.0
        occ = 6.0 if comfort_now > 0.5 else 0.0
        if comfort_now > 0.5 and k == steps - 10:
            occ = 5.0
        oat_k = float(oat_schedule(k)) if oat_schedule is not None else 276.15 + 2.0 * math.sin(k / 15.0)
        obs = build_obs(meta, ta, oat_k=oat_k, hour=hour, day=1, occ_count=occ, comfort_now=comfort_now)
        act = policy.get_action(obs)
        cont = act["continuous_action"]
        disc = act["discrete_action"]
        assert cont.shape == (meta["n_continuous_action"],), f"Bad continuous shape: {cont.shape}"
        assert disc.shape == (meta["n_discrete_action"],), f"Bad discrete shape: {disc.shape}"
        assert cont.dtype == np.float32, f"Expected float32, got {cont.dtype}"
        assert disc.dtype == np.int32, f"Expected int32, got {disc.dtype}"
        assert np.all(np.isfinite(cont)), "Non-finite continuous action"
        assert np.all(np.isfinite(disc)), "Non-finite discrete action"
        assert np.all((cont >= -1.0) & (cont <= 1.0)), f"Continuous out of bounds: {cont.min()}, {cont.max()}"
        assert np.all((disc >= 0) & (disc <= 1)), f"Discrete out of bounds: {disc}"
        guarded = getattr(policy, "stats", {}).get("guarded_steps", 0)
        assert guarded == 0, f"Policy swallowed {guarded} exception(s) inside get_action (step {k})"
        actions.append(act)

        # Simple physically plausible thermal step
        dampers = 0.5 * (cont[:nz] + 1.0)
        valves = 0.5 * (cont[nz : 2 * nz] + 1.0)
        q_heat = valves * 2500.0 * float(disc[-1])
        q_cool = -dampers * 400.0 * (ta - 289.0) * float(disc[0] | disc[1])
        cap = 3620.0 * areas
        dt_a = 300.0 * (q_heat + 0.1 * q_cool + 8.0 * areas * (tm - ta) + 0.5 * np.sqrt(areas) * (oat_k - ta)) / cap
        ta = np.clip(ta + dt_a + rng.normal(0.0, 0.02, size=nz), 260.0, 320.0)
        tm = tm + 0.02 * (ta - tm) + 0.002 * (oat_k - tm)
    return actions


# ------------------------------------------------------------------ Test 1
def test_nmindui_base_matches_notebook():
    nb_path = ROOT / "survey" / "smartbuildingbynmindui.ipynb"
    nb = json.load(open(nb_path, encoding="utf-8"))
    nb_src = "".join(nb["cells"][2]["source"]).rstrip()
    file_src = (COMMON_DIR / "nmindui_base.py").read_text(encoding="utf-8").rstrip()
    assert nb_src == file_src, "common/nmindui_base.py diverged from survey/smartbuildingbynmindui.ipynb"

    meta = make_synthetic_meta()
    pol = HeatBalanceDispatchPolicy(meta)
    assert pol.nz == 6 and pol.na == 2
    assert np.allclose(pol.area, [12.0, 20.0, 60.0, 100.0, 200.0, 320.0])
    run_synthetic_rollout(pol, meta, steps=15)
    diag = pol.experiment_diagnostics()
    assert "occupancy_ahu_on_steps" in diag
    assert "occupancy_lead_scale" in diag
    print("[PASS] test_nmindui_base_matches_notebook")


# ------------------------------------------------------------------ Test 2
def test_bma_v2_vs_v1_floor_collapse():
    meta = make_synthetic_meta()
    p_v1 = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", legacy_v1=True)
    p_v2 = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", legacy_v1=False)

    # Small zones (idx 0,1): M3 is 3x better than M2 (1.2e-4 vs 4.0e-5)
    # Large zones (idx 4,5): M2 is 3.13x better than M3 (atlanta_2 values: 3.8e-5 vs 1.19e-4)
    mse_m2_vec = np.array([1.2e-4, 1.2e-4, 8.0e-5, 8.0e-5, 3.8e-5, 3.8e-5])
    mse_m3_vec = np.array([4.0e-5, 4.0e-5, 8.0e-5, 8.0e-5, 1.19e-4, 1.19e-4])

    for pol in (p_v1, p_v2):
        # Seed applied/applied_oat history and run through real _observe() with controlled errors
        t_ref = np.full(6, 293.0)
        pol.seen = t_ref.copy()
        pol.mass = t_ref.copy()
        pol.x_kf = np.column_stack([t_ref, t_ref]).astype(np.float64)
        pol.applied = [
            (np.zeros(6), t_ref.copy(), np.zeros(6), False, t_ref.copy()),
            (np.zeros(6), t_ref.copy(), np.zeros(6), False, t_ref.copy()),
        ]
        pol.applied_oat = [t_ref.copy(), t_ref.copy()]
        pol.k = 30
        pol.mse_m2 = mse_m2_vec.copy()
        pol.mse_m3 = mse_m3_vec.copy()
        # Drive 80 steps of real _observe() keeping mse_m2 / mse_m3 pinned to the quiet-room values
        for _ in range(80):
            pol.mse_m2 = mse_m2_vec.copy()
            pol.mse_m3 = mse_m3_vec.copy()
            pol._observe(t_ref)
            pol.k += 1

    sep_v1 = float(np.mean(p_v1.bma_w3[p_v1._small_mask]) - np.mean(p_v1.bma_w3[p_v1._large_mask]))
    sep_v2 = float(np.mean(p_v2.bma_w3[p_v2._small_mask]) - np.mean(p_v2.bma_w3[p_v2._large_mask]))
    w3_large_v1 = float(np.mean(p_v1.bma_w3[p_v1._large_mask]))
    w3_large_v2 = float(np.mean(p_v2.bma_w3[p_v2._large_mask]))
    w3_small_v2 = float(np.mean(p_v2.bma_w3[p_v2._small_mask]))

    assert sep_v2 >= 0.25, f"Expected v2 separation >= 0.25, got {sep_v2:.4f}"
    assert sep_v2 > 0.75, f"Expected strong v2 separation (~0.80), got {sep_v2:.4f}"
    assert sep_v1 < 0.25, f"Expected v1 floor-collapsed separation < 0.25, got {sep_v1:.4f}"
    assert w3_large_v1 > 0.35 and w3_large_v2 < 0.12, (
        f"Expected v1 large crushed (>0.35) and v2 large low (<0.12), got {w3_large_v1:.4f} vs {w3_large_v2:.4f}"
    )

    # Edge cases: zero/zero, zero/nonzero, huge/tiny -> all finite and in [0.05, 0.95]
    test_pairs = [
        (0.0, 0.0, 0.5),
        (1e-3, 0.0, 0.95),
        (0.0, 1e-3, 0.05),
        (1e6, 1e-8, 0.95),
        (1e-8, 1e6, 0.05),
    ]
    for m2_e, m3_e, expected in test_pairs:
        lr = np.log(max(m2_e, 1e-8) / max(m3_e, 1e-8))
        rw = float(np.clip(1.0 / (1.0 + np.exp(-np.clip(p_v2.bma_temp * lr, -20.0, 20.0))), 0.05, 0.95))
        assert np.isfinite(rw) and abs(rw - expected) < 1e-6, f"Edge case ({m2_e}, {m3_e}) -> {rw} != {expected}"

    print(
        f"[PASS] test_bma_v2_vs_v1_floor_collapse "
        f"(v1 sep={sep_v1:.4f}, w3_large={w3_large_v1:.4f} | "
        f"v2 sep={sep_v2:.4f}, w3_small={w3_small_v2:.4f}, w3_large={w3_large_v2:.4f})"
    )


# ------------------------------------------------------------------ Test 3
def test_physical_domain_blending_zero_cross_term():
    meta = make_synthetic_meta()
    p_v1 = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", legacy_v1=True)
    p_v2 = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", legacy_v1=False)

    outside_z = np.full(6, 275.0)
    tm_now = np.full(6, 292.0)
    mass_now = np.full(6, 293.0)

    for pol in (p_v1, p_v2):
        pol.k = 100
        pol.bma_w3 = np.array([0.8, 0.7, 0.5, 0.5, 0.25, 0.15])
        pol.gain = 2.0 * pol.gain0
        pol.rls_theta[:, 0] = 0.8 * pol.gain0 * 1000.0  # g2 = 2.5 * g3
        pol.rls_theta[:, 1] = 0.4
        pol.rls_theta[:, 2] = 1.5
        pol.rls_theta[:, 3] = -0.1
        pol.rls_theta[:, 4] = 0.3
        pol.load = np.linspace(-200.0, 300.0, 6)

    g_v1, tie_v1, pull_v1 = p_v1._effective_model_params(True, outside_z, tm_now, mass_now)
    g_v2, tie_v2, pull_v2 = p_v2._effective_model_params(True, outside_z, tm_now, mass_now)

    w3 = p_v2._current_w3()
    g2 = p_v2.gain
    tie2 = p_v2.coupling
    pull2 = p_v2._mode_load(True) + tie2 * mass_now
    g3 = np.clip(p_v2.rls_theta[:, 0] / 1000.0, 0.25 * p_v2.gain0, 3.5 * p_v2.gain0)
    c_ext = p_v2.rls_theta[:, 1] / 20.0
    c_am = p_v2.rls_theta[:, 2] / 5.0
    q_base = p_v2.rls_theta[:, 3] + p_v2.rls_theta[:, 4] + p_v2.rls_bias
    tie3 = (c_ext + c_am) / g3
    pull3 = (c_ext * outside_z + c_am * tm_now + q_base) / g3

    target_g_tie = (1.0 - w3) * (g2 * tie2) + w3 * (g3 * tie3)
    target_g_pull = (1.0 - w3) * (g2 * pull2) + w3 * (g3 * pull3)

    err_tie_v2 = float(np.max(np.abs(g_v2 * tie_v2 - target_g_tie)))
    err_pull_v2 = float(np.max(np.abs(g_v2 * pull_v2 - target_g_pull)))
    err_tie_v1 = float(np.max(np.abs(g_v1 * tie_v1 - target_g_tie)))

    assert err_tie_v2 < 1e-12, f"Non-zero v2 tie cross-term error: {err_tie_v2}"
    assert err_pull_v2 < 1e-12, f"Non-zero v2 pull cross-term error: {err_pull_v2}"
    assert err_tie_v1 > 1e-2, f"Expected v1 to exhibit cross-term error, got {err_tie_v1}"
    print(
        f"[PASS] test_physical_domain_blending_zero_cross_term "
        f"(v2 err={err_tie_v2:.2e}, v1 cross-term err={err_tie_v1:.4f})"
    )


# ------------------------------------------------------------------ Test 4
def test_gain_clip_consistency_and_prior():
    meta = make_synthetic_meta()
    p_v2 = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", legacy_v1=False)
    assert np.allclose(p_v2.theta0[:, 0], p_v2.gain0 * 1000.0, rtol=1e-12)
    assert np.all(p_v2.theta0[:, 0] > 0.25 * p_v2.gain0 * 1000.0)
    assert np.all(p_v2.theta0[:, 0] < 3.5 * p_v2.gain0 * 1000.0)

    # Push RLS gain aggressively up and down; verify bounds exactly match _m3_step_state
    t_prev = np.full(6, 293.0)
    p_v2.x_kf = np.column_stack([t_prev, t_prev]).astype(np.float64)
    rec = (np.full(6, 500.0), np.full(6, 305.0), np.full(6, 4000.0), True, t_prev.copy())
    oat_prev = np.full(6, 275.0)
    for _ in range(30):
        p_v2._update_m3(t_prev, t_prev + 3.5, rec, oat_prev)
    g_from_theta = p_v2.rls_theta[:, 0] / 1000.0
    assert np.all(g_from_theta <= 3.5 * p_v2.gain0 + 1e-12)
    assert np.all(g_from_theta >= 0.25 * p_v2.gain0 - 1e-12)
    # Specifically verify small room (12 m^2 -> gain0*1000 = 6.91, 3.5*gain0*1000 = 24.17) wasn't falsely capped at 4.0
    _, _, _, _, g_step = p_v2._m3_step_state(t_prev, t_prev, rec[0], rec[1], rec[2], oat_prev, 1.0)
    assert np.allclose(g_from_theta, g_step, rtol=1e-12, atol=1e-12)
    print("[PASS] test_gain_clip_consistency_and_prior")


# ------------------------------------------------------------------ Test 5
def test_conditional_rls_ridge_zero_decay_on_unexcited():
    meta = make_synthetic_meta()
    p_v1 = ScaleAdaptive2StatePolicy(meta, observer_mode="rls2_adapt", legacy_v1=True, rls_ridge_base=0.003)
    p_v2 = ScaleAdaptive2StatePolicy(meta, observer_mode="rls2_adapt", legacy_v1=False, rls_ridge_base=0.003)

    t_prev = np.full(6, 293.0)
    for pol in (p_v1, p_v2):
        pol.x_kf = np.column_stack([t_prev, t_prev]).astype(np.float64)
        # Displace theta away from theta0 (strictly inside clip bounds)
        pol.rls_theta = pol.theta0.copy()
        pol.rls_theta[:, 0] = np.clip(1.4 * pol.theta0[:, 0], 0.3 * pol.gain0 * 1000.0, 3.0 * pol.gain0 * 1000.0)
        pol.rls_theta[:, 1] = np.clip(1.5 * pol.theta0[:, 1], 0.05, 3.0)
        # Shrink P so that idle x = [0, 0, 0, 1, 0] has xpx < rls_exc_thresh
        pol.rls_P = np.broadcast_to(np.diag([1e-6, 1e-6, 1e-6, 1e-6, 1e-6]), (6, 5, 5)).copy()
        pol.rls_bias = np.zeros(6)

    theta_v1_init = p_v1.rls_theta.copy()
    theta_v2_init = p_v2.rls_theta.copy()

    # Completely unexcited step: G=0, Q=0, oat=t_curr, tm=t_curr, mode=0, dy=0 -> innov=0, xpx=1e-6 < rls_exc_thresh
    rec_idle = (np.zeros(6), np.full(6, 293.0), np.zeros(6), False, t_prev.copy())
    oat_idle = t_prev.copy()
    for _ in range(25):
        p_v1._update_m3(t_prev, t_prev, rec_idle, oat_idle)
        p_v2._update_m3(t_prev, t_prev, rec_idle, oat_idle)

    drift_v2 = float(np.max(np.abs(p_v2.rls_theta - theta_v2_init)))
    drift_v1 = float(np.max(np.abs(p_v1.rls_theta - theta_v1_init)))
    assert drift_v2 < 1e-12, f"Expected ZERO ridge decay on unexcited v2 steps, got {drift_v2}"
    assert drift_v1 > 1e-2, f"Expected v1 to decay on unexcited steps, got {drift_v1}"

    # Now excite p_v2 (large P so xpx > rls_exc_thresh) with innov=0 -> ridge SHOULD pull toward theta0
    p_v2.rls_P = np.broadcast_to(np.diag([0.5, 0.5, 0.5, 0.5, 0.5]), (6, 5, 5)).copy()
    p_v2._update_m3(t_prev, t_prev, rec_idle, oat_idle)
    excited_drift_v2 = float(np.max(np.abs(p_v2.rls_theta - theta_v2_init)))
    assert excited_drift_v2 > 1e-4, f"Expected ridge to act on excited v2 step, got {excited_drift_v2}"
    print(
        f"[PASS] test_conditional_rls_ridge_zero_decay_on_unexcited "
        f"(unexcited drift v2={drift_v2:.2e}, v1={drift_v1:.4f}, excited v2={excited_drift_v2:.4f})"
    )


# ------------------------------------------------------------------ Test 6
def test_nan_zone_isolation_on_rls_bias():
    meta = make_synthetic_meta()
    p_v1 = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", legacy_v1=True)
    p_v2 = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", legacy_v1=False)

    t_prev = np.full(6, 293.0)
    t_curr = np.full(6, 293.2)
    t_curr[2] = np.nan  # Poison single zone
    rec = (np.full(6, 200.0), np.full(6, 298.0), np.full(6, 500.0), True, t_prev.copy())
    oat_prev = np.full(6, 278.0)

    for pol in (p_v1, p_v2):
        pol.x_kf = np.column_stack([t_prev, t_prev]).astype(np.float64)
        pol.rls_bias = np.array([0.05, 0.05, 0.123, 0.05, 0.05, 0.05])

    p_v1._update_m3(t_prev, t_curr, rec, oat_prev)
    e_m3_v2, sens_v2 = p_v2._update_m3(t_prev, t_curr, rec, oat_prev)

    assert np.isnan(p_v1.rls_bias[2]), "Expected v1 bug to produce NaN in rls_bias[2]"
    assert np.all(np.isfinite(p_v2.rls_bias)), f"v2 rls_bias contains NaN: {p_v2.rls_bias}"
    assert abs(p_v2.rls_bias[2] - 0.123) < 1e-12, f"v2 bad zone rls_bias was mutated: {p_v2.rls_bias[2]}"
    assert abs(p_v2.rls_bias[0] - 0.05) > 1e-6, "v2 good zones should still update rls_bias"
    assert np.all(np.isfinite(p_v2.rls_theta)), "v2 rls_theta contains NaN"
    assert np.all(np.isfinite(p_v2.x_kf)), "v2 x_kf contains NaN"
    assert np.all(np.isfinite(e_m3_v2)) and np.all(np.isfinite(sens_v2))
    print("[PASS] test_nan_zone_isolation_on_rls_bias")


# ------------------------------------------------------------------ Test 7
def test_regime_hbd_and_regime_scale_adaptive_switching():
    # Verify REGIME_PARAMS verbatim against alifeofavibecoder.ipynb
    nb_al = json.load(open(ROOT / "survey" / "alifeofavibecoder.ipynb", encoding="utf-8"))
    src_al = "".join(nb_al["cells"][2]["source"])
    assert '"threshold_c": -16.0' in src_al
    assert len(PARAMS) == 23
    assert REGIME_PARAMS["threshold_c"] == -16.0
    assert REGIME_PARAMS["hysteresis_k"] == 4.0
    assert REGIME_PARAMS["tau_hours"] == 24.0
    assert set(REGIME_PARAMS["mild"].keys()) == set(PARAMS)
    assert set(REGIME_PARAMS["cold"].keys()) == set(PARAMS)

    meta = make_synthetic_meta()
    p_hbd = TunedPolicy(meta)
    p_reg_bma = RegimeScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_innov_source="m2_slow")
    assert isinstance(p_hbd, RegimeHBD)

    # Temperature profile (tau=24h=288 steps, threshold=-16 C, hysteresis=4 K -> switch at -18 C / -14 C):
    # 0 C (30 steps) -> -30 C (350 steps, EMA drops below -18 C) -> +5 C (300 steps, EMA rises above -14 C)
    def oat_profile(k):
        if k < 30:
            return 273.15
        if k < 380:
            return 273.15 - 30.0
        return 273.15 + 5.0

    run_synthetic_rollout(p_hbd, meta, steps=680, oat_schedule=oat_profile)
    run_synthetic_rollout(p_reg_bma, meta, steps=680, oat_schedule=oat_profile)

    d_hbd = p_hbd.experiment_diagnostics()
    d_bma = p_reg_bma.experiment_diagnostics()
    assert d_hbd["regime_switches"] == 2, f"Expected 2 switches in RegimeHBD, got {d_hbd['regime_switches']}"
    assert d_bma["regime_switches"] == 2, f"Expected 2 switches in RegimeScaleAdaptive2StatePolicy, got {d_bma['regime_switches']}"
    assert abs(d_hbd["regime_cold_share"] - d_bma["regime_cold_share"]) < 1e-12
    assert p_reg_bma.regime == "mild"
    assert abs(p_reg_bma.LEAD_HOURS_PER_K - 0.0) < 1e-12
    # Check it is actually in cold constants during cold phase
    p_cold_check = RegimeScaleAdaptive2StatePolicy(meta)
    obs_cold = build_obs(meta, np.full(6, 293.0), oat_k=273.15 - 25.0)
    p_cold_check.get_action(obs_cold)
    assert p_cold_check.regime == "cold" and p_cold_check.switches == 1
    assert abs(p_cold_check.LEAD_HOURS_PER_K - 0.11) < 1e-12
    assert abs(p_cold_check.DISTURBANCE_RATE - REGIME_PARAMS["cold"]["DISTURBANCE_RATE"]) < 1e-12
    print(
        f"[PASS] test_regime_hbd_and_regime_scale_adaptive_switching "
        f"(switches={d_bma['regime_switches']}, cold_share={d_bma['regime_cold_share']:.3f})"
    )


# ------------------------------------------------------------------ Test 8
def test_control_modes_and_occ_sources_behavior():
    meta = make_synthetic_meta()
    # 1) static_50_50, static_scaleprior, hard_size_switch
    p_50 = ScaleAdaptive2StatePolicy(meta, observer_mode="static_50_50")
    p_sp = ScaleAdaptive2StatePolicy(meta, observer_mode="static_scaleprior")
    p_hs = ScaleAdaptive2StatePolicy(meta, observer_mode="hard_size_switch")
    for p in (p_50, p_sp, p_hs):
        p.k = 100
    assert np.allclose(p_50._current_w3(), 0.5)
    expected_sp = 1.0 / (1.0 + p_sp.scale_z)
    assert np.allclose(p_sp._current_w3(), expected_sp)
    # Run rollout on static_scaleprior and ensure w3 stays strictly equal to static prior after ramp
    run_synthetic_rollout(p_sp, meta, steps=40)
    assert np.allclose(p_sp.last_w3, expected_sp, atol=1e-12)

    expected_hs = (p_hs.area < np.median(p_hs.area)).astype(np.float64)
    assert np.allclose(p_hs._current_w3(), expected_hs)
    # Equal-area fallback for hard_size_switch -> 0.5 * ramp
    meta_eq = make_synthetic_meta(equal_areas=True)
    p_hs_eq = ScaleAdaptive2StatePolicy(meta_eq, observer_mode="hard_size_switch")
    p_hs_eq.k = 100
    assert np.allclose(p_hs_eq._current_w3(), 0.5)

    # 2) occ_innov_source="m2_slow" matches canonical m2 to machine precision when on nmindui constants
    p_m2 = ScaleAdaptive2StatePolicy(meta, observer_mode="m2_only", occ_enabled=True, occ_innov_source="m2")
    p_slow = ScaleAdaptive2StatePolicy(meta, observer_mode="m2_only", occ_enabled=True, occ_innov_source="m2_slow")
    assert not hasattr(p_m2, "_slow_gain"), "m2_slow shadow observer should not be instantiated when unused"
    assert hasattr(p_slow, "_slow_gain")
    run_synthetic_rollout(p_m2, meta, steps=30, seed=7)
    run_synthetic_rollout(p_slow, meta, steps=30, seed=7)
    assert np.allclose(p_m2.innovation, p_slow.innovation, atol=1e-12)
    assert np.allclose(p_m2.sensitivity, p_slow.sensitivity, atol=1e-12)

    # 3) On RegimeScaleAdaptive2StatePolicy, m2_slow differs from fast RegimeHBD M2 (0.847 vs 0.50)
    p_reg_m2 = RegimeScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_innov_source="m2")
    p_reg_slow = RegimeScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_innov_source="m2_slow")
    run_synthetic_rollout(p_reg_m2, meta, steps=30, seed=7)
    run_synthetic_rollout(p_reg_slow, meta, steps=30, seed=7)
    assert np.max(np.abs(p_reg_m2.innovation - p_reg_slow.innovation)) > 1e-4
    assert np.allclose(p_reg_slow._slow_gain0, 300.0 / (3620.0 * p_reg_slow.area))

    # 4) occ_innov_source="bma" sets blended innovation & sensitivity for k >= 12
    p_bma_occ = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True, occ_innov_source="bma")
    run_synthetic_rollout(p_bma_occ, meta, steps=30, seed=7)
    assert p_bma_occ.innovation is not None and np.all(np.isfinite(p_bma_occ.innovation))
    assert p_bma_occ.sensitivity is not None and np.all(p_bma_occ.sensitivity > 0.0)
    print("[PASS] test_control_modes_and_occ_sources_behavior")


# ------------------------------------------------------------------ Test 9
def test_smoke_rollouts_all_modes_sources_wrappers_and_a0():
    meta = make_synthetic_meta()

    # All 7 observer modes
    for mode in ScaleAdaptive2StatePolicy.VALID_MODES:
        pol = ScaleAdaptive2StatePolicy(meta, observer_mode=mode, occ_enabled=True, occ_innov_source="m2")
        run_synthetic_rollout(pol, meta, steps=60, seed=11)
        diag = pol.experiment_diagnostics()
        assert all(np.isfinite(v) for v in diag.values()), f"Non-finite diag in mode={mode}: {diag}"

    # All 4 occ_innov_sources
    for src in ScaleAdaptive2StatePolicy.VALID_OCC_SOURCES:
        pol = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True, occ_innov_source=src)
        run_synthetic_rollout(pol, meta, steps=60, seed=12)

    # legacy_v1=True and legacy_v1=False
    for legacy in (True, False):
        pol = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True, legacy_v1=legacy)
        run_synthetic_rollout(pol, meta, steps=60, seed=13)

    # RecoveryScheduledPolicy
    p_rec = RecoveryScheduledPolicy(meta, observer_mode="bma_2state", occ_enabled=True, occ_innov_source="m2")
    run_synthetic_rollout(p_rec, meta, steps=60, seed=14)

    # RegimeHBD, TunedPolicy, RegimeScaleAdaptive2StatePolicy (m2_slow & m2)
    for pol in (
        RegimeHBD(meta, params=REGIME_PARAMS),
        TunedPolicy(meta),
        RegimeScaleAdaptive2StatePolicy(meta, occ_innov_source="m2_slow"),
        RegimeScaleAdaptive2StatePolicy(meta, occ_innov_source="m2"),
    ):
        run_synthetic_rollout(pol, meta, steps=60, seed=15)

    # SafePolicyWrapper rollout + exception recovery
    p_safe = SafePolicyWrapper(ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True))
    run_synthetic_rollout(p_safe, meta, steps=60, seed=16)
    assert p_safe.guarded_steps == 0

    class BrokenPolicy:
        n_continuous = 20
        n_discrete = 3

        def get_action(self, obs):
            raise RuntimeError("boom")

    p_broken_safe = SafePolicyWrapper(BrokenPolicy())
    act_fb = p_broken_safe.get_action(np.zeros(21))
    assert p_broken_safe.guarded_steps == 1
    assert np.all(np.isfinite(act_fb["continuous_action"]))

    # A0PerturbedPolicyWrapper exact +0.01 Pa verification (delta_norm = 0.01 / 1000.0 = 1e-5)
    p_base = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True)
    p_a0_inner = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True)
    p_a0 = A0PerturbedPolicyWrapper(SafePolicyWrapper(p_a0_inner), delta_pa=0.01)

    on_checked = 0
    off_checked = 0
    for k in range(60):
        # Alternate comfort mode ON (AHUs active) and OFF (AHUs off)
        comfort_now = 1.0 if k < 40 else 0.0
        hour = 10.0 if k < 40 else 22.0
        temps = np.full(6, 290.0 if k < 40 else 295.0)
        obs = build_obs(meta, temps, oat_k=275.0, hour=hour, day=1, occ_count=6.0 * comfort_now, comfort_now=comfort_now)
        act_b = p_base.get_action(obs)
        act_p = p_a0.get_action(obs)
        assert np.array_equal(act_b["discrete_action"], act_p["discrete_action"])
        diff = act_p["continuous_action"] - act_b["continuous_action"]
        pressure_slots = set(meta["pressure_indices"][:2])
        for slot in range(meta["n_continuous_action"]):
            if slot not in pressure_slots:
                assert diff[slot] == 0.0, f"Non-pressure slot {slot} modified: {diff[slot]}"
        for a in range(2):
            slot = meta["pressure_indices"][a]
            if act_b["discrete_action"][a] == 1:
                if act_b["continuous_action"][slot] < 1.0 - 1e-5:
                    assert abs(float(diff[slot]) - 1e-5) < 1e-7, (
                        f"Expected exact +1e-5 (+0.01 Pa) diff on AHU {a}, got {diff[slot]}"
                    )
                    on_checked += 1
            else:
                assert diff[slot] == 0.0, f"OFF AHU {a} should not be perturbed, got {diff[slot]}"
                off_checked += 1

    assert on_checked > 0 and off_checked > 0, f"Expected both ON ({on_checked}) and OFF ({off_checked}) AHU checks"
    assert p_a0.perturbed_ahu_steps >= on_checked
    print(
        f"[PASS] test_smoke_rollouts_all_modes_sources_wrappers_and_a0 "
        f"(A0 exact +0.01 Pa checked on {on_checked} ON + {off_checked} OFF AHU steps)"
    )


# ------------------------------------------------------------------ helpers for exact-parity tests
def _flat_actions(actions):
    return np.concatenate([
        np.r_[a["continuous_action"].astype(np.float64), a["discrete_action"].astype(np.float64)] for a in actions
    ])


def _load_nb_string(nb_rel, var_name):
    nb = json.load(open(ROOT / nb_rel, encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == var_name
                and isinstance(node.value, ast.Constant)
            ):
                return node.value.value
    raise AssertionError(f"{var_name} not found in {nb_rel}")


def _load_old_pillars_module():
    """v1 reference = PILLARS_SRC embedded in NB3 (identical to NB4 and to the pre-v2 commit)."""
    src3 = _load_nb_string("notebook/nb3_pillar1_pillar2_closedloop.ipynb", "PILLARS_SRC")
    src4 = _load_nb_string("notebook/nb4_pillar3_unified_ablation.ipynb", "PILLARS_SRC")
    assert src3 == src4, "NB3 and NB4 PILLARS_SRC diverged"
    mod = types.ModuleType("old_pillars_v1")
    exec(compile(src3, "old_pillars_v1", "exec"), mod.__dict__)
    return mod


def _load_notebook_regime_namespace():
    nb = json.load(open(ROOT / "survey" / "alifeofavibecoder.ipynb", encoding="utf-8"))
    src = "".join(nb["cells"][2]["source"])
    src = src[: src.index("# Submission safety layer")]
    ns = {}
    exec(compile(src, "alifeofavibecoder_cell2", "exec"), ns)
    return ns


def _regime_oat_profile(k):
    if k < 30:
        return 273.15
    if k < 380:
        return 273.15 - 30.0
    return 273.15 + 5.0


# ------------------------------------------------------------------ Test 10
def test_legacy_v1_bit_exact_vs_nb3_and_m2_only_vs_nmindui():
    old = _load_old_pillars_module()
    meta = make_synthetic_meta()
    n_cases = 0
    for mode in ("m2_only", "rls2_raw", "rls2_adapt", "bma_2state"):
        for src in ("m2", "kalman"):
            p_old = old.ScaleAdaptive2StatePolicy(meta, observer_mode=mode, occ_enabled=True, occ_innov_source=src)
            p_new = ScaleAdaptive2StatePolicy(
                meta, observer_mode=mode, occ_enabled=True, occ_innov_source=src, legacy_v1=True
            )
            a_old = _flat_actions(run_synthetic_rollout(p_old, meta, steps=300, seed=3))
            a_new = _flat_actions(run_synthetic_rollout(p_new, meta, steps=300, seed=3))
            assert np.array_equal(a_old, a_new), f"legacy_v1 diverged from NB3 v1 for mode={mode}, src={src}"
            for attr in ("bma_w3", "mse_m2", "mse_m3", "rls_theta", "rls_bias", "rls_P", "gain", "load"):
                assert np.array_equal(getattr(p_old, attr), getattr(p_new, attr)), f"{attr} differs ({mode}, {src})"
            if p_old.x_kf is not None:
                assert np.array_equal(p_old.x_kf, p_new.x_kf)
            # v2_fixes=() is the same thing as legacy_v1=True
            p_none = ScaleAdaptive2StatePolicy(meta, observer_mode=mode, occ_enabled=True, occ_innov_source=src, v2_fixes=())
            assert np.array_equal(a_old, _flat_actions(run_synthetic_rollout(p_none, meta, steps=300, seed=3)))
            n_cases += 1

    p_old = old.RecoveryScheduledPolicy(meta)
    p_new = RecoveryScheduledPolicy(meta, legacy_v1=True)
    a_old = _flat_actions(run_synthetic_rollout(p_old, meta, steps=300, seed=4))
    a_new = _flat_actions(run_synthetic_rollout(p_new, meta, steps=300, seed=4))
    assert np.array_equal(a_old, a_new), "RecoveryScheduledPolicy legacy_v1 diverged from NB3/NB4"

    # m2_only (v1 and v2) == canonical nmindui_orig (occ=True)
    a_nm = _flat_actions(run_synthetic_rollout(HeatBalanceDispatchPolicy(meta), meta, steps=300, seed=6))
    for legacy in (True, False):
        p = ScaleAdaptive2StatePolicy(meta, observer_mode="m2_only", occ_enabled=True, legacy_v1=legacy)
        assert np.array_equal(a_nm, _flat_actions(run_synthetic_rollout(p, meta, steps=300, seed=6)))
    print(f"[PASS] test_legacy_v1_bit_exact_vs_nb3_and_m2_only_vs_nmindui ({n_cases} mode x source cases + recovery)")


# ------------------------------------------------------------------ Test 11
def test_regime_parity_with_notebook_and_shared_switching():
    ns = _load_notebook_regime_namespace()
    assert ns["PARAMS"] == PARAMS
    assert ns["REGIME_PARAMS"] == REGIME_PARAMS, "REGIME_PARAMS differ from alifeofavibecoder.ipynb"
    meta = make_synthetic_meta()

    p_nb = ns["TunedPolicy"](meta)
    p_ours = TunedPolicy(meta)
    p_scale_m2 = RegimeScaleAdaptive2StatePolicy(meta, observer_mode="m2_only", occ_innov_source="m2")
    a_nb = _flat_actions(run_synthetic_rollout(p_nb, meta, steps=680, oat_schedule=_regime_oat_profile, seed=5))
    a_ours = _flat_actions(run_synthetic_rollout(p_ours, meta, steps=680, oat_schedule=_regime_oat_profile, seed=5))
    a_scale = _flat_actions(run_synthetic_rollout(p_scale_m2, meta, steps=680, oat_schedule=_regime_oat_profile, seed=5))
    assert np.array_equal(a_nb, a_ours), "RegimeHBD diverged from alifeofavibecoder.ipynb"
    assert np.array_equal(a_ours, a_scale), "RegimeScaleAdaptive2StatePolicy(m2_only, m2) != TunedPolicy"
    assert p_nb.switches == p_ours.switches == p_scale_m2.switches == 2
    assert p_nb.experiment_diagnostics() == p_ours.experiment_diagnostics()

    # Fix 1 ordering: _update_regime must run before _observe inside _decide (200-step check)
    order = []

    class Probe(RegimeScaleAdaptive2StatePolicy):
        def _update_regime(self, obs):
            order.append("regime")
            super()._update_regime(obs)

        def _observe(self, reading):
            order.append("observe")
            super()._observe(reading)

    probe = Probe(meta)
    run_synthetic_rollout(probe, meta, steps=300, oat_schedule=lambda k: 273.15 - 30.0 if k >= 1 else 273.15)
    assert order[:2] == ["regime", "observe"] and order.count("regime") == 300
    assert all(order[2 * i] == "regime" and order[2 * i + 1] == "observe" for i in range(300))
    assert probe.experiment_diagnostics()["regime_switches"] > 0
    print("[PASS] test_regime_parity_with_notebook_and_shared_switching")


# ------------------------------------------------------------------ Test 12
def test_bma_v2_math_bma_occ_blend_fix_ablation_and_a0_flip():
    meta = make_synthetic_meta()
    p_v2 = ScaleAdaptive2StatePolicy(meta, legacy_v1=False)
    T = p_v2.bma_temp
    assert T == 2.0

    def raw_v2(m2, m3):
        lr = np.log(np.maximum(m2, 1e-8) / np.maximum(m3, 1e-8))
        return 1.0 / (1.0 + np.exp(-np.clip(T * lr, -20.0, 20.0)))

    def raw_v1(m2, m3):
        return (m2 + 1e-4) / (m2 + m3 + 2e-4)

    assert abs(raw_v2(3.8e-5, 1.19e-4) - 0.0925) < 2e-3  # atlanta_2 large: 0.42 (v1) -> ~0.09
    assert abs(raw_v2(4.0, 1.0) - 0.9412) < 1e-3  # mse_m2 = 4 mse_m3 -> ~0.94
    assert raw_v1(3.8e-5, 1.19e-4) > 0.38  # crushed near 0.39 even when M3 MSE is 3.1x worse
    r = np.array([0.1, 0.5, 1.0, 3.1, 7.0])
    assert np.allclose(raw_v2(r * 1e-4, 1e-4), r ** T / (1.0 + r ** T), atol=1e-12)
    for scale in (1e-3, 1e-1, 1.0, 1e3):  # scale invariance above 1e-8 guard (v2) vs scale dependence (v1)
        assert abs(raw_v2(3.8e-5 * scale, 1.19e-4 * scale) - raw_v2(3.8e-5, 1.19e-4)) < 1e-12
    assert abs(raw_v1(3.8e-5 * 1e3, 1.19e-4 * 1e3) - raw_v1(3.8e-5, 1.19e-4)) > 0.1

    # occ_innov_source="bma": innovation/sensitivity are exactly the w3-blend of M2 and M3
    p_bma = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True, occ_innov_source="bma")
    for steps in (20, 41):
        p_bma.reset()
        run_synthetic_rollout(p_bma, meta, steps=steps, seed=21)
        w3 = p_bma.last_w3
        assert np.any(w3 > 0.0)
        assert np.allclose(p_bma.innovation, (1.0 - w3) * p_bma._last_e_m2 + w3 * p_bma._last_e_m3, atol=1e-15)
        assert np.allclose(
            p_bma.sensitivity, (1.0 - w3) * p_bma._last_sens_m2 + w3 * p_bma._last_sens_m3, atol=1e-18
        )

    # Per-fix ablation: every single fix runs cleanly and is reported in diagnostics
    for fx in ScaleAdaptive2StatePolicy.V2_FIXES:
        p = ScaleAdaptive2StatePolicy(meta, observer_mode="bma_2state", occ_enabled=True, v2_fixes=(fx,))
        run_synthetic_rollout(p, meta, steps=40, seed=22)
        d = p.experiment_diagnostics()
        assert d[f"p1_fix_{fx}"] == 1.0 and sum(d[f"p1_fix_{f}"] for f in p.V2_FIXES) == 1.0
    d_all = ScaleAdaptive2StatePolicy(meta).experiment_diagnostics()
    assert all(d_all[f"p1_fix_{f}"] == 1.0 for f in ScaleAdaptive2StatePolicy.V2_FIXES)
    try:
        ScaleAdaptive2StatePolicy(meta, v2_fixes=("not_a_fix",))
        raise AssertionError("expected ValueError for unknown fix")
    except ValueError:
        pass

    # A0 wrapper: sign flip at the 2000 Pa bound keeps a non-zero 0.01 Pa perturbation
    class AtBound:
        na = 2
        ahus = ["AHU_1", "AHU_2"]
        pressure_slot = [14, 15, 16]
        act_norm = meta["action_normalization_metadata"]

        def get_action(self, obs):
            cont = np.zeros(20, dtype=np.float32)
            cont[14] = 1.0
            cont[15] = -0.5
            cont[16] = 1.0  # differential pressure slot must never be touched
            return {"continuous_action": cont, "discrete_action": np.array([1, 1, 1], dtype=np.int32)}

    w = A0PerturbedPolicyWrapper(AtBound(), delta_pa=0.01)
    act = w.get_action(None)
    to_pa = lambda v: (float(v) + 1.0) * 1000.0  # inverse of _encode for [0, 2000] Pa -> [-1, 1]
    assert abs((to_pa(act["continuous_action"][14]) - 2000.0) + 0.01) < 1e-3
    assert abs((to_pa(act["continuous_action"][15]) - 500.0) - 0.01) < 1e-3
    assert act["continuous_action"][16] == 1.0
    assert w.perturbed_ahu_steps == 2 and w.flipped_ahu_steps == 1
    print("[PASS] test_bma_v2_math_bma_occ_blend_fix_ablation_and_a0_flip")


def main():
    test_nmindui_base_matches_notebook()
    test_bma_v2_vs_v1_floor_collapse()
    test_physical_domain_blending_zero_cross_term()
    test_gain_clip_consistency_and_prior()
    test_conditional_rls_ridge_zero_decay_on_unexcited()
    test_nan_zone_isolation_on_rls_bias()
    test_regime_hbd_and_regime_scale_adaptive_switching()
    test_control_modes_and_occ_sources_behavior()
    test_smoke_rollouts_all_modes_sources_wrappers_and_a0()
    test_legacy_v1_bit_exact_vs_nb3_and_m2_only_vs_nmindui()
    test_regime_parity_with_notebook_and_shared_switching()
    test_bma_v2_math_bma_occ_blend_fix_ablation_and_a0_flip()
    print("\nALL 12 UNIT TEST SUITES PASSED!")


if __name__ == "__main__":
    main()
