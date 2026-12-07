"""Roll out a policy on one scenario and log observations + per-zone ground truth.

Ground-truth per-zone occupancy is read *after* each step from the occupancy
model's per-interval cache (the exact values the reward used), so reading it
never advances the occupants' random chains. It is logged for offline scoring
only and is never passed to the policy.

Usage (from the starter-kit root, inside its venv):
    python /path/to/run_probe.py building_train_1/fairbanks_1 2016 out.npz
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smart_buildings import evaluate as ev  # noqa: E402
from probe_policy import ProbePolicy  # noqa: E402


def suffix(name: str) -> int:
    return int(re.findall(r"(\d+)", name)[-1])


def main() -> None:
    scen, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    d = Path("smart_buildings/training_scenarios") / scen
    env = ev.load_hybrid_environment(d / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    md = ev.create_building_meta_data(env, d)
    pol = ProbePolicy(md, env.action_spec())
    occ_model = env.building.occupancy
    names = md["observation_field_names"]
    idx = {n: i for i, n in enumerate(names)}
    vavs = pol.vavs
    rooms = [v.replace("VAV_", "room_") for v in vavs]
    zt = md["observation_normalization_metadata"]["zone_air_temperature_sensor"]
    mu, sd = zt["sample_mean"], np.sqrt(zt["sample_variance"])
    cols = {
        "temp": [idx[f"{v}_zone_air_temperature_sensor"] for v in vavs],
        "valve": [idx[f"{v}_reheat_valve_percentage_command"] for v in vavs],
        "damper": [idx[f"{v}_supply_air_damper_percentage_command"] for v in vavs],
        "flow_sp": [idx[f"{v}_supply_air_flowrate_setpoint"] for v in vavs],
    }
    # floor area per zone from the zone map (cells per zone id)
    zmap = md.get("zone_map")
    area = np.full(len(vavs), np.nan)
    ahu_of = np.zeros(len(vavs), dtype=int)
    for k, (ahu, rs) in enumerate(md["ahu_zone_assignments"].items()):
        for r in rs:
            if r in rooms:
                ahu_of[rooms.index(r)] = k

    obs, _ = env.reset()
    L = {k: [] for k in ["temp", "valve", "damper", "flow_sp", "occ_true", "n_occ",
                         "hour", "oat", "reward", "comfort_now"]}
    oat_i = pol.oat_i
    t0 = time.time()
    for s in range(steps):
        act = pol.get_action(obs)
        obs, rew, term, trunc, _ = env.step(act)
        cache = getattr(occ_model, "_occupancy_cache", {})
        L["occ_true"].append([float(cache.get(r, np.nan)) for r in rooms])
        L["temp"].append(mu + sd * obs[cols["temp"]])
        L["valve"].append(obs[cols["valve"]])
        L["damper"].append(obs[cols["damper"]])
        L["flow_sp"].append(obs[cols["flow_sp"]])
        L["n_occ"].append(float(obs[idx["num_occupants"]]))
        L["hour"].append(pol._hour(obs))
        L["oat"].append(pol._oat_k(obs))
        L["reward"].append(float(rew))
        L["comfort_now"].append(float(obs[idx["comfort_mode_now"]]))
        if term or trunc:
            break
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in L.items()}
    np.savez_compressed(out, **arr, ahu_of=ahu_of, vavs=np.array(vavs),
                        seconds=time.time() - t0)
    print(f"{scen}: {len(L['reward'])} steps, {time.time() - t0:.0f}s, "
          f"mean reward {np.mean(L['reward']):.5f}, "
          f"nan occ {np.isnan(arr['occ_true']).mean():.3f}")


if __name__ == "__main__":
    main()
