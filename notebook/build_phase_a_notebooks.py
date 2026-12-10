"""Generator script for Phase A (Huong A) Kaggle notebooks and kernel-metadata.json files.

Reads canonical source files verbatim from disk:
- common/nmindui_base.py
- common/pillars_policy.py
- common/regime_hbd.py

Generates 5 offline experiment notebooks + 1 clean competition submission notebook in:
- notebook/<name>.ipynb
- notebook/kaggle_push/<push_dir>/<name>.ipynb + kernel-metadata.json
"""

import json
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
COMMON_DIR = ROOT_DIR / "common"
NB_DIR = ROOT_DIR / "notebook"
PUSH_DIR = NB_DIR / "kaggle_push"

NMINDUI_SRC = (COMMON_DIR / "nmindui_base.py").read_text(encoding="utf-8")
PILLARS_SRC = (COMMON_DIR / "pillars_policy.py").read_text(encoding="utf-8")
REGIME_SRC = (COMMON_DIR / "regime_hbd.py").read_text(encoding="utf-8")


PHASE_A_HARNESS_SRC = '''"""Shared Phase A (Huong A) experiment harness, OOD-12 registry, policy factory,
episode runner, paired statistics, and LaTeX/CSV/JSON exporters.
"""

import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

OOD12_CLIMATES = [
    "fairbanks_1",
    "minneapolis_1",
    "denver_2",
    "atlanta_2",
    "phoenix_5",
    "singapore_7",
] * 2

NB4_6_SCENARIOS = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_1/atlanta_2",
    "building_train_1/phoenix_5",
    "building_train_8/singapore_7",
    "building_train_1/minneapolis_1",
]

_EV = {}


def _get_ev(root):
    root_str = str(root)
    if root_str not in _EV:
        os.chdir(root_str)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        from smart_buildings import evaluate as ev
        _EV[root_str] = ev
    return _EV[root_str]


def _load_regime_diag_class():
    from regime_hbd import TunedPolicy

    class RegimeHBDWithOccDiag(TunedPolicy):
        """Non-invasive diagnostic wrapper over TunedPolicy (verbatim alifeofavibecoder)
        recording occupancy SNR and release mask without altering any control action.
        """

        def reset(self):
            super().reset()
            n = self.nz
            self._occ_spread_sum = 0.0
            self._occ_spread_n = 0
            self._occ_snr_ratio_sum = 0.0
            self._occ_snr_ratio_n = 0
            self.last_release_active = False
            self.last_released_mask = np.zeros(n, dtype=bool)
            self.last_comfort_now = True

        def _sense(self, obs):
            prev_c1, prev_c2 = self.count_1, self.count_2
            super()._sense(obs)
            if (
                not self.sense_dead
                and self.count_col is not None
                and prev_c1 is not None
                and prev_c2 is not None
                and prev_c1 != prev_c2
                and self.innovation is not None
                and self.sensitivity is not None
            ):
                change = prev_c1 - prev_c2
                raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
                surprise = raw - np.median(raw)
                for group in self.members:
                    if group.size >= 4:
                        surprise[group] = raw[group] - np.median(raw[group])
                spread = 1.4826 * float(np.median(np.abs(surprise)))
                self._occ_spread_sum += spread
                self._occ_spread_n += 1
                if round(abs(change)) == 1 and self.nz >= 3:
                    best = float(np.max(surprise))
                    self._occ_snr_ratio_sum += best / max(spread, 1e-6)
                    self._occ_snr_ratio_n += 1

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self.last_comfort_now = bool(now)
            self.last_release_active = bool(
                now
                and engaged
                and self.OCC_ENABLED
                and (not self.sense_dead)
                and (not self.day_off)
                and self.leaving
                and self.released.any()
            )
            self.last_released_mask = (
                self.released.copy() if self.last_release_active else np.zeros(self.nz, dtype=bool)
            )
            return low, high, now, engaged

        def experiment_diagnostics(self):
            out = super().experiment_diagnostics()
            out["occ_mean_spread"] = (
                float(self._occ_spread_sum / self._occ_spread_n) if self._occ_spread_n else 0.0
            )
            out["occ_mean_snr_ratio"] = (
                float(self._occ_snr_ratio_sum / self._occ_snr_ratio_n) if self._occ_snr_ratio_n else 0.0
            )
            return out

    return RegimeHBDWithOccDiag


def make_policy(arm_name, meta, action_spec):
    """Canonical Phase A policy factory. Always enables occupancy and wraps with SafePolicyWrapper."""
    from pillars_policy import (
        A0PerturbedPolicyWrapper,
        SafePolicyWrapper,
        ScaleAdaptive2StatePolicy,
    )
    from regime_hbd import RegimeScaleAdaptive2StatePolicy

    name = str(arm_name)
    if name == "01_nmindui_orig":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="m2_only", occ_enabled=True, occ_innov_source="m2", legacy_v1=False
        )
    elif name == "02_a0_null_001pa":
        base = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="m2_only", occ_enabled=True, occ_innov_source="m2", legacy_v1=False
        )
        inner = A0PerturbedPolicyWrapper(base, delta_pa=0.01)
    elif name in ("02_alifeofavibecoder", "04_alifeofavibecoder", "06_regime_fast_m2"):
        RegimeDiag = _load_regime_diag_class()
        inner = RegimeDiag(meta, action_spec)
    elif name == "03_bma_v1_old":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="bma_2state", legacy_v1=True, occ_enabled=True, occ_innov_source="m2"
        )
    elif name in ("04_bma_v2_fixed", "03_bma_v2_fixed", "05_decoupled_bma_m2"):
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="bma_2state", legacy_v1=False, occ_enabled=True, occ_innov_source="m2"
        )
    elif name == "05_m3_raw_v2":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="rls2_raw", legacy_v1=False, occ_enabled=True, occ_innov_source="m2"
        )
    elif name == "06_m3_adapt_v2":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="rls2_adapt", legacy_v1=False, occ_enabled=True, occ_innov_source="m2"
        )
    elif name == "07_static_50_50":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="static_50_50", legacy_v1=False, occ_enabled=True, occ_innov_source="m2"
        )
    elif name in ("08_static_scaleprior", "06_static_scaleprior"):
        inner = ScaleAdaptive2StatePolicy(
            meta,
            action_spec,
            observer_mode="static_scaleprior",
            legacy_v1=False,
            occ_enabled=True,
            occ_innov_source="m2",
        )
    elif name == "09_hard_size_switch":
        inner = ScaleAdaptive2StatePolicy(
            meta,
            action_spec,
            observer_mode="hard_size_switch",
            legacy_v1=False,
            occ_enabled=True,
            occ_innov_source="m2",
        )
    elif name == "10_bma_v2_ridge_0003":
        inner = ScaleAdaptive2StatePolicy(
            meta,
            action_spec,
            observer_mode="bma_2state",
            legacy_v1=False,
            rls_ridge_base=0.0003,
            occ_enabled=True,
            occ_innov_source="m2",
        )
    elif name == "11_bma_v2_ridge_0030":
        inner = ScaleAdaptive2StatePolicy(
            meta,
            action_spec,
            observer_mode="bma_2state",
            legacy_v1=False,
            rls_ridge_base=0.0030,
            occ_enabled=True,
            occ_innov_source="m2",
        )
    elif name == "01_coupled_m2_m2":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="m2_only", legacy_v1=False, occ_enabled=True, occ_innov_source="m2"
        )
    elif name == "02_coupled_m3_m3":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="rls2_adapt", legacy_v1=False, occ_enabled=True, occ_innov_source="kalman"
        )
    elif name == "03_bma_to_m3":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="bma_2state", legacy_v1=False, occ_enabled=True, occ_innov_source="kalman"
        )
    elif name == "04_coupled_bma_bma":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="bma_2state", legacy_v1=False, occ_enabled=True, occ_innov_source="bma"
        )
    elif name == "05_regime_plus_bma_v2_m2slow":
        inner = RegimeScaleAdaptive2StatePolicy(
            meta,
            action_spec,
            observer_mode="bma_2state",
            legacy_v1=False,
            occ_enabled=True,
            occ_innov_source="m2_slow",
        )
    elif name == "07_bma_v2_floor277":
        inner = ScaleAdaptive2StatePolicy(
            meta,
            action_spec,
            observer_mode="bma_2state",
            legacy_v1=False,
            occ_enabled=True,
            occ_innov_source="m2",
            standby_floor_k=277.0,
        )
    else:
        raise ValueError(f"Unknown Phase A arm: {arm_name}")
    return SafePolicyWrapper(inner)


def resolve_shipped_scenario_dir(root, scen_name):
    b, w = scen_name.split("/")
    for sub in ("training_scenarios", "evaluation_scenarios"):
        d = Path(root) / "smart_buildings" / sub / b / w
        if (d / "config.gin").exists():
            return d
    raise FileNotFoundError(f"Scenario not found: {scen_name} under {root}")


def build_nb4_6_scenarios(root, out_dir, include_minneapolis=True):
    """Resolve the 5 shipped scenarios + generated building_train_1/minneapolis_1."""
    out_dir = Path(out_dir)
    scen_dirs = {}
    scen_meta = {}
    base_list = [
        "building_train_1/fairbanks_1",
        "building_train_4/denver_2",
        "building_train_1/atlanta_2",
        "building_train_1/phoenix_5",
        "building_train_8/singapore_7",
    ]
    scenarios = []
    for s in base_list:
        d = resolve_shipped_scenario_dir(root, s)
        scen_dirs[s] = d
        b = s.split("/")[0]
        byaml = Path(root) / "smart_buildings" / "buildings" / f"{b}.yaml"
        sha = hashlib.sha256(byaml.read_bytes()).hexdigest()[:12] if byaml.exists() else "shipped"
        scen_meta[s] = {"yaml_sha256": sha}
        scenarios.append(s)

    if include_minneapolis:
        bld_yaml = Path(root) / "smart_buildings" / "buildings" / "building_train_1.yaml"
        wx_yaml = Path(root) / "smart_buildings" / "weather" / "minneapolis_1.yaml"
        if bld_yaml.exists() and wx_yaml.exists():
            cwd_bak = os.getcwd()
            try:
                os.chdir(root)
                from smart_buildings.smart_control.utils.scenario_generator import (
                    generate_scenario_from_config,
                    load_scenario_from_parts,
                )

                gen_out = out_dir / "gen_scenarios"
                gen_out.mkdir(parents=True, exist_ok=True)
                cfg = load_scenario_from_parts(str(bld_yaml), "minneapolis_1", output_base_dir=str(gen_out))
                r = generate_scenario_from_config(cfg)
                msp_dir = Path(r["output_dir"]).resolve()
                if (msp_dir / "config.gin").exists():
                    s = "building_train_1/minneapolis_1"
                    scen_dirs[s] = msp_dir
                    scen_meta[s] = {"yaml_sha256": hashlib.sha256(bld_yaml.read_bytes()).hexdigest()[:12]}
                    scenarios.append(s)
            finally:
                os.chdir(cwd_bak)
    return scenarios, scen_dirs, scen_meta


def _probe_building_nz_and_na(root, bld_yaml, probe_out_dir):
    """Deterministically probe exact zone count (nz) and AHU count (na) from generated building YAML."""
    ev = _get_ev(root)
    cwd_bak = os.getcwd()
    probe_scen_dir = None
    try:
        os.chdir(root)
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        cfg = load_scenario_from_parts(str(bld_yaml), "minneapolis_1", output_base_dir=str(probe_out_dir))
        r = generate_scenario_from_config(cfg)
        probe_scen_dir = Path(r["output_dir"]).resolve()
        env = ev.load_hybrid_environment(probe_scen_dir / "config.gin")
        meta = ev.create_building_meta_data(env, probe_scen_dir)
        nz = int(len(meta["zone_action_indices"]))
        ahus = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        na = int(len(ahus))
        del env
        gc.collect()
        return nz, na
    finally:
        os.chdir(cwd_bak)
        if probe_scen_dir is not None and probe_scen_dir.exists():
            shutil.rmtree(probe_scen_dir, ignore_errors=True)


def build_ood12_scenarios(root, out_dir, min_zones=20, max_zones=65, seed_start=701, seed_end=900):
    """Deterministic OOD-12 unseen building registry across kernels.

    Iterates candidate seeds in [seed_start, seed_end), accepts the first 12 buildings
    with min_zones <= nz <= max_zones, pairs them with OOD12_CLIMATES, and writes
    ood12_manifest.json in out_dir.
    """
    out_dir = Path(out_dir)
    gen_bld_dir = out_dir / "gen_buildings"
    gen_scen_dir = out_dir / "gen_ood12_scenarios"
    probe_dir = out_dir / "_probe_ood12"
    gen_bld_dir.mkdir(parents=True, exist_ok=True)
    gen_scen_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "ood12_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(manifest) == 12 and all((Path(item["scen_dir"]) / "config.gin").exists() for item in manifest):
            scenarios = [item["scenario"] for item in manifest]
            scen_dirs = {item["scenario"]: Path(item["scen_dir"]) for item in manifest}
            scen_meta = {
                item["scenario"]: {
                    "nz": item["nz"],
                    "n_ahu": item["n_ahu"],
                    "yaml_sha256": item["yaml_sha256"],
                    "seed": item["seed"],
                }
                for item in manifest
            }
            return scenarios, scen_dirs, scen_meta, manifest

    cwd_bak = os.getcwd()
    manifest = []
    scenarios = []
    scen_dirs = {}
    scen_meta = {}
    try:
        os.chdir(root)
        from smart_buildings.run_floor_generator import main as gen_floor_main
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        for seed in range(int(seed_start), int(seed_end)):
            if len(manifest) >= 12:
                break
            try:
                os.chdir(root)
                bld_yaml = gen_bld_dir / f"building_{seed:04d}.yaml"
                if not bld_yaml.exists():
                    try:
                        gen_floor_main(["--seeds", str(seed), "--no-pdf", "--output-dir", str(gen_bld_dir)])
                    except SystemExit as se:
                        print(f"  [OOD-12 skip-gen] seed={seed} exited with code={se.code}", flush=True)
                        continue
                if not bld_yaml.exists():
                    continue
                nz, na = _probe_building_nz_and_na(root, bld_yaml, probe_dir)
                if not (min_zones <= nz <= max_zones):
                    print(f"  [OOD-12 skip] seed={seed} nz={nz} outside [{min_zones}, {max_zones}]", flush=True)
                    continue

                idx = len(manifest)
                weather = OOD12_CLIMATES[idx]
                os.chdir(root)
                cfg = load_scenario_from_parts(str(bld_yaml), weather, output_base_dir=str(gen_scen_dir))
                r = generate_scenario_from_config(cfg)
                sdir = Path(r["output_dir"]).resolve()
                if not (sdir / "config.gin").exists():
                    continue
                yaml_sha = hashlib.sha256(bld_yaml.read_bytes()).hexdigest()[:12]
                scen_name = f"building_{seed:04d}/{weather}"
                entry = {
                    "index": idx,
                    "seed": int(seed),
                    "building": f"building_{seed:04d}",
                    "weather": weather,
                    "scenario": scen_name,
                    "nz": int(nz),
                    "n_ahu": int(na),
                    "yaml_sha256": yaml_sha,
                    "scen_dir": str(sdir),
                }
                manifest.append(entry)
                scenarios.append(scen_name)
                scen_dirs[scen_name] = sdir
                scen_meta[scen_name] = {
                    "nz": int(nz),
                    "n_ahu": int(na),
                    "yaml_sha256": yaml_sha,
                    "seed": int(seed),
                }
                print(
                    f"  [OOD-12 {idx+1:2d}/12] {scen_name:28s} nz={nz:2d} na={na:2d} sha={yaml_sha}",
                    flush=True,
                )
            except Exception as e:
                print(f"  [OOD-12 err] seed={seed}: {e}", flush=True)
                continue
    finally:
        os.chdir(cwd_bak)
        shutil.rmtree(probe_dir, ignore_errors=True)

    if len(manifest) != 12:
        raise RuntimeError(f"Only collected {len(manifest)}/12 OOD-12 buildings in range({seed_start}, {seed_end})")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return scenarios, scen_dirs, scen_meta, manifest


def build_ood_single_scenario(root, out_dir, start_seed=700, weather="minneapolis_1", min_zones=20, max_zones=65):
    """Find first valid unseen building >= start_seed with min_zones <= nz <= max_zones."""
    out_dir = Path(out_dir)
    gen_bld_dir = out_dir / "gen_buildings"
    gen_scen_dir = out_dir / "gen_ood_single"
    probe_dir = out_dir / "_probe_ood_single"
    gen_bld_dir.mkdir(parents=True, exist_ok=True)
    gen_scen_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    cwd_bak = os.getcwd()
    try:
        os.chdir(root)
        from smart_buildings.run_floor_generator import main as gen_floor_main
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        for seed in range(int(start_seed), int(start_seed) + 120):
            try:
                os.chdir(root)
                bld_yaml = gen_bld_dir / f"building_{seed:04d}.yaml"
                if not bld_yaml.exists():
                    try:
                        gen_floor_main(["--seeds", str(seed), "--no-pdf", "--output-dir", str(gen_bld_dir)])
                    except SystemExit as se:
                        print(f"  [OOD-12 skip-gen] seed={seed} exited with code={se.code}", flush=True)
                        continue
                if not bld_yaml.exists():
                    continue
                nz, na = _probe_building_nz_and_na(root, bld_yaml, probe_dir)
                if not (min_zones <= nz <= max_zones):
                    print(f"  [OOD-single skip] seed={seed} nz={nz} outside [{min_zones}, {max_zones}]", flush=True)
                    continue
                os.chdir(root)
                cfg = load_scenario_from_parts(str(bld_yaml), weather, output_base_dir=str(gen_scen_dir))
                r = generate_scenario_from_config(cfg)
                sdir = Path(r["output_dir"]).resolve()
                if not (sdir / "config.gin").exists():
                    continue
                yaml_sha = hashlib.sha256(bld_yaml.read_bytes()).hexdigest()[:12]
                scen_name = f"building_{seed:04d}/{weather}"
                meta_info = {"nz": int(nz), "n_ahu": int(na), "yaml_sha256": yaml_sha, "seed": int(seed)}
                return scen_name, sdir, meta_info
            except Exception as e:
                print(f"  [OOD-single err] seed={seed}: {e}", flush=True)
                continue
    finally:
        os.chdir(cwd_bak)
        shutil.rmtree(probe_dir, ignore_errors=True)
    raise RuntimeError(f"Could not find valid OOD single building >= {start_seed}")


def run_episode(args):
    """Worker entrypoint for a single closed-loop episode."""
    root, scen_name, scen_dir_str, arm_name, steps, occ_seed, extra_meta = args
    t0 = time.time()
    try:
        ev = _get_ev(root)
        scen_dir = Path(scen_dir_str)
        env = ev.load_hybrid_environment(scen_dir / "config.gin")

        # Re-seed stochastic occupancy chain BEFORE SimulationTracker.reset()
        occ_obj = getattr(env.building, "_occupancy", None) or getattr(env.building, "occupancy", None)
        if occ_seed is not None and int(occ_seed) != 17321 and occ_obj is not None:
            if hasattr(occ_obj, "_random_state"):
                occ_obj._random_state = np.random.RandomState(int(occ_seed))
            if hasattr(occ_obj, "_zone_occupants"):
                occ_obj._zone_occupants = {}
            if hasattr(occ_obj, "_occupancy_cache_key"):
                occ_obj._occupancy_cache_key = None
            if hasattr(occ_obj, "_occupancy_cache"):
                occ_obj._occupancy_cache = {}

        tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, scen_dir)
        pol = make_policy(arm_name, meta, env.action_spec())

        names = [str(n) for n in meta["observation_field_names"]]
        idx = {n: i for i, n in enumerate(names)}
        zones = sorted(meta["zone_action_indices"].keys())
        rooms = [z.replace("VAV_", "room_") for z in pol.zones]
        temp_cols = np.array([idx[f"{z}_zone_air_temperature_sensor"] for z in zones], dtype=int)
        tnorm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        t_mean = float(tnorm.get("sample_mean", 295.0))
        t_std = float(tnorm.get("sample_std", np.sqrt(tnorm.get("sample_variance", 1.0))))
        c_lo, c_hi = float(meta["comfort_temp_window"][0]), float(meta["comfort_temp_window"][1])
        i_now = idx.get("comfort_mode_now")
        i_occ = idx.get("num_occupants")

        tr.reset()
        obs = tr.last_obs
        sha = hashlib.sha256()
        occ_sha = hashlib.sha256()
        pol_ms_total = 0.0
        pol_ms_max = 0.0
        min_occ_margin_k = 999.0
        min_zone_temp_k = 999.0

        gt_valid_steps = 0
        gt_rel_tot = 0
        gt_rel_tp = 0
        gt_rel_fp = 0
        gt_aft_empty = 0
        gt_aft_tp = 0

        for _ in range(int(steps)):
            o_arr = np.asarray(obs, dtype=float)
            raw_t = o_arr[temp_cols]
            t_k = np.where(raw_t > 150.0, raw_t, raw_t * t_std + t_mean)
            if np.all(np.isfinite(t_k)):
                min_zone_temp_k = min(min_zone_temp_k, float(np.min(t_k)))
                is_occ_now = (i_now is not None and o_arr[i_now] > 0.5) and (i_occ is None or o_arr[i_occ] > 0.5)
                if is_occ_now:
                    margin_k = float(min(np.min(t_k - c_lo), np.min(c_hi - t_k)))
                    if margin_k < min_occ_margin_k:
                        min_occ_margin_k = margin_k

            hour_cur, _ = pol._clock(o_arr)
            tp0 = time.perf_counter()
            raw_act = pol.get_action(obs)
            dt_ms = (time.perf_counter() - tp0) * 1000.0
            pol_ms_total += dt_ms
            if dt_ms > pol_ms_max:
                pol_ms_max = dt_ms

            if hasattr(pol, "last_released_mask"):
                rel_mask = np.asarray(pol.last_released_mask, dtype=bool).copy()
                comf_now = bool(getattr(pol, "last_comfort_now", False))
            else:
                comf_now = bool(o_arr[i_now] > 0.5) if i_now is not None else False
                rel_active = bool(
                    comf_now
                    and getattr(pol, "OCC_ENABLED", False)
                    and (not getattr(pol, "sense_dead", True))
                    and (not getattr(pol, "day_off", True))
                    and getattr(pol, "leaving", False)
                    and np.any(getattr(pol, "released", False))
                )
                rel_mask = (
                    np.asarray(pol.released, dtype=bool).copy()
                    if rel_active
                    else np.zeros(pol.nz, dtype=bool)
                )

            act = ev.validate_action(raw_act, env.action_spec())
            sha.update(np.asarray(act["continuous_action"]).tobytes())
            sha.update(np.asarray(act["discrete_action"]).tobytes())
            obs, _, term, trunc, _ = tr.step(act)

            # Read ground-truth occupancy strictly AFTER tr.step() for offline precision/recall only
            if occ_obj is not None:
                cache = getattr(occ_obj, "_occupancy_cache", {})
                if cache:
                    true_occ = np.array([float(cache.get(r, np.nan)) for r in rooms], dtype=np.float64)
                    occ_sha.update(np.nan_to_num(true_occ, nan=-1.0).astype(np.float32).tobytes())
                    if comf_now and (not np.any(np.isnan(true_occ))):
                        gt_valid_steps += 1
                        gt_rel_tot += int(rel_mask.sum())
                        gt_rel_tp += int(np.sum(rel_mask & (true_occ <= 0.0)))
                        gt_rel_fp += int(np.sum(rel_mask & (true_occ > 0.0)))
                        if hour_cur >= 13.0 and float(true_occ.sum()) > 0.0:
                            gt_aft_empty += int(np.sum(true_occ <= 0.0))
                            gt_aft_tp += int(np.sum(rel_mask & (true_occ <= 0.0)))

            if term or trunc:
                break

        rc = tr.reward_components
        n = len(rc)
        wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight)
        tot = wp + we + wc
        g = lambda k: np.array([float(r[k]) for r in rc])
        comfort = -g("normalized_productivity_regret") * wp / tot
        energy = g("normalized_energy_cost") * we / tot
        carbon = g("normalized_carbon_emission") * wc / tot
        loss = -g("agent_reward")
        diag = pol.experiment_diagnostics() if hasattr(pol, "experiment_diagnostics") else {}

        res = {
            "scenario": scen_name,
            "variant": arm_name,
            "occ_seed": int(occ_seed if occ_seed is not None else 17321),
            "steps": int(n),
            "nz": int(pol.nz),
            "n_ahu": int(pol.na),
            "yaml_sha256": str((extra_meta or {}).get("yaml_sha256", "")),
            "loss": float(loss.mean()),
            "comfort": float(comfort.mean()),
            "energy": float(energy.mean()),
            "carbon": float(carbon.mean()),
            "gas_usd": float(g("natural_gas_energy_cost").sum()),
            "elec_usd": float(g("electricity_energy_cost").sum()),
            "min_occ_margin_k": float(min_occ_margin_k) if min_occ_margin_k < 900 else None,
            "min_zone_temp_k": float(min_zone_temp_k) if min_zone_temp_k < 900 else None,
            "ms_per_step": float(pol_ms_total / max(n, 1)),
            "ms_max": float(pol_ms_max),
            "action_sha256": sha.hexdigest(),
            "gt_occ_checksum": occ_sha.hexdigest()[:12],
            "gt_valid_steps": int(gt_valid_steps),
            "gt_rel_tot": int(gt_rel_tot),
            "gt_rel_tp": int(gt_rel_tp),
            "gt_rel_fp": int(gt_rel_fp),
            "gt_aft_empty": int(gt_aft_empty),
            "gt_aft_tp": int(gt_aft_tp),
            "diagnostics": {k: float(v) for k, v in diag.items()},
            "secs": float(time.time() - t0),
        }
        del tr, env, pol
        gc.collect()
        return res
    except Exception as e:
        import traceback

        return {
            "scenario": scen_name,
            "variant": arm_name,
            "occ_seed": int(occ_seed if occ_seed is not None else 17321),
            "steps": int(steps),
            "yaml_sha256": str((extra_meta or {}).get("yaml_sha256", "")),
            "error": repr(e),
            "tb": traceback.format_exc()[-1000:],
            "secs": float(time.time() - t0),
        }


def station_of(scen):
    return scen.split("/")[1].rsplit("_", 1)[0]


def sign_test_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def load_jsonl(jsonl_path):
    done = {}
    jsonl_path = Path(jsonl_path)
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "error" not in r:
                done[(r["scenario"], r["variant"], int(r.get("occ_seed", 17321)), int(r["steps"]))] = r
    return done


def run_jobs(
    root,
    scen_dirs,
    scen_meta,
    jsonl_path,
    jobs,
    base_variant,
    workers,
    nb_start,
    time_budget_hours=7.5,
):
    jsonl_path = Path(jsonl_path)
    done = load_jsonl(jsonl_path)
    todo = [j for j in jobs if j not in done]
    # Schedule largest buildings first (LPTF) to minimize tail-wave stragglers.
    todo.sort(key=lambda j: -int((scen_meta or {}).get(j[0], {}).get("nz", 0)))
    print(
        f"\\n=== RUN BATCH: cached={len(done)}/{len(jobs)}, todo={len(todo)} (workers={workers}, budget={time_budget_hours:.2f}h) ===",
        flush=True,
    )
    if not todo:
        return done

    budget_sec = float(time_budget_hours) * 3600.0
    t_batch = time.time()
    secs_list = []
    failed = 0
    it = iter(todo)
    in_flight = {}

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        def _submit_next():
            if (time.time() - nb_start) >= budget_sec:
                return False
            try:
                s, v, sd, st = next(it)
            except StopIteration:
                return False
            fut = pool.submit(
                run_episode,
                (root, s, str(scen_dirs[s]), v, st, sd, (scen_meta or {}).get(s, {})),
            )
            in_flight[fut] = (s, v, sd, st)
            return True

        for _ in range(workers):
            if not _submit_next():
                break

        budget_hit = False
        while in_flight:
            done_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fu in done_futs:
                s, v, sd, st = in_flight.pop(fu)
                r = fu.result()
                if "error" in r:
                    failed += 1
                    print(f"  [ERR] {s} sd={sd} {v}: {r['error']}", flush=True)
                    if r.get("tb"):
                        print(r["tb"], flush=True)
                else:
                    with open(jsonl_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(r) + "\\n")
                    done[(s, v, sd, st)] = r
                    secs_list.append(r["secs"])
                    base = done.get((s, base_variant, sd, st))
                    rel = f" ({100*(r['loss']/base['loss']-1):+.2f}%)" if base and v != base_variant else ""
                    left = max(0, len(todo) - len(secs_list) - failed)
                    eta_m = left * float(np.mean(secs_list)) / max(workers, 1) / 60.0
                    print(
                        f"  [{len(secs_list)+failed}/{len(todo)}] {s:26s} sd={sd} {v:26s} "
                        f"loss={r['loss']:.5f}{rel} ({r['ms_per_step']:.2f}ms/st, nz={r['nz']}) | ETA ~{eta_m:.1f}m",
                        flush=True,
                    )
                if (not budget_hit) and len(in_flight) < workers:
                    if (time.time() - nb_start) >= budget_sec:
                        budget_hit = True
                        print("  [TIME GUARD] Approaching time budget; draining in-flight episodes without new submissions.", flush=True)
                    else:
                        _submit_next()

    print(f"Batch finished in {(time.time() - t_batch)/60:.1f}m; failed={failed}", flush=True)
    return done


def summarize_paired(done, pair_keys, variant_names, base_name, steps, tie_rel=1e-4):
    print(f"\\n================ PAIRED REPORT vs {base_name} (negative % = BETTER) ================")
    hdr = (
        f"{'arm':28s} {'n':>2s} {'W/T/L':>7s} {'Score':>8s} {'dScore%':>8s} "
        f"{'95% CI':>17s} {'p_sign':>6s} {'worst%':>7s} {'dComf%':>7s} {'ms/st':>6s} "
        f"{'rmse1':>6s} {'w3_S/L':>11s} {'gtP/R%':>11s} {'SNR':>5s} {'sw':>4s}"
    )
    print(hdr)
    rows = []
    rng = np.random.default_rng(0)

    for v in variant_names:
        keys = [(s, sd) for (s, sd) in pair_keys if (s, base_name, sd, steps) in done and (s, v, sd, steps) in done]
        if not keys:
            continue
        sb = np.array([done[(s, base_name, sd, steps)]["loss"] for (s, sd) in keys], dtype=float)
        sc = np.array([done[(s, v, sd, steps)]["loss"] for (s, sd) in keys], dtype=float)
        rel = (sc - sb) / np.maximum(sb, 1e-12)
        d_score = float(sc.mean() / max(sb.mean(), 1e-12) - 1.0)
        wins = int(np.sum(rel < -tie_rel))
        losses = int(np.sum(rel > tie_rel))
        ties = len(keys) - wins - losses
        boots = rng.choice(rel, size=(10000, len(rel)), replace=True).mean(axis=1)
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
        p_val = sign_test_p(wins, losses)

        dc = float(np.mean([done[(s, v, sd, steps)]["comfort"] - done[(s, base_name, sd, steps)]["comfort"] for (s, sd) in keys]))
        de = float(np.mean([done[(s, v, sd, steps)]["energy"] - done[(s, base_name, sd, steps)]["energy"] for (s, sd) in keys]))
        dk = float(np.mean([done[(s, v, sd, steps)]["carbon"] - done[(s, base_name, sd, steps)]["carbon"] for (s, sd) in keys]))
        ms = float(np.mean([done[(s, v, sd, steps)]["ms_per_step"] for (s, sd) in keys]))

        rmse1 = float(np.mean([done[(s, v, sd, steps)]["diagnostics"].get("p1_rmse1_eff", 0.0) for (s, sd) in keys]))
        w3_s = float(np.mean([done[(s, v, sd, steps)]["diagnostics"].get("p1_bma_w3_small", 0.0) for (s, sd) in keys]))
        w3_l = float(np.mean([done[(s, v, sd, steps)]["diagnostics"].get("p1_bma_w3_large", 0.0) for (s, sd) in keys]))
        snr = float(np.mean([done[(s, v, sd, steps)]["diagnostics"].get("occ_mean_snr_ratio", 0.0) for (s, sd) in keys]))
        sw = float(np.mean([done[(s, v, sd, steps)]["diagnostics"].get("regime_switches", 0.0) for (s, sd) in keys]))

        rel_tot = sum(done[(s, v, sd, steps)]["gt_rel_tot"] for (s, sd) in keys)
        rel_tp = sum(done[(s, v, sd, steps)]["gt_rel_tp"] for (s, sd) in keys)
        aft_empty = sum(done[(s, v, sd, steps)]["gt_aft_empty"] for (s, sd) in keys)
        aft_tp = sum(done[(s, v, sd, steps)]["gt_aft_tp"] for (s, sd) in keys)
        gt_prec = 100.0 * rel_tp / rel_tot if rel_tot > 0 else float("nan")
        gt_rec = 100.0 * aft_tp / aft_empty if aft_empty > 0 else float("nan")

        d_comf_pct = 100.0 * dc / max(sb.mean(), 1e-12)
        d_ener_pct = 100.0 * de / max(sb.mean(), 1e-12)
        d_carb_pct = 100.0 * dk / max(sb.mean(), 1e-12)

        by_st = defaultdict(list)
        for i, (s, _) in enumerate(keys):
            by_st[station_of(s)].append(i)
        st_deltas = {}
        for st, idx in sorted(by_st.items()):
            idx_a = np.array(idx)
            st_deltas[st] = float(sc[idx_a].sum() / max(sb[idx_a].sum(), 1e-12) - 1.0)

        p_str = f"{gt_prec:4.1f}" if not math.isnan(gt_prec) else " n/a"
        r_str = f"{gt_rec:4.1f}" if not math.isnan(gt_rec) else " n/a"
        print(
            f"{v:28s} {len(keys):2d} {wins:2d}/{ties:1d}/{losses:2d} {sc.mean():8.5f} {100*d_score:+8.2f} "
            f"[{100*ci_lo:+6.2f},{100*ci_hi:+6.2f}] {p_val:6.4f} {100*rel.max():+7.2f} "
            f"{d_comf_pct:+7.2f} {ms:6.2f} {rmse1:6.3f} {w3_s:4.2f}/{w3_l:4.2f} "
            f"{p_str}/{r_str} {snr:5.2f} {sw:4.1f}"
        )
        rows.append(
            {
                "variant": v,
                "n": len(keys),
                "W": wins,
                "T": ties,
                "L": losses,
                "base_score": float(sb.mean()),
                "score": float(sc.mean()),
                "d_score_pct": 100.0 * d_score,
                "mean_rel_pct": 100.0 * float(rel.mean()),
                "ci_lo_pct": 100.0 * float(ci_lo),
                "ci_hi_pct": 100.0 * float(ci_hi),
                "p_sign": float(p_val),
                "worst_pct": 100.0 * float(rel.max()),
                "d_comfort_pct": d_comf_pct,
                "d_energy_pct": d_ener_pct,
                "d_carbon_pct": d_carb_pct,
                "ms_per_step": ms,
                "p1_rmse1_eff": rmse1,
                "p1_bma_w3_small": w3_s,
                "p1_bma_w3_large": w3_l,
                "gt_precision_pct": gt_prec,
                "gt_aft_recall_pct": gt_rec,
                "occ_mean_snr_ratio": snr,
                "regime_switches": sw,
                "station_deltas_pct": {k: 100.0 * val for k, val in st_deltas.items()},
            }
        )
    return rows


def export_results(out_dir, prefix, done, rows, base_name, caption, label):
    out_dir = Path(out_dir)
    # 1. Episode-level CSV
    ep_rows = []
    for r in done.values():
        d = r.get("diagnostics", {})
        ep_rows.append(
            {
                "scenario": r["scenario"],
                "variant": r["variant"],
                "occ_seed": r["occ_seed"],
                "steps": r["steps"],
                "nz": r["nz"],
                "n_ahu": r["n_ahu"],
                "yaml_sha256": r.get("yaml_sha256", ""),
                "loss": r["loss"],
                "comfort": r["comfort"],
                "energy": r["energy"],
                "carbon": r["carbon"],
                "ms_per_step": r["ms_per_step"],
                "min_occ_margin_k": r.get("min_occ_margin_k"),
                "action_sha256": r.get("action_sha256", ""),
                "p1_rmse1_eff": d.get("p1_rmse1_eff", 0.0),
                "p1_bma_w3_small": d.get("p1_bma_w3_small", 0.0),
                "p1_bma_w3_large": d.get("p1_bma_w3_large", 0.0),
                "occ_mean_snr_ratio": d.get("occ_mean_snr_ratio", 0.0),
                "regime_switches": d.get("regime_switches", 0.0),
                "gt_rel_tot": r.get("gt_rel_tot", 0),
                "gt_rel_tp": r.get("gt_rel_tp", 0),
                "gt_aft_empty": r.get("gt_aft_empty", 0),
                "gt_aft_tp": r.get("gt_aft_tp", 0),
            }
        )
    ep_df = pd.DataFrame(ep_rows)
    ep_csv = out_dir / f"{prefix}_episodes.csv"
    ep_df.to_csv(ep_csv, index=False)

    # 2. Summary CSV + JSON
    sum_df = pd.DataFrame([{k: v for k, v in r.items() if k != "station_deltas_pct"} for r in rows])
    sum_csv = out_dir / f"{prefix}_summary.csv"
    sum_df.to_csv(sum_csv, index=False)

    def _json_clean(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: _json_clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_json_clean(v) for v in obj]
        return obj

    sum_json = out_dir / f"{prefix}_summary.json"
    sum_json.write_text(json.dumps(_json_clean(rows), indent=2), encoding="utf-8")

    # 3. LaTeX table
    lines = [
        r"\\begin{table}[t]",
        r"\\centering",
        f"\\\\caption{{{caption}}}",
        f"\\\\label{{{label}}}",
        r"\\resizebox{\\columnwidth}{!}{%",
        r"\\begin{tabular}{lrrrrrrr}",
        r"\\toprule",
        r"Arm & Score $\\downarrow$ & $\\Delta$Score (\\%) & 95\\% CI (\\%) & W/T/L & $p_{\\text{sign}}$ & $\\Delta$Comf (\\%) & ms/step \\\\",
        r"\\midrule",
    ]
    for r in rows:
        v_tex = r["variant"].replace("_", r"\\_")
        if r["variant"] == base_name:
            d_str, ci_str = "---", "---"
        else:
            d_str = f"{r['d_score_pct']:+.2f}\\\\%"
            ci_str = f"[{r['ci_lo_pct']:+.2f}, {r['ci_hi_pct']:+.2f}]\\\\%"
        wtl = f"{r['W']}/{r['T']}/{r['L']}"
        lines.append(
            f"\\\\texttt{{{v_tex}}} & {r['score']:.5f} & {d_str} & {ci_str} & "
            f"{wtl} & {r['p_sign']:.4f} & {r['d_comfort_pct']:+.2f}\\\\% & {r['ms_per_step']:.2f} \\\\\\\\"
        )
    lines.extend([r"\\bottomrule", r"\\end{tabular}%", r"}", r"\\end{table}"])
    tex_path = out_dir / f"{prefix}_table.tex"
    tex_path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    print(f"Exported: {ep_csv.name}, {sum_csv.name}, {sum_json.name}, {tex_path.name}", flush=True)
'''


def make_code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip("\n").splitlines()],
    }


def make_md_cell(md: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in md.rstrip("\n").splitlines()],
    }


def make_notebook(cells: list) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def bootstrap_cell(out_subdir: str) -> str:
    return f'''# ===================== CELL 1: BOOTSTRAP & ENVIRONMENT =====================
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

NB_START = time.time()
ORIG_CWD = os.getcwd()
IS_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None
SMOKE = os.environ.get("PHASE_A_SMOKE", os.environ.get("NB_SMOKE", "0")) == "1"
TIME_BUDGET_HOURS = float(os.environ.get("PHASE_A_BUDGET_H", "7.5"))
STEPS = 200 if SMOKE else 8640
WORKERS = 1 if SMOKE else min(4, os.cpu_count() or 2)

OUT_DIR = Path(os.environ.get("NB_OUT", "/kaggle/working/{out_subdir}")).resolve()
SRC_DIR = OUT_DIR / "src"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR.mkdir(parents=True, exist_ok=True)

_CANDIDATE_ROOTS = [
    os.environ.get("SB_ROOT"),
    "/kaggle/input/competitions/neurips-2026-smart-buildings",
    "/kaggle/input/neurips-2026-smart-buildings",
]
ROOT = next((str(Path(p).resolve()) for p in _CANDIDATE_ROOTS if p and (Path(p) / "smart_buildings").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError("Cannot find smart_buildings directory. Attach competition 'neurips-2026-smart-buildings'.")
DATA_ROOT = Path(ROOT)
for _p in (str(SRC_DIR), str(DATA_ROOT), str(DATA_ROOT / "kaggle_evaluation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(SRC_DIR), str(DATA_ROOT), str(DATA_ROOT / "kaggle_evaluation")]
    + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
)

print(f"ROOT={{ROOT}} | SMOKE={{SMOKE}} | STEPS={{STEPS}} | WORKERS={{WORKERS}} | BUDGET={{TIME_BUDGET_HOURS}}h")
print(f"OUT_DIR={{OUT_DIR}}")
'''


def embed_cell(include_harness: bool = True) -> str:
    parts = [
        "# ===================== CELL 2: EMBED CANONICAL MODULES =====================",
        f"NMINDUI_SRC = {repr(NMINDUI_SRC)}",
        f"PILLARS_SRC = {repr(PILLARS_SRC)}",
        f"REGIME_SRC = {repr(REGIME_SRC)}",
        '(SRC_DIR / "nmindui_base.py").write_text(NMINDUI_SRC, encoding="utf-8")',
        '(SRC_DIR / "pillars_policy.py").write_text(PILLARS_SRC, encoding="utf-8")',
        '(SRC_DIR / "regime_hbd.py").write_text(REGIME_SRC, encoding="utf-8")',
    ]
    if include_harness:
        parts.extend(
            [
                f"HARNESS_SRC = {repr(PHASE_A_HARNESS_SRC)}",
                '(SRC_DIR / "phase_a_harness.py").write_text(HARNESS_SRC, encoding="utf-8")',
                "import phase_a_harness as H",
                'print("Embedded nmindui_base, pillars_policy, regime_hbd, phase_a_harness into", SRC_DIR)',
            ]
        )
    else:
        parts.append('print("Embedded nmindui_base, pillars_policy, regime_hbd into", SRC_DIR)')
    return "\n".join(parts)


def build_nb5a() -> dict:
    md = (
        "# NB5a: Phase A — NB4-6 Observer & Ridge Ablation (66 Episodes)\n\n"
        "- Scenarios: `NB4-6` (5 shipped scenarios + `building_train_1/minneapolis_1`, 30 days = 8,640 steps)\n"
        "- Arms (11): `01_nmindui_orig`, `02_alifeofavibecoder`, `03_bma_v1_old`, `04_bma_v2_fixed`, "
        "`05_m3_raw_v2`, `06_m3_adapt_v2`, `07_static_50_50`, `08_static_scaleprior`, "
        "`09_hard_size_switch`, `10_bma_v2_ridge_0003`, `11_bma_v2_ridge_0030`"
    )
    c3 = '''# ===================== CELL 3: SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META = H.build_nb4_6_scenarios(ROOT, OUT_DIR, include_minneapolis=(not SMOKE))
if SMOKE:
    SCENARIOS = SCENARIOS[:2]

ARMS = [
    "01_nmindui_orig",
    "02_alifeofavibecoder",
    "03_bma_v1_old",
    "04_bma_v2_fixed",
    "05_m3_raw_v2",
    "06_m3_adapt_v2",
    "07_static_50_50",
    "08_static_scaleprior",
    "09_hard_size_switch",
    "10_bma_v2_ridge_0003",
    "11_bma_v2_ridge_0030",
]
BASE_ARM = "01_nmindui_orig"
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"Scenarios ({len(SCENARIOS)}): {SCENARIOS}")
print(f"Total jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb5a_episodes.jsonl"
DONE = H.run_jobs(
    ROOT,
    SCEN_DIRS,
    SCEN_META,
    JSONL_PATH,
    JOBS,
    base_variant=BASE_ARM,
    workers=WORKERS,
    nb_start=NB_START,
    time_budget_hours=TIME_BUDGET_HOURS,
)
PAIR_KEYS = [(s, OCC_SEED) for s in SCENARIOS]
ROWS = H.summarize_paired(DONE, PAIR_KEYS, ARMS, BASE_ARM, STEPS)
H.export_results(
    OUT_DIR,
    "nb5a_phase_a",
    DONE,
    ROWS,
    BASE_ARM,
    caption="Phase A Ablation across NB4-6 (30-day closed-loop).",
    label="tab:nb5a_ablation",
)
'''
    return make_notebook([make_md_cell(md), make_code_cell(bootstrap_cell("nb5a_out")), make_code_cell(embed_cell(True)), make_code_cell(c3), make_code_cell(c4)])


def build_nb5b() -> dict:
    md = (
        "# NB5b: Phase A — Pillar 1 <-> Pillar 2 Coupling & Multi-Seed Verification (60 Episodes)\n\n"
        "- Shipped (3 scenarios x 3 seeds x 6 arms = 54 eps): `building_train_1/fairbanks_1`, "
        "`building_train_4/denver_2`, `building_train_8/singapore_7` x seeds `(17321, 2026, 99991)`\n"
        "- Unseen OOD (1 building >= 700, `minneapolis_1` x 3 seeds x 2 arms = 6 eps): `04_coupled_bma_bma`, `05_decoupled_bma_m2`"
    )
    c3 = '''# ===================== CELL 3: SCENARIOS & ARMS =====================
SHIPPED_3 = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_8/singapore_7",
]
if SMOKE:
    SHIPPED_3 = SHIPPED_3[:2]

SCEN_DIRS = {}
SCEN_META = {}
for s in SHIPPED_3:
    SCEN_DIRS[s] = H.resolve_shipped_scenario_dir(ROOT, s)
    b = s.split("/")[0]
    byaml = Path(ROOT) / "smart_buildings" / "buildings" / f"{b}.yaml"
    SCEN_META[s] = {"yaml_sha256": __import__("hashlib").sha256(byaml.read_bytes()).hexdigest()[:12] if byaml.exists() else "shipped"}

SEEDS = [17321, 2026, 99991] if not SMOKE else [17321]
ARMS_6 = [
    "01_coupled_m2_m2",
    "02_coupled_m3_m3",
    "03_bma_to_m3",
    "04_coupled_bma_bma",
    "05_decoupled_bma_m2",
    "06_regime_fast_m2",
]
JOBS = [(s, arm, sd, STEPS) for s in SHIPPED_3 for sd in SEEDS for arm in ARMS_6]

OOD_SINGLE_SCEN = None
if not SMOKE:
    OOD_SINGLE_SCEN, ood_dir, ood_meta = H.build_ood_single_scenario(ROOT, OUT_DIR, start_seed=600, weather="minneapolis_1")
    SCEN_DIRS[OOD_SINGLE_SCEN] = ood_dir
    SCEN_META[OOD_SINGLE_SCEN] = ood_meta
    for sd in SEEDS:
        for arm in ("04_coupled_bma_bma", "05_decoupled_bma_m2"):
            JOBS.append((OOD_SINGLE_SCEN, arm, sd, STEPS))
    print(f"Added OOD single scenario: {OOD_SINGLE_SCEN} ({ood_meta})")

print(f"Total jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb5b_episodes.jsonl"
BASE_ARM = "01_coupled_m2_m2"
DONE = H.run_jobs(
    ROOT,
    SCEN_DIRS,
    SCEN_META,
    JSONL_PATH,
    JOBS,
    base_variant=BASE_ARM,
    workers=WORKERS,
    nb_start=NB_START,
    time_budget_hours=TIME_BUDGET_HOURS,
)
PAIR_KEYS_SHIPPED = [(s, sd) for s in SHIPPED_3 for sd in SEEDS]
ROWS = H.summarize_paired(DONE, PAIR_KEYS_SHIPPED, ARMS_6, BASE_ARM, STEPS)
if OOD_SINGLE_SCEN is not None:
    PAIR_KEYS_OOD = [(OOD_SINGLE_SCEN, sd) for sd in SEEDS]
    ROWS_OOD = H.summarize_paired(DONE, PAIR_KEYS_OOD, ["04_coupled_bma_bma", "05_decoupled_bma_m2"], "04_coupled_bma_bma", STEPS)
    H.export_results(
        OUT_DIR,
        "nb5b_ood_coupling",
        DONE,
        ROWS_OOD,
        "04_coupled_bma_bma",
        caption="NB5b OOD Coupling Check on Unseen Building.",
        label="tab:nb5b_ood_coupling",
    )
H.export_results(
    OUT_DIR,
    "nb5b_phase_a",
    DONE,
    ROWS,
    BASE_ARM,
    caption="Phase A Pillar 1-Pillar 2 Coupling Verification (3 Shipped Scenarios x 3 Seeds).",
    label="tab:nb5b_coupling",
)
'''
    return make_notebook([make_md_cell(md), make_code_cell(bootstrap_cell("nb5b_out")), make_code_cell(embed_cell(True)), make_code_cell(c3), make_code_cell(c4)])


def build_nb6(arm_pair_name: str, md: str, out_subdir: str, prefix: str, arms: list, base_arm: str, cold_floor_extra: bool = False) -> dict:
    extra_block = ""
    if cold_floor_extra:
        extra_block = '''
COLD_CLIMATES = {"fairbanks_1", "minneapolis_1", "denver_2"}
COLD_SCENARIOS = [s for s in SCENARIOS if s.split("/")[1] in COLD_CLIMATES]
if not SMOKE:
    for s in COLD_SCENARIOS:
        JOBS.append((s, "07_bma_v2_floor277", OCC_SEED, STEPS))
'''
    extra_report = ""
    if cold_floor_extra:
        extra_report = f'''
if not SMOKE and COLD_SCENARIOS:
    COLD_KEYS = [(s, OCC_SEED) for s in COLD_SCENARIOS]
    print("\\n--- Cold OOD-12 Subset Check (07_bma_v2_floor277 vs {base_arm}) ---")
    ROWS_COLD = H.summarize_paired(DONE, COLD_KEYS, ARMS + ["07_bma_v2_floor277"], BASE_ARM, STEPS)
    H.export_results(
        OUT_DIR,
        "{prefix}_cold_floor277",
        DONE,
        ROWS_COLD,
        BASE_ARM,
        caption="Phase A Cold OOD-12 Floor 277K Rule-Compliance Subset.",
        label="tab:{prefix}_cold_floor277",
    )
'''
    c3 = f'''# ===================== CELL 3: OOD-12 REGISTRY & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META, OOD12_MANIFEST = H.build_ood12_scenarios(ROOT, OUT_DIR)
if SMOKE:
    SCENARIOS = SCENARIOS[:2]

ARMS = {repr(arms)}
BASE_ARM = {repr(base_arm)}
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
{extra_block}
print(f"OOD-12 Scenarios ({{len(SCENARIOS)}}): {{SCENARIOS}}")
print(f"Total jobs: {{len(JOBS)}}")
'''
    c4 = f'''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "{prefix}_episodes.jsonl"
DONE = H.run_jobs(
    ROOT,
    SCEN_DIRS,
    SCEN_META,
    JSONL_PATH,
    JOBS,
    base_variant=BASE_ARM,
    workers=WORKERS,
    nb_start=NB_START,
    time_budget_hours=TIME_BUDGET_HOURS,
)
PAIR_KEYS = [(s, OCC_SEED) for s in SCENARIOS]
ROWS = H.summarize_paired(DONE, PAIR_KEYS, ARMS, BASE_ARM, STEPS)
{extra_report}
H.export_results(
    OUT_DIR,
    "{prefix}",
    DONE,
    ROWS,
    BASE_ARM,
    caption="Phase A OOD-12 Evaluation ({arm_pair_name}).",
    label="tab:{prefix}",
)
'''
    return make_notebook([make_md_cell(md), make_code_cell(bootstrap_cell(out_subdir)), make_code_cell(embed_cell(True)), make_code_cell(c3), make_code_cell(c4)])


def build_sub_bma_v2() -> dict:
    md = (
        "# Submission: Phase A `bma_v2_fixed` (`ScaleAdaptive2StatePolicy`)\n\n"
        "Pure Kaggle competition submission serving `SafePolicyWrapper` / `SafeSubmissionMixin` + "
        "`ScaleAdaptive2StatePolicy(observer_mode='bma_2state', legacy_v1=False, occ_enabled=True, occ_innov_source='m2')`."
    )
    c3 = '''# ===================== CELL 3: PRE-SUBMIT SMOKE SANITY CHECK =====================
SUB_KWARGS = {
    "observer_mode": "bma_2state",
    "legacy_v1": False,
    "occ_enabled": True,
    "occ_innov_source": "m2",
}

if not IS_RERUN:
    import gc
    from smart_buildings import evaluate as ev
    from pillars_policy import ScaleAdaptive2StatePolicy, SafePolicyWrapper

    os.chdir(ROOT)
    smoke_scen = Path(ROOT) / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"
    env = ev.load_hybrid_environment(smoke_scen / "config.gin")
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, smoke_scen)
    pol = SafePolicyWrapper(ScaleAdaptive2StatePolicy(meta, env.action_spec(), **SUB_KWARGS))
    tr.reset()
    obs = tr.last_obs
    for step_i in range(5):
        raw_act = pol.get_action(obs)
        act = ev.validate_action(raw_act, env.action_spec())
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break
    print(f"[SMOKE OK] 5 steps completed cleanly | guarded_steps={pol.guarded_steps}")
    del tr, env, pol
    gc.collect()
'''
    c4 = '''# ===================== CELL 4: KAGGLE INFERENCE SERVER =====================
os.chdir(ORIG_CWD)
print(f"[INFER] Starting SmartBuildingsInferenceServer with {SUB_KWARGS}", flush=True)

from kaggle_evaluation import smart_buildings_inference_server
from pillars_policy import SafeSubmissionMixin, ScaleAdaptive2StatePolicy


class SubmissionPolicy(SafeSubmissionMixin, ScaleAdaptive2StatePolicy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, **SUB_KWARGS)


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT)
)
'''
    return make_notebook([make_md_cell(md), make_code_cell(bootstrap_cell("sub_bma_v2_out")), make_code_cell(embed_cell(False)), make_code_cell(c3), make_code_cell(c4)])


SPECS = [
    (
        "nb5a_phase_a_ablation_nb4_6.ipynb",
        "nb5a_phase_a",
        "dathoang2006/sb-nb5a-phase-a-ablation-nb4-6",
        "sb-nb5a-phase-a-ablation-nb4-6",
        build_nb5a(),
    ),
    (
        "nb5b_phase_a_coupling_p2.ipynb",
        "nb5b_phase_a",
        "dathoang2006/sb-nb5b-phase-a-coupling-p2",
        "sb-nb5b-phase-a-coupling-p2",
        build_nb5b(),
    ),
    (
        "nb6a_phase_a_ood12_base_noise.ipynb",
        "nb6a_phase_a",
        "dathoang2006/sb-nb6a-phase-a-ood12-base-noise",
        "sb-nb6a-phase-a-ood12-base-noise",
        build_nb6(
            "Baseline vs A0 Null",
            "# NB6a: Phase A — OOD-12 Baseline vs A0 Perturbation Null Control (24 Episodes)\n\n"
            "- Scenarios: Deterministic `OOD-12` (12 unseen buildings x 30 days)\n"
            "- Arms (2): `01_nmindui_orig`, `02_a0_null_001pa` (+0.01 Pa discrete switching noise floor)",
            "nb6a_out",
            "nb6a_phase_a",
            ["01_nmindui_orig", "02_a0_null_001pa"],
            "01_nmindui_orig",
            cold_floor_extra=False,
        ),
    ),
    (
        "nb6b_phase_a_ood12_bma_vs_regime.ipynb",
        "nb6b_phase_a",
        "dathoang2006/sb-nb6b-phase-a-ood12-bma-vs-regime",
        "sb-nb6b-phase-a-ood12-bma-vs-regime",
        build_nb6(
            "BMA v2 Fixed vs RegimeHBD",
            "# NB6b: Phase A — OOD-12 `bma_v2_fixed` vs `alifeofavibecoder` (24 Episodes)\n\n"
            "- Scenarios: Deterministic `OOD-12` (12 unseen buildings x 30 days)\n"
            "- Arms (2): `03_bma_v2_fixed`, `04_alifeofavibecoder`",
            "nb6b_out",
            "nb6b_phase_a",
            ["03_bma_v2_fixed", "04_alifeofavibecoder"],
            "03_bma_v2_fixed",
            cold_floor_extra=False,
        ),
    ),
    (
        "nb6c_phase_a_ood12_combo_controls.ipynb",
        "nb6c_phase_a",
        "dathoang2006/sb-nb6c-phase-a-ood12-combo-controls",
        "sb-nb6c-phase-a-ood12-combo-controls",
        build_nb6(
            "Regime+BMA vs Static Scale Prior",
            "# NB6c: Phase A — OOD-12 Combo & Static Scale Prior Control (24 Episodes)\n\n"
            "- Scenarios: Deterministic `OOD-12` (12 unseen buildings x 30 days)\n"
            "- Arms (2 x 12 = 24 eps): `05_regime_plus_bma_v2_m2slow`, `06_static_scaleprior`",
            "nb6c_out",
            "nb6c_phase_a",
            ["05_regime_plus_bma_v2_m2slow", "06_static_scaleprior"],
            "06_static_scaleprior",
            cold_floor_extra=False,
        ),
    ),
    (
        "nb6d_phase_a_ood12_static50_floor277.ipynb",
        "nb6d_phase_a",
        "dathoang2006/sb-nb6d-phase-a-ood12-static50-floor277",
        "sb-nb6d-phase-a-ood12-static50-floor277",
        build_nb6(
            "Static 50/50 Control + Cold Floor 277K",
            "# NB6d: Phase A — OOD-12 Static 50/50 Control & Cold Floor 277K (18 Episodes)\n\n"
            "- Scenarios: Deterministic `OOD-12` (12 unseen buildings x 30 days)\n"
            "- Full OOD-12 arm (12 eps): `07_static_50_50`\n"
            "- Cold OOD-12 subset (`fairbanks_1`, `minneapolis_1`, `denver_2`, 6 eps): `07_bma_v2_floor277`",
            "nb6d_out",
            "nb6d_phase_a",
            ["07_static_50_50"],
            "07_static_50_50",
            cold_floor_extra=True,
        ),
    ),
    (
        "nb_sub_bma_v2_fixed.ipynb",
        "sub_bma_v2",
        "dathoang2006/sb-sub-bma-v2-fixed",
        "sb-sub-bma-v2-fixed",
        build_sub_bma_v2(),
    ),
]


def main():
    for nb_name, push_subdir, kernel_id, title, nb_obj in SPECS:
        nb_path = NB_DIR / nb_name
        nb_text = json.dumps(nb_obj, indent=1, ensure_ascii=False) + "\n"
        nb_path.write_text(nb_text, encoding="utf-8")

        kdir = PUSH_DIR / push_subdir
        kdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(nb_path, kdir / nb_name)

        meta = {
            "id": kernel_id,
            "title": title,
            "code_file": nb_name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_tpu": "false",
            "enable_internet": "false",
            "dataset_sources": [],
            "competition_sources": ["neurips-2026-smart-buildings"],
            "kernel_sources": [],
            "model_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Generated {nb_path.name} and {kdir.relative_to(ROOT_DIR)}/kernel-metadata.json")


if __name__ == "__main__":
    main()
