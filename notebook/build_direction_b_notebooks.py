"""Generator script for Direction B Kaggle notebooks and kernel-metadata.json files.

Reads canonical source files verbatim from disk:
- common/nmindui_base.py
- common/pillars_policy.py
- common/regime_hbd.py
- common/direction_b_policy.py

Generates 4 self-contained Direction B experiment notebooks in:
- notebook/<name>.ipynb
- notebook/kaggle_push/<push_dir>/<name>.ipynb + kernel-metadata.json

DOES NOT touch any Phase A notebooks or push directories.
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
DIRB_SRC = (COMMON_DIR / "direction_b_policy.py").read_text(encoding="utf-8")


DIRB_HARNESS_SRC = '''"""Shared Direction B experiment harness, scenario builders (NB4-6, building_0502, OOD-12),
policy factory, episode runner, timeout-safe job drain, paired stats, and Wave 0 probes.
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

# Exact same OOD-12 registry constants as Phase A nb6a/nb6b for 1:1 cross-kernel pairing.
OOD12_CLIMATES = [
    "fairbanks_1",
    "minneapolis_1",
    "denver_2",
    "atlanta_2",
    "phoenix_5",
    "singapore_7",
] * 2

STRESS6_CLIMATES = [
    "fairbanks_1",
    "minneapolis_1",
    "denver_2",
    "atlanta_2",
    "phoenix_5",
    "singapore_7",
]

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
    """Canonical Direction B policy factory. Always enables occupancy and wraps with SafePolicyWrapper."""
    from direction_b_policy import DirectionBPolicy
    from pillars_policy import SafePolicyWrapper, ScaleAdaptive2StatePolicy

    name = str(arm_name)
    c0_override = float(os.environ.get("DIRB_C0_COMF", "3514.0"))
    use_lag_in_combo = os.environ.get("DIRB_COMBO_LAG", "0") == "1"

    base_kw = dict(
        observer_mode="bma_2state",
        occ_enabled=True,
        occ_innov_source="m2_slow",
        legacy_v1=False,
        c0_comf_w_per_k=c0_override,
    )

    if name == "01_nmindui_orig":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="m2_only", occ_enabled=True, occ_innov_source="m2", legacy_v1=False
        )
    elif name == "04_alifeofavibecoder":
        RegimeDiag = _load_regime_diag_class()
        inner = RegimeDiag(meta, action_spec)
    elif name == "02_bma_v2_fixed":
        inner = ScaleAdaptive2StatePolicy(
            meta, action_spec, observer_mode="bma_2state", occ_enabled=True, occ_innov_source="m2", legacy_v1=False
        )
    elif name == "02_phase_a_l1fix":
        inner = DirectionBPolicy(meta, action_spec, l1_joseph_enabled=True, **base_kw)
    elif name == "03_plus_l3a_v2_t1":
        inner = DirectionBPolicy(
            meta, action_spec, l1_joseph_enabled=True, late_start_v2_enabled=True, standby_floor_k=None, **base_kw
        )
    elif name == "04_plus_l3a_v2_t2_277":
        inner = DirectionBPolicy(
            meta, action_spec, l1_joseph_enabled=True, late_start_v2_enabled=True, standby_floor_k=277.15, **base_kw
        )
    elif name == "05_plus_l1b_aci":
        inner = DirectionBPolicy(
            meta, action_spec, l1_joseph_enabled=True, aci_margin_enabled=True, **base_kw
        )
    elif name == "06_plus_l1a_lag":
        inner = DirectionBPolicy(
            meta, action_spec, l1_joseph_enabled=True, lag_heat_enabled=True, **base_kw
        )
    elif name == "07_plus_l2ab_5k":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            **base_kw,
        )
    elif name == "08_plus_hygiene_h1h2":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            **base_kw,
        )
    elif name == "09_plus_h3_nightflush":
        inner = DirectionBPolicy(
            meta, action_spec, l1_joseph_enabled=True, night_flush_enabled=True, **base_kw
        )
    elif name in ("10_dirb_core_combo", "10_dirb_core_t1", "10_dirb_core_5k"):
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=use_lag_in_combo,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            **base_kw,
        )
    elif name == "11_dirb_full_t1":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=use_lag_in_combo,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **base_kw,
        )
    elif name == "12_dirb_full_t2_277":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=use_lag_in_combo,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=277.15,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **base_kw,
        )
    elif name == "13_dirb_core_7k":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=use_lag_in_combo,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=7.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            **base_kw,
        )
    elif name == "14_dirb_core_clean":
        # Pure ML/Control Core (ALL Wave 1 passing modules, 0 L3a, 0 L1a, 0 CMA-ES)
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=False,
            standby_floor_k=None,
            **base_kw,
        )
    elif name == "15_dirb_full_clean":
        # Full Clean Stack (Core + passing Attributed Physics Hygiene H1/H2/H3, 0 L3a, 0 CMA-ES)
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=False,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **base_kw,
        )
    elif name == "16_dirb_l3a_v3_c10k":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **{**base_kw, "c0_comf_w_per_k": 10000.0},
        )
    elif name == "17_dirb_l3a_v3_c18k":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **{**base_kw, "c0_comf_w_per_k": 18000.0},
        )
    elif name == "18_dirb_l3a_v3_c30k":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **{**base_kw, "c0_comf_w_per_k": 30000.0},
        )
    elif name == "19_dirb_full_clean_277":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=False,
            standby_floor_k=277.15,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **base_kw,
        )
    elif name == "20_l3a_v3_fix_c30k":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **{**base_kw, "c0_comf_w_per_k": 30000.0},
        )
    elif name == "21_l3a_v3_fix_c45k":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **{**base_kw, "c0_comf_w_per_k": 45000.0},
        )
    elif name == "22_plus_occ_hp080":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            occ_slow_disturbance_rate=0.80,
            late_start_v2_enabled=False,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **base_kw,
        )
    elif name == "23_plus_aci_a007":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            aci_alpha=0.07,
            aci_use_bma_floor=False,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=False,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **base_kw,
        )
    elif name == "24_plus_oar_water":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            late_start_v2_enabled=False,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            hot_water_oar_enabled=True,
            **base_kw,
        )
    elif name in ("25_dirb_v3_combo", "27_v4_cool15", "28_v4_oar", "29_v4_hp090",
                  "30_v4_c20k", "31_v4_combo"):
        combo = name == "31_v4_combo"
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            occ_slow_disturbance_rate=0.90 if name == "29_v4_hp090" or combo else 0.80,
            cooling_trim_steps=3 if name == "27_v4_cool15" or combo else 0,
            hot_water_oar_enabled=name == "28_v4_oar" or combo,
            late_start_v2_enabled=True,
            standby_floor_k=None,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **{**base_kw, "c0_comf_w_per_k": 20000.0 if name == "30_v4_c20k" else 30000.0},
        )
    elif name == "26_dirb_v3_combo_277":
        inner = DirectionBPolicy(
            meta,
            action_spec,
            l1_joseph_enabled=True,
            lag_heat_enabled=False,
            aci_margin_enabled=True,
            binomial_holiday_enabled=True,
            occ_release_cold_k=5.0,
            occ_slow_disturbance_rate=0.80,
            late_start_v2_enabled=True,
            standby_floor_k=277.15,
            electric_weight_override=2.20,
            evening_trim_enabled=True,
            night_flush_enabled=True,
            **{**base_kw, "c0_comf_w_per_k": 30000.0},
        )
    else:
        raise ValueError(f"Unknown Direction B arm: {arm_name}")
    return SafePolicyWrapper(inner)


def resolve_shipped_scenario_dir(root, scen_name):
    b, w = scen_name.split("/")
    for sub in ("training_scenarios", "evaluation_scenarios"):
        d = Path(root) / "smart_buildings" / sub / b / w
        if (d / "config.gin").exists():
            return d
    raise FileNotFoundError(f"Scenario not found: {scen_name} under {root}")


def generate_part_scenario(root, out_dir, building_name, weather_name):
    """Generate a scenario from an existing building YAML and weather name."""
    out_dir = Path(out_dir)
    bld_yaml = Path(root) / "smart_buildings" / "buildings" / f"{building_name}.yaml"
    if not bld_yaml.exists():
        raise FileNotFoundError(f"Building YAML not found: {bld_yaml}")
    cwd_bak = os.getcwd()
    try:
        os.chdir(root)
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        gen_out = out_dir / "gen_scenarios"
        gen_out.mkdir(parents=True, exist_ok=True)
        cfg = load_scenario_from_parts(str(bld_yaml), weather_name, output_base_dir=str(gen_out))
        r = generate_scenario_from_config(cfg)
        sdir = Path(r["output_dir"]).resolve()
        if not (sdir / "config.gin").exists():
            raise RuntimeError(f"Failed generating {building_name}/{weather_name}")
        sha = hashlib.sha256(bld_yaml.read_bytes()).hexdigest()[:12]
        return sdir, {"yaml_sha256": sha}
    finally:
        os.chdir(cwd_bak)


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
        wx_yaml = Path(root) / "smart_buildings" / "weather" / "minneapolis_1.yaml"
        if wx_yaml.exists():
            sdir, sm = generate_part_scenario(root, out_dir, "building_train_1", "minneapolis_1")
            s = "building_train_1/minneapolis_1"
            scen_dirs[s] = sdir
            scen_meta[s] = sm
            scenarios.append(s)
    return scenarios, scen_dirs, scen_meta


def build_generated_seed_scenario(root, out_dir, seed=502, weather="fairbanks_1"):
    """Deterministically generate unseen building_<seed:04d>/<weather> (e.g. building_0502/fairbanks_1)."""
    out_dir = Path(out_dir)
    gen_bld_dir = out_dir / "gen_buildings"
    gen_scen_dir = out_dir / "gen_seed_scenarios"
    gen_bld_dir.mkdir(parents=True, exist_ok=True)
    gen_scen_dir.mkdir(parents=True, exist_ok=True)
    cwd_bak = os.getcwd()
    try:
        os.chdir(root)
        from smart_buildings.run_floor_generator import main as gen_floor_main
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        bld_yaml = gen_bld_dir / f"building_{int(seed):04d}.yaml"
        if not bld_yaml.exists():
            gen_floor_main(["--seeds", str(int(seed)), "--no-pdf", "--output-dir", str(gen_bld_dir)])
        if not bld_yaml.exists():
            raise RuntimeError(f"Floor generator did not create {bld_yaml}")
        cfg = load_scenario_from_parts(str(bld_yaml), weather, output_base_dir=str(gen_scen_dir))
        r = generate_scenario_from_config(cfg)
        sdir = Path(r["output_dir"]).resolve()
        if not (sdir / "config.gin").exists():
            raise RuntimeError(f"Generated scenario missing config.gin: {sdir}")
        sha = hashlib.sha256(bld_yaml.read_bytes()).hexdigest()[:12]
        ev = _get_ev(root)
        env = ev.load_hybrid_environment(sdir / "config.gin")
        meta = ev.create_building_meta_data(env, sdir)
        nz = int(len(meta["zone_action_indices"]))
        ahus = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        na = int(len(ahus))
        del env
        gc.collect()
        scen_name = f"building_{int(seed):04d}/{weather}"
        return scen_name, sdir, {"nz": nz, "n_ahu": na, "yaml_sha256": sha, "seed": int(seed)}
    finally:
        os.chdir(cwd_bak)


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
    """Deterministic OOD-12 unseen building registry IDENTICAL to Phase A nb6a/nb6b."""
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


def build_stress6_scenarios(
    root,
    out_dir,
    seed_start=801,
    seed_end=860,
    small_max=26,
    large_min=65,
    large_max=88,
):
    """Deterministic Stress-6 extreme-scale unseen building registry (seeds 801..859, disjoint from OOD-12 701..724).

    Collects 3 compact buildings (8 <= nz <= small_max) and 3 large buildings (large_min <= nz <= large_max),
    interleaved across all 6 climates for balanced runtime and cold/hot x small/large coverage.
    Falls back deterministically to the most extreme valid buildings (8 <= nz <= large_max) if a bucket has < 3.
    Identical across nb10a_p1 and nb10a_p2 for exact 1:1 cross-kernel pairing.
    """
    out_dir = Path(out_dir)
    gen_bld_dir = out_dir / "gen_stress6_buildings"
    gen_scen_dir = out_dir / "gen_stress6_scenarios"
    probe_dir = out_dir / "_probe_stress6"
    gen_bld_dir.mkdir(parents=True, exist_ok=True)
    gen_scen_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "stress6_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(manifest) == 6 and all((Path(item["scen_dir"]) / "config.gin").exists() for item in manifest):
            scenarios = [item["scenario"] for item in manifest]
            scen_dirs = {item["scenario"]: Path(item["scen_dir"]) for item in manifest}
            scen_meta = {
                item["scenario"]: {
                    "nz": item["nz"],
                    "n_ahu": item["n_ahu"],
                    "yaml_sha256": item["yaml_sha256"],
                    "seed": item["seed"],
                    "bucket": item.get("bucket", "stress"),
                }
                for item in manifest
            }
            return scenarios, scen_dirs, scen_meta, manifest

    cwd_bak = os.getcwd()
    small_cand = []
    large_cand = []
    all_valid = []
    try:
        os.chdir(root)
        from smart_buildings.run_floor_generator import main as gen_floor_main
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        for seed in range(int(seed_start), int(seed_end)):
            if len(small_cand) >= 3 and len(large_cand) >= 3:
                break
            try:
                os.chdir(root)
                bld_yaml = gen_bld_dir / f"building_{seed:04d}.yaml"
                if not bld_yaml.exists():
                    try:
                        gen_floor_main(["--seeds", str(seed), "--no-pdf", "--output-dir", str(gen_bld_dir)])
                    except SystemExit as se:
                        print(f"  [Stress-6 skip-gen] seed={seed} exited code={se.code}", flush=True)
                        continue
                if not bld_yaml.exists():
                    continue
                nz, na = _probe_building_nz_and_na(root, bld_yaml, probe_dir)
                if not (8 <= nz <= int(large_max)):
                    print(f"  [Stress-6 skip] seed={seed} nz={nz} outside [8, {large_max}]", flush=True)
                    continue
                rec = {"seed": int(seed), "nz": int(nz), "n_ahu": int(na), "bld_yaml": bld_yaml}
                all_valid.append(rec)
                if nz <= int(small_max) and len(small_cand) < 3:
                    rec_copy = dict(rec, bucket="small")
                    small_cand.append(rec_copy)
                    print(f"  [Stress-6 small {len(small_cand)}/3] seed={seed} nz={nz} na={na}", flush=True)
                elif nz >= int(large_min) and len(large_cand) < 3:
                    rec_copy = dict(rec, bucket="large")
                    large_cand.append(rec_copy)
                    print(f"  [Stress-6 large {len(large_cand)}/3] seed={seed} nz={nz} na={na}", flush=True)
            except Exception as e:
                print(f"  [Stress-6 err] seed={seed}: {e}", flush=True)
                continue

        picked_seeds = {r["seed"] for r in small_cand} | {r["seed"] for r in large_cand}
        rem = [r for r in all_valid if r["seed"] not in picked_seeds]
        rem.sort(key=lambda r: (-abs(r["nz"] - 42), r["seed"]))
        while len(small_cand) < 3 and rem:
            small_cand.append(dict(rem.pop(0), bucket="fallback_extreme"))
        while len(large_cand) < 3 and rem:
            large_cand.append(dict(rem.pop(0), bucket="fallback_extreme"))

        # Interleave small/large across the 6 climates for balanced runtime and climate x scale coverage
        ordered = []
        for i in range(3):
            if i < len(small_cand):
                ordered.append(small_cand[i])
            if i < len(large_cand):
                ordered.append(large_cand[i])
        if len(ordered) != 6:
            raise RuntimeError(f"Only collected {len(ordered)}/6 Stress-6 buildings in range({seed_start}, {seed_end})")

        manifest = []
        scenarios = []
        scen_dirs = {}
        scen_meta = {}
        for idx, rec in enumerate(ordered):
            seed = rec["seed"]
            nz = rec["nz"]
            na = rec["n_ahu"]
            bld_yaml = rec["bld_yaml"]
            weather = STRESS6_CLIMATES[idx]
            os.chdir(root)
            cfg = load_scenario_from_parts(str(bld_yaml), weather, output_base_dir=str(gen_scen_dir))
            r = generate_scenario_from_config(cfg)
            sdir = Path(r["output_dir"]).resolve()
            if not (sdir / "config.gin").exists():
                raise RuntimeError(f"Stress-6 missing config.gin for seed={seed}/{weather}")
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
                "bucket": rec["bucket"],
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
                "bucket": rec["bucket"],
            }
            print(
                f"  [Stress-6 {idx+1}/6] {scen_name:28s} nz={nz:2d} na={na:2d} ({rec['bucket']}) sha={yaml_sha}",
                flush=True,
            )
    finally:
        os.chdir(cwd_bak)
        shutil.rmtree(probe_dir, ignore_errors=True)

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return scenarios, scen_dirs, scen_meta, manifest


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
    """Run episodes in parallel with LPTF scheduling and safe timeout draining of in_flight."""
    jsonl_path = Path(jsonl_path)
    done = load_jsonl(jsonl_path)
    todo = [j for j in jobs if j not in done]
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
                        f"loss={r['loss']:.5f}{rel} ({r['ms_per_step']:.2f}ms/st, max={r['ms_max']:.2f}ms, nz={r['nz']}) | ETA ~{eta_m:.1f}m",
                        flush=True,
                    )
                if (not budget_hit) and len(in_flight) < workers:
                    if (time.time() - nb_start) >= budget_sec:
                        budget_hit = True
                        print(
                            "  [TIME GUARD] Approaching time budget; draining in-flight episodes without new submissions.",
                            flush=True,
                        )
                    else:
                        _submit_next()

    print(f"Batch finished in {(time.time() - t_batch)/60:.1f}m; failed={failed}", flush=True)
    return done


def summarize_paired(done, pair_keys, variant_names, base_name, steps, tie_rel=1e-4):
    print(f"\\n================ PAIRED REPORT vs {base_name} (negative % = BETTER) ================")
    hdr = (
        f"{'arm':26s} {'n':>2s} {'W/T/L':>7s} {'Score':>8s} {'dScore%':>8s} "
        f"{'95% CI':>17s} {'p_sign':>6s} {'worst%':>7s} {'dComf%':>7s} {'ms/st':>6s} {'maxms':>6s} "
        f"{'rmse1':>6s} {'gtP/R%':>11s} {'SNR':>5s}"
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
        ms_max = float(np.max([done[(s, v, sd, steps)]["ms_max"] for (s, sd) in keys]))

        rmse1 = float(np.mean([done[(s, v, sd, steps)]["diagnostics"].get("p1_rmse1_eff", 0.0) for (s, sd) in keys]))
        snr = float(np.mean([done[(s, v, sd, steps)]["diagnostics"].get("occ_mean_snr_ratio", 0.0) for (s, sd) in keys]))

        rel_tot = sum(done[(s, v, sd, steps)]["gt_rel_tot"] for (s, sd) in keys)
        rel_tp = sum(done[(s, v, sd, steps)]["gt_rel_tp"] for (s, sd) in keys)
        rel_fp = sum(done[(s, v, sd, steps)]["gt_rel_fp"] for (s, sd) in keys)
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
        for st, idx_list in sorted(by_st.items()):
            idx_a = np.array(idx_list)
            st_deltas[st] = float(sc[idx_a].sum() / max(sb[idx_a].sum(), 1e-12) - 1.0)

        p_str = f"{gt_prec:4.1f}" if not math.isnan(gt_prec) else " n/a"
        r_str = f"{gt_rec:4.1f}" if not math.isnan(gt_rec) else " n/a"
        print(
            f"{v:26s} {len(keys):2d} {wins:2d}/{ties:1d}/{losses:2d} {sc.mean():8.5f} {100*d_score:+8.2f} "
            f"[{100*ci_lo:+6.2f},{100*ci_hi:+6.2f}] {p_val:6.4f} {100*rel.max():+7.2f} "
            f"{d_comf_pct:+7.2f} {ms:6.2f} {ms_max:6.2f} {rmse1:6.3f} {p_str}/{r_str} {snr:5.2f}"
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
                "ms_max": ms_max,
                "p1_rmse1_eff": rmse1,
                "gt_rel_tot": int(rel_tot),
                "gt_rel_tp": int(rel_tp),
                "gt_rel_fp": int(rel_fp),
                "gt_precision_pct": gt_prec,
                "gt_aft_recall_pct": gt_rec,
                "occ_mean_snr_ratio": snr,
                "station_deltas_pct": {k: 100.0 * val for k, val in st_deltas.items()},
            }
        )
    return rows


def export_results(out_dir, prefix, done, rows, base_name, caption, label):
    out_dir = Path(out_dir)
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
                "ms_max": r["ms_max"],
                "min_occ_margin_k": r.get("min_occ_margin_k"),
                "min_zone_temp_k": r.get("min_zone_temp_k"),
                "action_sha256": r.get("action_sha256", ""),
                "p1_rmse1_eff": d.get("p1_rmse1_eff", 0.0),
                "occ_mean_snr_ratio": d.get("occ_mean_snr_ratio", 0.0),
                "dirb_l3v2_calls": d.get("dirb_l3v2_calls", 0.0),
                "dirb_aci_updates": d.get("dirb_aci_updates", 0.0),
                "dirb_h2_trim_steps": d.get("dirb_h2_trim_steps", 0.0),
                "dirb_h3_flush_ahu_steps": d.get("dirb_h3_flush_ahu_steps", 0.0),
                "gt_rel_tot": r.get("gt_rel_tot", 0),
                "gt_rel_tp": r.get("gt_rel_tp", 0),
                "gt_rel_fp": r.get("gt_rel_fp", 0),
                "gt_aft_empty": r.get("gt_aft_empty", 0),
                "gt_aft_tp": r.get("gt_aft_tp", 0),
            }
        )
    ep_df = pd.DataFrame(ep_rows)
    ep_csv = out_dir / f"{prefix}_episodes.csv"
    ep_df.to_csv(ep_csv, index=False)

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


# ===================== WAVE 0 PROBE HELPERS (NB7) =====================
def run_probe_c_offline_lag_worker(args):
    """Run 1 closed-loop episode of 02_phase_a_l1fix, then evaluate offline prequential RMSE_1 & RMSE_12
    for M3 + L1-Fix vs M3 + L1-Fix + L1a (exogenous orthogonalized lag).
    """
    root, scen_name, scen_dir_str, steps = args
    t0 = time.time()
    ev = _get_ev(root)
    scen_dir = Path(scen_dir_str)
    env = ev.load_hybrid_environment(scen_dir / "config.gin")
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, scen_dir)

    from direction_b_policy import DirectionBPolicy
    from pillars_policy import SafePolicyWrapper

    pol = SafePolicyWrapper(
        DirectionBPolicy(
            meta, env.action_spec(), observer_mode="bma_2state", occ_enabled=True, occ_innov_source="m2_slow", l1_joseph_enabled=True
        )
    )
    tr.reset()
    obs = tr.last_obs
    readings = []
    recs = []
    oats = []

    for _ in range(int(steps)):
        o_arr = np.asarray(obs, dtype=float).reshape(-1)
        reading = pol.inner._zone_temperatures(o_arr).copy()
        raw_act = pol.get_action(obs)
        rec = pol.inner.applied[-1]
        oat = pol.inner.applied_oat[-1].copy()
        readings.append(reading)
        recs.append((rec[0].copy(), rec[1].copy(), rec[2].copy(), bool(rec[3]), rec[4].copy()))
        oats.append(oat)
        act = ev.validate_action(raw_act, env.action_spec())
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break

    del tr, env
    gc.collect()

    n_steps = len(readings)
    nz = pol.inner.nz
    small_mask = pol.inner._small_mask.copy()
    large_mask = pol.inner._large_mask.copy()

    def _replay_offline(lag_enabled):
        ob = DirectionBPolicy(
            meta,
            observer_mode="bma_2state",
            occ_enabled=False,
            occ_innov_source="m2",
            l1_joseph_enabled=True,
            lag_heat_enabled=lag_enabled,
        )
        sq1 = np.zeros(nz, dtype=np.float64)
        n1 = 0
        sq12 = np.zeros(nz, dtype=np.float64)
        n12 = 0
        for k in range(n_steps):
            rd = readings[k]
            ob._observe(rd)
            if k >= 144 and ob._last_e_m3 is not None:
                e3 = ob._last_e_m3
                sq1 += e3 * e3
                n1 += 1
                # 12-step open-loop causal rollout starting from (rd, x_kf[:,1]) every 12 steps
                if (k % 12 == 0) and (k + 12 < n_steps) and (len(ob.applied) >= 1) and (ob.x_kf is not None):
                    ta_r = rd.copy()
                    tm_r = ob.x_kf[:, 1].copy()
                    for h in range(12):
                        # Transition readings[k+h] -> readings[k+h+1] is governed by recs[k+h-1]
                        idx_act = k + h - 1
                        if idx_act < 0:
                            break
                        r_act = recs[idx_act]
                        oat_h = oats[idx_act]
                        u_lag_h = None
                        if lag_enabled:
                            r_prev = recs[idx_act - 1] if idx_act >= 1 else None
                            u_lag_h = ob._compute_lag_heat(r_prev, ta_r)
                        ta_r, tm_r, _, _, _ = ob._m3_step_state(
                            ta_r, tm_r, r_act[0], r_act[1], r_act[2], oat_h, 1.0 if r_act[3] else 0.0, u_lag=u_lag_h
                        )
                        ta_r = np.clip(ta_r, 240.0, 330.0)
                    err12 = np.clip(readings[k + 12] - ta_r, -5.0, 5.0)
                    sq12 += err12 * err12
                    n12 += 1
            ob.applied.append(recs[k])
            ob.applied_oat.append(oats[k])
            if len(ob.applied) > 4:
                del ob.applied[0]
            if len(ob.applied_oat) > 4:
                del ob.applied_oat[0]
            ob.k += 1

        def _rms(sq, cnt, mask=None):
            if cnt <= 0:
                return float("nan")
            arr = sq if mask is None else sq[mask]
            return float(np.sqrt(np.mean(arr / cnt)))

        return {
            "n1": int(n1),
            "n12": int(n12),
            "rmse1": _rms(sq1, n1),
            "rmse1_small": _rms(sq1, n1, small_mask),
            "rmse1_large": _rms(sq1, n1, large_mask),
            "rmse12": _rms(sq12, n12),
            "rmse12_small": _rms(sq12, n12, small_mask),
            "rmse12_large": _rms(sq12, n12, large_mask),
            "theta5_abs_mean": float(np.mean(np.abs(ob.rls_theta[:, 5]))) if lag_enabled else 0.0,
        }

    base_res = _replay_offline(False)
    lag_res = _replay_offline(True)
    d_rmse1_pct = 100.0 * (lag_res["rmse1"] / max(base_res["rmse1"], 1e-12) - 1.0)
    d_rmse1_large_pct = 100.0 * (lag_res["rmse1_large"] / max(base_res["rmse1_large"], 1e-12) - 1.0)
    d_rmse12_pct = 100.0 * (lag_res["rmse12"] / max(base_res["rmse12"], 1e-12) - 1.0)
    scen_pass = (d_rmse1_pct <= -10.0) or (d_rmse12_pct <= -5.0)
    return {
        "scenario": scen_name,
        "steps": int(n_steps),
        "nz": int(nz),
        "base": base_res,
        "lag": lag_res,
        "d_rmse1_pct": float(d_rmse1_pct),
        "d_rmse1_large_pct": float(d_rmse1_large_pct),
        "d_rmse12_pct": float(d_rmse12_pct),
        "scen_pass": bool(scen_pass),
        "secs": float(time.time() - t0),
    }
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


def bootstrap_cell(out_subdir: str, default_steps: int = 8640, default_budget_h: str = "7.5") -> str:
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
SMOKE = os.environ.get("DIRB_SMOKE", os.environ.get("NB_SMOKE", "0")) == "1"
TIME_BUDGET_HOURS = float(os.environ.get("DIRB_BUDGET_H", "{default_budget_h}"))
STEPS = 200 if SMOKE else {int(default_steps)}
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
        "# ===================== CELL 2: EMBED CANONICAL DIRECTION B MODULES =====================",
        f"NMINDUI_SRC = {repr(NMINDUI_SRC)}",
        f"PILLARS_SRC = {repr(PILLARS_SRC)}",
        f"REGIME_SRC = {repr(REGIME_SRC)}",
        f"DIRB_SRC = {repr(DIRB_SRC)}",
        '(SRC_DIR / "nmindui_base.py").write_text(NMINDUI_SRC, encoding="utf-8")',
        '(SRC_DIR / "pillars_policy.py").write_text(PILLARS_SRC, encoding="utf-8")',
        '(SRC_DIR / "regime_hbd.py").write_text(REGIME_SRC, encoding="utf-8")',
        '(SRC_DIR / "direction_b_policy.py").write_text(DIRB_SRC, encoding="utf-8")',
    ]
    if include_harness:
        parts.extend(
            [
                f"HARNESS_SRC = {repr(DIRB_HARNESS_SRC)}",
                '(SRC_DIR / "dirb_harness.py").write_text(HARNESS_SRC, encoding="utf-8")',
                "import dirb_harness as H",
                'print("Embedded nmindui_base, pillars_policy, regime_hbd, direction_b_policy, dirb_harness into", SRC_DIR)',
            ]
        )
    else:
        parts.append('print("Embedded nmindui_base, pillars_policy, regime_hbd, direction_b_policy into", SRC_DIR)')
    return "\n".join(parts)


def build_nb7_wave0_probes() -> dict:
    md = (
        "# NB7: Direction B — Wave 0 Simulator Probes & Offline L1a Gate (~15-20 min)\n\n"
        "- **Probe A:** Exact simulator `C_0` finite-difference reward ratio (`building_train_1/fairbanks_1` & `building_train_8/denver_2`)\n"
        "- **Probe B:** `18:55` 24h trace confirming `comfort_mode_now == 0` & zero comfort penalty at `19:00` under `evening_trim_enabled=True`\n"
        "- **Probe C:** Offline `L1a` Exogenous Orthogonalized Lag RMSE Gate on `{building_train_1/fairbanks_1, building_train_1/atlanta_2, building_0502/fairbanks_1}` (explicit `PASS / KILL L1a` verdict)\n"
        "- **Probe D:** Real-simulator `ms/step` avg/p95/max latency benchmark of full Tier-1 `DirectionBPolicy` on `building_0502/fairbanks_1`"
    )

    c3 = '''# ===================== CELL 3: PROBE A — EXACT SIMULATOR C_0 FINITE-DIFFERENCE =====================
import gc
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

ev = H._get_ev(ROOT)
PROBE_RESULTS = {}

# Resolve Probe A scenarios: building_train_1/fairbanks_1 and building_train_8/denver_2 (generate if not shipped)
probe_a_dirs = {
    "building_train_1/fairbanks_1": H.resolve_shipped_scenario_dir(ROOT, "building_train_1/fairbanks_1"),
}
try:
    probe_a_dirs["building_train_8/denver_2"] = H.resolve_shipped_scenario_dir(ROOT, "building_train_8/denver_2")
except FileNotFoundError:
    try:
        sdir_8d, _ = H.generate_part_scenario(ROOT, OUT_DIR, "building_train_8", "denver_2")
        probe_a_dirs["building_train_8/denver_2"] = sdir_8d
    except Exception as e:
        print(f"  [Probe A fallback] building_train_8/denver_2 unavailable ({e}); using building_train_4/denver_2")
        probe_a_dirs["building_train_4/denver_2"] = H.resolve_shipped_scenario_dir(ROOT, "building_train_4/denver_2")


def run_probe_a_c0(scen_name, scen_dir, warmup_steps=160):
    """Pin exact simulator C_0 = C_comf_exact * (nz / (10 * na)) via paired finite-difference
    on real sbsim (gas-watt perturbation vs 1-K zone comfort regret)."""
    # Branch 1 & 2: identical replay up to an active occupied heating step, then valve=0 vs valve=1
    env1 = ev.load_hybrid_environment(scen_dir / "config.gin")
    env2 = ev.load_hybrid_environment(scen_dir / "config.gin")
    tr1 = ev.SimulationTracker(env1, vmin=280, vmax=310, capture_snapshots=False)
    tr2 = ev.SimulationTracker(env2, vmin=280, vmax=310, capture_snapshots=False)
    for e in (env1, env2):
        e.metrics_path = None
        e._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env1, scen_dir)
    pol = H.make_policy("02_phase_a_l1fix", meta, env1.action_spec())

    tr1.reset()
    tr2.reset()
    obs1 = tr1.last_obs
    obs2 = tr2.last_obs
    wp, we, wc = float(tr1.productivity_weight), float(tr1.energy_weight), float(tr1.carbon_weight)
    tot_w = wp + we + wc
    nz = int(pol.nz)
    na = int(pol.na)

    fd_records = []
    n_run = 80 if SMOKE else int(warmup_steps)
    for step_i in range(n_run):
        raw_act = pol.get_action(obs1)
        act1 = ev.validate_action(raw_act, env1.action_spec())
        obs1, _, t1, trc1, _ = tr1.step(act1)
        obs2, _, t2, trc2, _ = tr2.step(act1)
        rc1 = tr1.reward_components[-1]
        gas_usd = float(rc1.get("natural_gas_energy_cost", 0.0))
        e_norm = float(rc1.get("normalized_energy_cost", 0.0)) * we / tot_w
        c_norm = float(rc1.get("normalized_carbon_emission", 0.0)) * wc / tot_w
        if step_i >= 24 and gas_usd > 1e-4:
            # Measure exact 1-step finite difference at next step: zero valves vs full valves
            act_lo = {
                "continuous_action": np.array(act1["continuous_action"], dtype=np.float32, copy=True),
                "discrete_action": np.array(act1["discrete_action"], dtype=np.int32, copy=True),
            }
            act_hi = {
                "continuous_action": np.array(act1["continuous_action"], dtype=np.float32, copy=True),
                "discrete_action": np.array(act1["discrete_action"], dtype=np.int32, copy=True),
            }
            act_lo["continuous_action"][pol.valve_slot] = -1.0
            act_lo["discrete_action"][-1] = 0
            act_hi["continuous_action"][pol.valve_slot] = 1.0
            act_hi["discrete_action"][-1] = 1
            if len(pol.pressure_slot) > na:
                act_hi["continuous_action"][pol.pressure_slot[-1]] = 0.0
            act_lo = ev.validate_action(act_lo, env1.action_spec())
            act_hi = ev.validate_action(act_hi, env2.action_spec())
            tr1.step(act_lo)
            tr2.step(act_hi)
            r_lo = tr1.reward_components[-1]
            r_hi = tr2.reward_components[-1]
            d_gas_usd = float(r_hi["natural_gas_energy_cost"]) - float(r_lo["natural_gas_energy_cost"])
            d_elec_usd = float(r_hi["electricity_energy_cost"]) - float(r_lo["electricity_energy_cost"])
            d_e = (float(r_hi["normalized_energy_cost"]) - float(r_lo["normalized_energy_cost"])) * we / tot_w
            d_c = (float(r_hi["normalized_carbon_emission"]) - float(r_lo["normalized_carbon_emission"])) * wc / tot_w
            # Extract boiler gas power delta from simulator reward_components if available, else convert gas_usd
            d_gas_kwh = float(r_hi.get("natural_gas_energy_kwh", 0.0)) - float(r_lo.get("natural_gas_energy_kwh", 0.0))
            if d_gas_kwh <= 1e-9:
                # Inspect simulator reward function / boiler rate if available
                gas_rate = float(getattr(env1, "_natural_gas_cost_per_kwh", 0.05))
                if hasattr(env1, "_reward_function"):
                    gas_rate = float(getattr(env1._reward_function, "_natural_gas_cost_per_kwh", gas_rate))
                d_gas_kwh = d_gas_usd / max(gas_rate, 1e-9)
            d_gas_w = d_gas_kwh * 12000.0  # 1 kWh over 5 min = 12,000 W
            if d_gas_w > 100.0 and (d_e + d_c) > 1e-9:
                loss_per_gas_w = (d_e + d_c) / d_gas_w
                # 1 zone-K linear comfort penalty (delta <= 5 K) under full occupancy:
                # delta_r_comf = (wp / tot_w) * (1 / (5 * nz))
                loss_per_zone_k = (wp / tot_w) / (5.0 * nz)
                c_comf_exact = loss_per_zone_k / loss_per_gas_w
                c0_exact = c_comf_exact * (nz / (10.0 * max(na, 1)))
                fd_records.append(
                    {
                        "step": int(step_i),
                        "d_gas_w": float(d_gas_w),
                        "d_gas_usd": float(d_gas_usd),
                        "d_elec_usd": float(d_elec_usd),
                        "d_energy_loss": float(d_e),
                        "d_carbon_loss": float(d_c),
                        "carbon_to_energy_ratio": float(d_c / max(d_e, 1e-12)),
                        "loss_per_gas_w": float(loss_per_gas_w),
                        "loss_per_zone_k": float(loss_per_zone_k),
                        "c_comf_exact_w_per_k": float(c_comf_exact),
                        "c0_exact_w_per_k": float(c0_exact),
                        "rc_keys": sorted(list(r_hi.keys())),
                    }
                )
                break
        if t1 or trc1 or t2 or trc2:
            break

    del tr1, tr2, env1, env2, pol
    gc.collect()
    return {
        "scenario": scen_name,
        "nz": nz,
        "na": na,
        "weights": {"wp": wp, "we": we, "wc": wc},
        "fd_probe": fd_records[0] if fd_records else None,
    }


probe_a_out = {}
print("=== PROBE A: EXACT SIMULATOR C_0 FINITE-DIFFERENCE ===")
for sname, sdir in probe_a_dirs.items():
    res_a = run_probe_a_c0(sname, sdir)
    probe_a_out[sname] = res_a
    fd = res_a["fd_probe"]
    if fd:
        print(
            f"  {sname:30s} (nz={res_a['nz']}, na={res_a['na']}): "
            f"C_comf_exact={fd['c_comf_exact_w_per_k']:.1f} W/K | "
            f"C_0={fd['c0_exact_w_per_k']:.1f} W/K | "
            f"carbon/energy={fd['carbon_to_energy_ratio']:.2f} | "
            f"d_gas_w={fd['d_gas_w']:.0f} W"
        )
    else:
        print(f"  {sname:30s}: no heating step hit during warmup")

PROBE_RESULTS["probe_a_c0"] = probe_a_out
'''

    c4 = '''# ===================== CELL 4: PROBE B — 18:55 24H TRACE =====================
print("\\n=== PROBE B: 18:55 EVENING BOUNDARY TRACE (building_train_1/fairbanks_1) ===")
sdir_f1 = H.resolve_shipped_scenario_dir(ROOT, "building_train_1/fairbanks_1")
probe_b_steps = 200 if SMOKE else 576  # 2 full days


def run_trace_1855(evening_trim):
    from direction_b_policy import DirectionBPolicy
    from pillars_policy import SafePolicyWrapper

    env = ev.load_hybrid_environment(sdir_f1 / "config.gin")
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, sdir_f1)
    pol = SafePolicyWrapper(
        DirectionBPolicy(
            meta,
            env.action_spec(),
            observer_mode="bma_2state",
            occ_enabled=True,
            occ_innov_source="m2_slow",
            l1_joseph_enabled=True,
            evening_trim_enabled=evening_trim,
        )
    )
    tr.reset()
    obs = tr.last_obs
    wp, we, wc = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight)
    tot_w = wp + we + wc
    rows = []
    for k in range(probe_b_steps):
        o_arr = np.asarray(obs, dtype=float).reshape(-1)
        hour, day = pol._clock(o_arr)
        now_f = int(o_arr[pol.now_col] > 0.5) if pol.now_col is not None else -1
        n_occ = float(o_arr[pol.count_col]) if pol.count_col is not None else -1.0
        raw_act = pol.get_action(obs)
        act = ev.validate_action(raw_act, env.action_spec())
        obs, _, term, trunc, _ = tr.step(act)
        rc = tr.reward_components[-1]
        comf_l = -float(rc["normalized_productivity_regret"]) * wp / tot_w
        ener_l = float(rc["normalized_energy_cost"]) * we / tot_w
        carb_l = float(rc["normalized_carbon_emission"]) * wc / tot_w
        tot_l = -float(rc["agent_reward"])
        rows.append(
            {
                "k": k,
                "hour": round(hour, 4),
                "day": day,
                "now": now_f,
                "n_occ": n_occ,
                "ahu_on": int(np.sum(act["discrete_action"][: pol.na])),
                "comf_loss": comf_l,
                "ener_loss": ener_l,
                "carb_loss": carb_l,
                "tot_loss": tot_l,
            }
        )
        if term or trunc:
            break
    del tr, env, pol
    gc.collect()
    return rows


tr_base = run_trace_1855(False)
tr_trim = run_trace_1855(True)
n_cmp = min(len(tr_base), len(tr_trim))
d_comf_tot = sum(tr_trim[i]["comf_loss"] - tr_base[i]["comf_loss"] for i in range(n_cmp))
d_tot_pct = 100.0 * (
    sum(tr_trim[i]["tot_loss"] for i in range(n_cmp)) / max(sum(tr_base[i]["tot_loss"] for i in range(n_cmp)), 1e-12)
    - 1.0
)

window_rows = []
print("  k   hour    now  occ  on(B->T)  comf(B)    comf(T)    d_tot")
for i in range(n_cmp):
    h = tr_base[i]["hour"]
    if 18.65 <= h <= 19.25:
        b, t = tr_base[i], tr_trim[i]
        window_rows.append({"k": i, "hour": h, "now": b["now"], "n_occ": b["n_occ"], "d_comf": t["comf_loss"] - b["comf_loss"], "d_tot": t["tot_loss"] - b["tot_loss"]})
        if len(window_rows) <= 16:
            print(
                f"  {i:3d} {h:6.3f}  {b['now']:3d} {b['n_occ']:4.0f}   {b['ahu_on']}->{t['ahu_on']}     "
                f"{b['comf_loss']:.7f}  {t['comf_loss']:.7f}  {t['tot_loss'] - b['tot_loss']:+.7f}"
            )
print(f"Probe B Summary ({n_cmp} steps): d_comf_sum={d_comf_tot:+.8f}, d_total_pct={d_tot_pct:+.3f}%")
PROBE_RESULTS["probe_b_1855"] = {
    "steps": n_cmp,
    "d_comf_sum": float(d_comf_tot),
    "d_total_pct": float(d_tot_pct),
    "zero_comfort_regression": bool(d_comf_tot <= 1e-9),
    "boundary_window_sample": window_rows[:16],
}
'''

    c5 = '''# ===================== CELL 5: PROBE C (OFFLINE L1a LAG GATE) & PROBE D (0502 LATENCY) =====================
print("\\n=== PROBE C: OFFLINE L1a EXOGENOUS LAG RMSE GATE ===")
s502_name, s502_dir, s502_meta = H.build_generated_seed_scenario(ROOT, OUT_DIR, seed=502, weather="fairbanks_1")
print(f"Generated canary: {s502_name} ({s502_meta})")

probe_c_steps = 200 if SMOKE else int(os.environ.get("WAVE0_C_STEPS", "2016"))  # 7 full days Mon-Sun
probe_c_jobs = [
    (ROOT, "building_train_1/fairbanks_1", str(H.resolve_shipped_scenario_dir(ROOT, "building_train_1/fairbanks_1")), probe_c_steps),
    (ROOT, "building_train_1/atlanta_2", str(H.resolve_shipped_scenario_dir(ROOT, "building_train_1/atlanta_2")), probe_c_steps),
    (ROOT, s502_name, str(s502_dir), probe_c_steps),
]

probe_c_out = []
if WORKERS <= 1:
    for job in probe_c_jobs:
        probe_c_out.append(H.run_probe_c_offline_lag_worker(job))
else:
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(probe_c_jobs)), mp_context=mp.get_context("spawn")) as pool:
        for res_c in pool.map(H.run_probe_c_offline_lag_worker, probe_c_jobs):
            probe_c_out.append(res_c)

pass_count = 0
s502_large_delta = 0.0
for r in probe_c_out:
    if r["scen_pass"]:
        pass_count += 1
    if "0502" in r["scenario"]:
        s502_large_delta = r["d_rmse1_large_pct"]
    print(
        f"  {r['scenario']:28s} (nz={r['nz']:2d}, {r['secs']:.0f}s): "
        f"RMSE1 {r['base']['rmse1']:.4f}->{r['lag']['rmse1']:.4f} ({r['d_rmse1_pct']:+.2f}%) | "
        f"RMSE1_L {r['base']['rmse1_large']:.4f}->{r['lag']['rmse1_large']:.4f} ({r['d_rmse1_large_pct']:+.2f}%) | "
        f"RMSE12 {r['base']['rmse12']:.4f}->{r['lag']['rmse12']:.4f} ({r['d_rmse12_pct']:+.2f}%) | "
        f"pass={r['scen_pass']}"
    )

l1a_gate_pass = (pass_count >= 2) and (s502_large_delta <= 2.0)
verdict_str = "PASS L1a (ADVANCE TO CLOSED-LOOP)" if l1a_gate_pass else "KILL L1a + L3c (DROP FROM STACK)"
print(f"\\n>>> PROBE C VERDICT: {verdict_str} (scen_pass={pass_count}/3, 0502_large_dRMSE1={s502_large_delta:+.2f}%) <<<")
PROBE_RESULTS["probe_c_l1a_gate"] = {
    "steps": probe_c_steps,
    "scenarios": probe_c_out,
    "pass_count": int(pass_count),
    "s502_large_d_rmse1_pct": float(s502_large_delta),
    "l1a_gate_pass": bool(l1a_gate_pass),
    "verdict": verdict_str,
}

# --- PROBE D: Real-Simulator Full Tier-1 Latency on building_0502/fairbanks_1 ---
print("\\n=== PROBE D: REAL-SIMULATOR FULL TIER-1 LATENCY (building_0502/fairbanks_1) ===")
from direction_b_policy import DirectionBPolicy
from pillars_policy import SafePolicyWrapper

probe_d_steps = 120 if SMOKE else 576  # 2 full days including morning preheat replans
env_d = ev.load_hybrid_environment(s502_dir / "config.gin")
tr_d = ev.SimulationTracker(env_d, vmin=280, vmax=310, capture_snapshots=False)
env_d.metrics_path = None
env_d._occupancy_normalization_constant = 125.0
meta_d = ev.create_building_meta_data(env_d, s502_dir)
pol_d = SafePolicyWrapper(
    DirectionBPolicy(
        meta_d,
        env_d.action_spec(),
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
)
tr_d.reset()
obs_d = tr_d.last_obs
dt_list = []
for _ in range(probe_d_steps):
    tp0 = time.perf_counter()
    raw_act = pol_d.get_action(obs_d)
    dt_list.append((time.perf_counter() - tp0) * 1000.0)
    act = ev.validate_action(raw_act, env_d.action_spec())
    obs_d, _, term, trunc, _ = tr_d.step(act)
    if term or trunc:
        break

diag_d = pol_d.experiment_diagnostics()
dt_arr = np.asarray(dt_list, dtype=float)
probe_d_out = {
    "scenario": s502_name,
    "nz": int(pol_d.nz),
    "na": int(pol_d.na),
    "steps": int(len(dt_arr)),
    "ms_mean": float(np.mean(dt_arr)),
    "ms_p95": float(np.percentile(dt_arr, 95)),
    "ms_max": float(np.max(dt_arr)),
    "l3v2_calls": float(diag_d.get("dirb_l3v2_calls", 0.0)),
    "l3v2_ms_per_call": float(diag_d.get("dirb_l3v2_ms_per_call", 0.0)),
    "guarded_steps": int(pol_d.guarded_steps),
    "latency_pass": bool(np.mean(dt_arr) <= 5.0 and np.max(dt_arr) <= 10.0),
}
print(
    f"  {s502_name} (nz={probe_d_out['nz']}, na={probe_d_out['na']}): "
    f"mean={probe_d_out['ms_mean']:.3f} ms | p95={probe_d_out['ms_p95']:.3f} ms | "
    f"max={probe_d_out['ms_max']:.3f} ms | l3v2_calls={probe_d_out['l3v2_calls']:.0f} "
    f"({probe_d_out['l3v2_ms_per_call']:.3f} ms/call) | PASS={probe_d_out['latency_pass']}"
)
PROBE_RESULTS["probe_d_latency"] = probe_d_out
del tr_d, env_d, pol_d
gc.collect()

out_json = OUT_DIR / "nb7_wave0_probes.json"
out_json.write_text(json.dumps(PROBE_RESULTS, indent=2), encoding="utf-8")
print(f"\\nSaved Wave 0 probe artifact -> {out_json} (elapsed {(time.time()-NB_START)/60:.1f} min)")
'''

    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb7_dirb_wave0_out", default_steps=2016, default_budget_h="2.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
            make_code_cell(c5),
        ]
    )


def build_nb8a_wave1_screen() -> dict:
    md = (
        "# NB8a: Direction B — Wave 1 Unconfounded Single-Module Screen on NB4-6 (60 Episodes, ~5.5h)\n\n"
        "- Scenarios: `NB4-6` (5 shipped scenarios + `building_train_1/minneapolis_1`, 30 days = 8,640 steps)\n"
        "- Arms (10 x 6 = 60 eps): `01_nmindui_orig`, `02_phase_a_l1fix`, `03_plus_l3a_v2_t1`, "
        "`04_plus_l3a_v2_t2_277`, `05_plus_l1b_aci`, `06_plus_l1a_lag`, `07_plus_l2ab_5k`, "
        "`08_plus_hygiene_h1h2`, `09_plus_h3_nightflush`, `10_dirb_core_combo`"
    )
    c3 = '''# ===================== CELL 3: SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META = H.build_nb4_6_scenarios(ROOT, OUT_DIR, include_minneapolis=(not SMOKE))
if SMOKE:
    SCENARIOS = SCENARIOS[:2]

ARMS = [
    "01_nmindui_orig",
    "02_phase_a_l1fix",
    "03_plus_l3a_v2_t1",
    "04_plus_l3a_v2_t2_277",
    "05_plus_l1b_aci",
    "06_plus_l1a_lag",
    "07_plus_l2ab_5k",
    "08_plus_hygiene_h1h2",
    "09_plus_h3_nightflush",
    "10_dirb_core_combo",
]
BASE_ARM = "02_phase_a_l1fix"
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"Scenarios ({len(SCENARIOS)}): {SCENARIOS}")
print(f"Total jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb8a_dirb_screen_episodes.jsonl"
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
ROWS_VS_PA = H.summarize_paired(DONE, PAIR_KEYS, ARMS, "02_phase_a_l1fix", STEPS)
ROWS_VS_NM = H.summarize_paired(DONE, PAIR_KEYS, ARMS, "01_nmindui_orig", STEPS)
H.export_results(
    OUT_DIR,
    "nb8a_dirb_vs_phase_a",
    DONE,
    ROWS_VS_PA,
    "02_phase_a_l1fix",
    caption="Direction B Wave 1 Standalone Ablation vs Phase A + L1-Fix (NB4-6, 30d).",
    label="tab:nb8a_dirb_vs_pa",
)
H.export_results(
    OUT_DIR,
    "nb8a_dirb_vs_nmindui",
    DONE,
    ROWS_VS_NM,
    "01_nmindui_orig",
    caption=r"Direction B Wave 1 Standalone Ablation vs nmindui\\_orig (NB4-6, 30d).",
    label="tab:nb8a_dirb_vs_nm",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb8a_dirb_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb8b_wave1_canary_occ3seed() -> dict:
    md = (
        "# NB8b: Direction B — Wave 1 Saturation Canary (`0502`) & 3-Seed Occupancy Gate (33 Episodes, ~4.0h)\n\n"
        "- **Block 1 (`building_0502/fairbanks_1`, 6 eps, 30d):** `01_nmindui_orig`, `02_phase_a_l1fix`, "
        "`03_plus_l3a_v2_t1`, `10_dirb_core_combo`, `11_dirb_full_t1`, `12_dirb_full_t2_277`\n"
        "- **Block 2 (3-Seed Occ Precision Gate, 27 eps, 30d):** `{fairbanks_1, denver_2, singapore_7}` x "
        "seeds `(17321, 2026, 99991)` x `{02_phase_a_l1fix, 10_dirb_core_5k, 13_dirb_core_7k}` (`>= 99.8%` precision gate & `7K vs 5K`)"
    )
    c3 = '''# ===================== CELL 3: SCENARIOS & ARMS =====================
SCEN_DIRS = {}
SCEN_META = {}

# Block 1: building_0502/fairbanks_1 Saturation Canary
S502_NAME, s502_dir, s502_meta = H.build_generated_seed_scenario(ROOT, OUT_DIR, seed=502, weather="fairbanks_1")
SCEN_DIRS[S502_NAME] = s502_dir
SCEN_META[S502_NAME] = s502_meta
print(f"Block 1 Canary: {S502_NAME} ({s502_meta})")

ARMS_CANARY = [
    "01_nmindui_orig",
    "02_phase_a_l1fix",
    "03_plus_l3a_v2_t1",
    "10_dirb_core_combo",
    "11_dirb_full_t1",
    "12_dirb_full_t2_277",
]

# Block 2: 3-Seed Occupancy Precision Gate
OCC_SCENS = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_8/singapore_7",
]
if SMOKE:
    OCC_SCENS = OCC_SCENS[:2]

import hashlib as _hl
for s in OCC_SCENS:
    SCEN_DIRS[s] = H.resolve_shipped_scenario_dir(ROOT, s)
    b = s.split("/")[0]
    byaml = Path(ROOT) / "smart_buildings" / "buildings" / f"{b}.yaml"
    SCEN_META[s] = {
        "nz": 40,
        "yaml_sha256": _hl.sha256(byaml.read_bytes()).hexdigest()[:12] if byaml.exists() else "shipped",
    }

SEEDS = [17321, 2026, 99991] if not SMOKE else [17321]
ARMS_OCC = [
    "02_phase_a_l1fix",
    "10_dirb_core_5k",
    "13_dirb_core_7k",
]

JOBS = [(S502_NAME, arm, 17321, STEPS) for arm in ARMS_CANARY]
for s in OCC_SCENS:
    for sd in SEEDS:
        for arm in ARMS_OCC:
            JOBS.append((s, arm, sd, STEPS))

print(f"Block 1 jobs: {len(ARMS_CANARY)} | Block 2 jobs: {len(OCC_SCENS) * len(SEEDS) * len(ARMS_OCC)} | Total: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb8b_dirb_canary_occ3seed_episodes.jsonl"
DONE = H.run_jobs(
    ROOT,
    SCEN_DIRS,
    SCEN_META,
    JSONL_PATH,
    JOBS,
    base_variant="02_phase_a_l1fix",
    workers=WORKERS,
    nb_start=NB_START,
    time_budget_hours=TIME_BUDGET_HOURS,
)

# Block 1 Canary Report
print("\\n--- BLOCK 1: building_0502/fairbanks_1 SATURATION CANARY ---")
CANARY_KEYS = [(S502_NAME, 17321)]
ROWS_CANARY_PA = H.summarize_paired(DONE, CANARY_KEYS, ARMS_CANARY, "02_phase_a_l1fix", STEPS)
ROWS_CANARY_NM = H.summarize_paired(DONE, CANARY_KEYS, ARMS_CANARY, "01_nmindui_orig", STEPS)
H.export_results(
    OUT_DIR,
    "nb8b_canary_0502",
    DONE,
    ROWS_CANARY_PA,
    "02_phase_a_l1fix",
    caption=r"Direction B Saturation Canary on Unseen building\\_0502/fairbanks\\_1 (30d).",
    label="tab:nb8b_canary_0502",
)

# Block 2 3-Seed Occupancy Precision Report
print("\\n--- BLOCK 2: 3-SEED OCCUPANCY PRECISION GATE (>= 99.8% & 7K vs 5K) ---")
OCC_KEYS = [(s, sd) for s in OCC_SCENS for sd in SEEDS]
ROWS_OCC_PA = H.summarize_paired(DONE, OCC_KEYS, ARMS_OCC, "02_phase_a_l1fix", STEPS)
ROWS_OCC_7VS5 = H.summarize_paired(DONE, OCC_KEYS, ["10_dirb_core_5k", "13_dirb_core_7k"], "10_dirb_core_5k", STEPS)
for row in ROWS_OCC_PA:
    prec = row["gt_precision_pct"]
    ok = (not np.isnan(prec)) and (prec >= 99.8)
    print(
        f"  [OCC GATE] {row['variant']:22s}: precision={prec:.3f}% "
        f"(TP={row['gt_rel_tp']}, FP={row['gt_rel_fp']}, tot={row['gt_rel_tot']}) | PASS(>=99.8%)={ok}"
    )

H.export_results(
    OUT_DIR,
    "nb8b_occ_3seed",
    DONE,
    ROWS_OCC_PA,
    "02_phase_a_l1fix",
    caption="Direction B 3-Seed Occupancy Precision & 5K vs 7K Release Gate (3 Scenarios x 3 Seeds).",
    label="tab:nb8b_occ_3seed",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb8b_dirb_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb9_wave2_ood12() -> dict:
    md = (
        "# NB9: Direction B — Wave 2 Definitive OOD-12 Confirmation (24 Episodes, ~5.5h)\n\n"
        "- Scenarios: **IDENTICAL deterministic `OOD-12`** (`seeds 701..900`, `20 <= nz <= 65`, 12 unseen buildings x 30d) "
        "matching Phase A `nb6a/nb6b` for 1:1 pairing against `01_nmindui_orig`, `02_a0_null_001pa`, `04_alifeofavibecoder`, and `03_bma_v2_fixed`.\n"
        "- Arms (2 x 12 = 24 eps): `10_dirb_core_t1`, `11_dirb_full_t1`"
    )
    c3 = '''# ===================== CELL 3: OOD-12 REGISTRY & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META, OOD12_MANIFEST = H.build_ood12_scenarios(ROOT, OUT_DIR)
if SMOKE:
    SCENARIOS = SCENARIOS[:2]

ARMS = [
    "10_dirb_core_t1",
    "11_dirb_full_t1",
]
BASE_ARM = "10_dirb_core_t1"
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"OOD-12 Scenarios ({len(SCENARIOS)}): {SCENARIOS}")
print(f"Total jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb9_dirb_ood12_episodes.jsonl"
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
    "nb9_dirb_ood12",
    DONE,
    ROWS,
    BASE_ARM,
    caption="Direction B Wave 2 Definitive OOD-12 Evaluation (Core vs Full, Track 1, 30d).",
    label="tab:nb9_dirb_ood12",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb9_dirb_ood12_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_sub_regime_bma_v2() -> dict:
    md = (
        "# Submission: Phase A `05_regime_plus_bma_v2_m2slow` (`RegimeScaleAdaptive2StatePolicy`)\n\n"
        "Pure Kaggle competition submission combining `RegimeHBD` + `bma_v2_fixed` + isolated `m2_slow` occupancy observer "
        "(validated on OOD-12 beating `alifeofavibecoder` by `-0.84%`)."
    )
    c3 = '''# ===================== CELL 3: PRE-SUBMIT SMOKE SANITY CHECK =====================
SUB_KWARGS = {
    "observer_mode": "bma_2state",
    "legacy_v1": False,
    "occ_enabled": True,
    "occ_innov_source": "m2_slow",
}

if not IS_RERUN:
    import gc
    from smart_buildings import evaluate as ev
    from pillars_policy import SafePolicyWrapper
    from regime_hbd import RegimeScaleAdaptive2StatePolicy

    os.chdir(ROOT)
    smoke_scen = Path(ROOT) / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"
    env = ev.load_hybrid_environment(smoke_scen / "config.gin")
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, smoke_scen)
    pol = SafePolicyWrapper(RegimeScaleAdaptive2StatePolicy(meta, env.action_spec(), **SUB_KWARGS))
    tr.reset()
    obs = tr.last_obs
    for _ in range(5):
        raw_act = pol.get_action(obs)
        act = ev.validate_action(raw_act, env.action_spec())
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break
    print(f"[SMOKE OK] 5 steps completed cleanly | guarded_steps={pol.guarded_steps} | switches={pol.switches}")
    del tr, env, pol
    gc.collect()
'''
    c4 = '''# ===================== CELL 4: KAGGLE INFERENCE SERVER =====================
os.chdir(ORIG_CWD)
print(f"[INFER] Starting SmartBuildingsInferenceServer (RegimeScaleAdaptive2StatePolicy) with {SUB_KWARGS}", flush=True)

from kaggle_evaluation import smart_buildings_inference_server
from pillars_policy import SafeSubmissionMixin
from regime_hbd import RegimeScaleAdaptive2StatePolicy


class SubmissionPolicy(SafeSubmissionMixin, RegimeScaleAdaptive2StatePolicy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, **SUB_KWARGS)


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT)
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("sub_regime_bma_v2_out")),
            make_code_cell(embed_cell(include_harness=False)),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_sub_dirb_v1(c0_comf_w_per_k: float = 3514.0, lag_heat_enabled: bool = False) -> dict:
    md = (
        "# Submission: Direction B Full Track 1 (`DirectionBPolicy`, 0 CMA-ES)\n\n"
        "Pure Kaggle competition submission serving `SafeSubmissionMixin` + `DirectionBPolicy` "
        "(L1-Fix Joseph Selective-Channel MAP-RLS + Online Softmax BMA + L1b ACI Conformal/70W Margin "
        "+ L2-Inv `m2_slow` & Binomial Holiday/5K Release + L3a_v2 Vectorized Arrival-Aware Late-Start "
        "+ Attributed Physics Hygiene H1/H2, zero CMA-ES magic numbers)."
    )
    c3 = f'''# ===================== CELL 3: PRE-SUBMIT SMOKE SANITY CHECK =====================
SUB_KWARGS = {{
    "observer_mode": "bma_2state",
    "legacy_v1": False,
    "occ_enabled": True,
    "occ_innov_source": "m2_slow",
    "standby_floor_k": None,
    "l1_joseph_enabled": True,
    "lag_heat_enabled": {bool(lag_heat_enabled)!r},
    "aci_margin_enabled": True,
    "binomial_holiday_enabled": True,
    "occ_release_cold_k": 5.0,
    "late_start_v2_enabled": True,
    "c0_comf_w_per_k": {float(c0_comf_w_per_k)!r},
    "electric_weight_override": 2.20,
    "evening_trim_enabled": True,
    "night_flush_enabled": False,
}}

if not IS_RERUN:
    import gc
    from smart_buildings import evaluate as ev
    from pillars_policy import SafePolicyWrapper
    from direction_b_policy import DirectionBPolicy

    os.chdir(ROOT)
    smoke_scen = Path(ROOT) / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"
    env = ev.load_hybrid_environment(smoke_scen / "config.gin")
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, smoke_scen)
    pol = SafePolicyWrapper(DirectionBPolicy(meta, env.action_spec(), **SUB_KWARGS))
    tr.reset()
    obs = tr.last_obs
    for _ in range(5):
        raw_act = pol.get_action(obs)
        act = ev.validate_action(raw_act, env.action_spec())
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break
    print(f"[SMOKE OK] 5 steps completed cleanly | guarded_steps={{pol.guarded_steps}}")
    del tr, env, pol
    gc.collect()
'''
    c4 = '''# ===================== CELL 4: KAGGLE INFERENCE SERVER =====================
os.chdir(ORIG_CWD)
print(f"[INFER] Starting SmartBuildingsInferenceServer (DirectionBPolicy) with {SUB_KWARGS}", flush=True)

from kaggle_evaluation import smart_buildings_inference_server
from pillars_policy import SafeSubmissionMixin
from direction_b_policy import DirectionBPolicy


class SubmissionPolicy(SafeSubmissionMixin, DirectionBPolicy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, **SUB_KWARGS)


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT)
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("sub_dirb_v1_out")),
            make_code_cell(embed_cell(include_harness=False)),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb8c_l3a_v3_screen() -> dict:
    md = (
        "# NB8c: Direction B — L3a_v3 Fixed Late-Start + Track 2 277K Screen (35 Episodes, ~3.5h)\n\n"
        "- Scenarios: `NB4-6` + `building_0502/fairbanks_1` saturation canary (7 scenarios x 30d)\n"
        "- Arms (5 x 7 = 35 eps): `15_dirb_full_clean` (base), `16_dirb_l3a_v3_c10k`, "
        "`17_dirb_l3a_v3_c18k`, `18_dirb_l3a_v3_c30k`, `19_dirb_full_clean_277`"
    )
    c3 = '''# ===================== CELL 3: SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META = H.build_nb4_6_scenarios(ROOT, OUT_DIR, include_minneapolis=(not SMOKE))
if not SMOKE:
    s502_name, s502_dir, s502_meta = H.build_generated_seed_scenario(ROOT, OUT_DIR, seed=502, weather="fairbanks_1")
    SCENARIOS.append(s502_name)
    SCEN_DIRS[s502_name] = s502_dir
    SCEN_META[s502_name] = s502_meta
else:
    SCENARIOS = SCENARIOS[:2]

ARMS = [
    "15_dirb_full_clean",
    "16_dirb_l3a_v3_c10k",
    "17_dirb_l3a_v3_c18k",
    "18_dirb_l3a_v3_c30k",
    "19_dirb_full_clean_277",
]
BASE_ARM = "15_dirb_full_clean"
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"Scenarios ({len(SCENARIOS)}): {SCENARIOS}")
print(f"Total jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb8c_dirb_l3a_v3_episodes.jsonl"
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
    "nb8c_dirb_l3a_v3",
    DONE,
    ROWS,
    BASE_ARM,
    caption="Direction B L3a_v3 Fixed Late-Start & Track 2 277K Screen (NB4-6 + 0502).",
    label="tab:nb8c_dirb_l3a_v3",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb8c_dirb_l3a_v3_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb9b_clean_ood12() -> dict:
    md = (
        "# NB9b: Direction B — Definitive Clean OOD-12 Full Stack (`15_dirb_full_clean`, 12 Episodes, ~2.3h)\n\n"
        "- Scenarios: EXACT IDENTICAL `OOD-12` 30-day registry as Phase A `nb6a/nb6b/nb6c/nb6d`\n"
        "- Arm (1 x 12 = 12 eps): `15_dirb_full_clean` (Core + H1/H2/H3 Hygiene, 0 L3a, 0 CMA-ES)\n"
        "- Paired 1:1 offline against `nb6a/b/c/d` (`01_nmindui_orig`, `02_a0_null_001pa`, `03_bma_v2_fixed`, `04_alifeofavibecoder`) and `nb9c` (`14_dirb_core_clean`)."
    )
    c3 = '''# ===================== CELL 3: OOD-12 SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META, OOD12_MANIFEST = H.build_ood12_scenarios(ROOT, OUT_DIR)
if SMOKE:
    SCENARIOS = SCENARIOS[:2]
ARMS = ["15_dirb_full_clean"]
BASE_ARM = "15_dirb_full_clean"
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"OOD-12 Scenarios ({len(SCENARIOS)}): {SCENARIOS}")
print(f"Total jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb9b_dirb_clean_ood12_episodes.jsonl"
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
    "nb9b_dirb_clean_ood12",
    DONE,
    ROWS,
    BASE_ARM,
    caption=r"Direction B Full Clean Stack on OOD-12 (15\\_dirb\\_full\\_clean, 0 L3a, 0 CMA-ES).",
    label="tab:nb9b_dirb_clean_ood12",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb9b_dirb_clean_ood12_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb9c_core_ood12() -> dict:
    md = (
        "# NB9c: Direction B — Definitive Clean OOD-12 Pure ML/Control Core (`14_dirb_core_clean`, 12 Episodes, ~2.3h)\n\n"
        "- Scenarios: EXACT IDENTICAL `OOD-12` 30-day registry as Phase A `nb6a/nb6b/nb6c/nb6d` and `nb9b`\n"
        "- Arm (1 x 12 = 12 eps): `14_dirb_core_clean` (Pure Core ML/Control: L1-Fix + BMA + L1b ACI + L2ab 5K + m2_slow, 0 Hygiene, 0 L3a, 0 CMA-ES)"
    )
    c3 = '''# ===================== CELL 3: OOD-12 SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META, OOD12_MANIFEST = H.build_ood12_scenarios(ROOT, OUT_DIR)
if SMOKE:
    SCENARIOS = SCENARIOS[:2]
ARMS = ["14_dirb_core_clean"]
BASE_ARM = "14_dirb_core_clean"
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"OOD-12 Scenarios ({len(SCENARIOS)}): {SCENARIOS}")
print(f"Total jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb9c_dirb_core_ood12_episodes.jsonl"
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
    "nb9c_dirb_core_ood12",
    DONE,
    ROWS,
    BASE_ARM,
    caption=r"Direction B Pure ML/Control Core on OOD-12 (14\\_dirb\\_core\\_clean, 0 Hygiene, 0 L3a, 0 CMA-ES).",
    label="tab:nb9c_dirb_core_ood12",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb9c_dirb_core_ood12_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb10a_final_gates_p1() -> dict:
    md = (
        "# NB10a Part 1: Final Report Gates — 3-Seed Occupancy + Stress-6 First Half (15 Episodes, ~2.5h)\n\n"
        "- **Block 1 (3-Seed Occupancy Precision Gate, 9 eps):** `{fairbanks_1, denver_2, singapore_7}` x "
        "seeds `(17321, 2026, 99991)` on `15_dirb_full_clean` (`>= 99.8%` precision gate, paired against `nb5b`/`nb8b`).\n"
        "- **Block 2 (Stress-6 First 3 Extreme-Scale Unseen Buildings, 6 eps):** `STRESS_SCENS[:3]` x "
        "`{01_nmindui_orig, 15_dirb_full_clean}` (paired 1:1 with `nb10a_p2` on `dusk0068`)."
    )
    c3 = '''# ===================== CELL 3: SCENARIOS & JOBS =====================
import hashlib as _hl

SCEN_DIRS = {}
SCEN_META = {}

# Block 1: 3-Seed Occupancy Precision Gate on 15_dirb_full_clean
OCC_SCENS = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_8/singapore_7",
]
if SMOKE:
    OCC_SCENS = OCC_SCENS[:2]

for s in OCC_SCENS:
    SCEN_DIRS[s] = H.resolve_shipped_scenario_dir(ROOT, s)
    b = s.split("/")[0]
    byaml = Path(ROOT) / "smart_buildings" / "buildings" / f"{b}.yaml"
    SCEN_META[s] = {
        "nz": 54 if "train_4" in b else 35,
        "yaml_sha256": _hl.sha256(byaml.read_bytes()).hexdigest()[:12] if byaml.exists() else "shipped",
    }

SEEDS = [17321, 2026, 99991] if not SMOKE else [17321]

# Block 2: Deterministic Stress-6 (first 3 scenarios)
STRESS_ALL, stress_dirs, stress_meta, STRESS6_MANIFEST = H.build_stress6_scenarios(ROOT, OUT_DIR)
STRESS_P1 = STRESS_ALL[:3] if not SMOKE else STRESS_ALL[:1]
for s in STRESS_P1:
    SCEN_DIRS[s] = stress_dirs[s]
    SCEN_META[s] = stress_meta[s]

JOBS = []
for s in OCC_SCENS:
    for sd in SEEDS:
        JOBS.append((s, "15_dirb_full_clean", sd, STEPS))
for s in STRESS_P1:
    for arm in ("01_nmindui_orig", "15_dirb_full_clean"):
        JOBS.append((s, arm, 17321, STEPS))

print(f"Block 1 (3-seed occ): {len(OCC_SCENS)*len(SEEDS)} jobs | Block 2 (Stress-6 P1): {len(STRESS_P1)*2} jobs | Total: {len(JOBS)}")
print(f"Stress-6 All (6): {STRESS_ALL}")
print(f"Stress-6 P1  ({len(STRESS_P1)}): {STRESS_P1}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb10a_p1_episodes.jsonl"
DONE = H.run_jobs(
    ROOT,
    SCEN_DIRS,
    SCEN_META,
    JSONL_PATH,
    JOBS,
    base_variant="01_nmindui_orig",
    workers=WORKERS,
    nb_start=NB_START,
    time_budget_hours=TIME_BUDGET_HOURS,
)

print("\\n--- BLOCK 1: 3-SEED OCCUPANCY PRECISION GATE (15_dirb_full_clean) ---")
OCC_KEYS = [(s, sd) for s in OCC_SCENS for sd in SEEDS]
ROWS_OCC = H.summarize_paired(DONE, OCC_KEYS, ["15_dirb_full_clean"], "15_dirb_full_clean", STEPS)
for row in ROWS_OCC:
    prec = row["gt_precision_pct"]
    ok = (not np.isnan(prec)) and (prec >= 99.8)
    print(
        f"  [OCC GATE] {row['variant']:22s}: precision={prec:.3f}% "
        f"(TP={row['gt_rel_tp']}, FP={row['gt_rel_fp']}, tot={row['gt_rel_tot']}) | PASS(>=99.8%)={ok}"
    )
H.export_results(
    OUT_DIR,
    "nb10a_p1_occ3seed",
    DONE,
    ROWS_OCC,
    "15_dirb_full_clean",
    caption="Direction B Final Clean Stack 3-Seed Occupancy Precision Gate (3 Scenarios x 3 Seeds).",
    label="tab:nb10a_p1_occ3seed",
)

print("\\n--- BLOCK 2: STRESS-6 PART 1 (01_nmindui_orig vs 15_dirb_full_clean) ---")
STRESS_KEYS_P1 = [(s, 17321) for s in STRESS_P1]
ROWS_S1 = H.summarize_paired(DONE, STRESS_KEYS_P1, ["01_nmindui_orig", "15_dirb_full_clean"], "01_nmindui_orig", STEPS)
H.export_results(
    OUT_DIR,
    "nb10a_p1_stress3",
    DONE,
    ROWS_S1,
    "01_nmindui_orig",
    caption="Direction B Stress-6 Part 1 (First 3 Extreme-Scale Unseen Buildings, 30d).",
    label="tab:nb10a_p1_stress3",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb10a_p1_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb10a_final_gates_p2() -> dict:
    md = (
        "# NB10a Part 2: Final Report Gates — Stress-6 Second Half + alifeofavibecoder Baseline (12 Episodes, ~2.8h)\n\n"
        "- **Block 1 (`04_alifeofavibecoder` on ALL 6 Stress-6 scenarios, 6 eps):** 1:1 identical `stress6_manifest.json` as Part 1.\n"
        "- **Block 2 (Stress-6 Last 3 scenarios, 6 eps):** `STRESS_SCENS[3:]` x `{01_nmindui_orig, 15_dirb_full_clean}`.\n"
        "- Combined with `nb10a_p1` gives full 18-episode Stress-6 (`01_nmindui_orig` vs `04_alifeofavibecoder` vs `15_dirb_full_clean`)."
    )
    c3 = '''# ===================== CELL 3: STRESS-6 SCENARIOS & JOBS =====================
STRESS_ALL, SCEN_DIRS, SCEN_META, STRESS6_MANIFEST = H.build_stress6_scenarios(ROOT, OUT_DIR)
if SMOKE:
    STRESS_ALIFE = STRESS_ALL[:1]
    STRESS_P2 = STRESS_ALL[:1]
else:
    STRESS_ALIFE = STRESS_ALL
    STRESS_P2 = STRESS_ALL[3:]

JOBS = []
for s in STRESS_ALIFE:
    JOBS.append((s, "04_alifeofavibecoder", 17321, STEPS))
for s in STRESS_P2:
    for arm in ("01_nmindui_orig", "15_dirb_full_clean"):
        JOBS.append((s, arm, 17321, STEPS))

print(f"Stress-6 All ({len(STRESS_ALL)}): {STRESS_ALL}")
print(f"Block 1 (alife x {len(STRESS_ALIFE)}) + Block 2 (nmindui+dirb x {len(STRESS_P2)}) = {len(JOBS)} jobs")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb10a_p2_episodes.jsonl"
DONE = H.run_jobs(
    ROOT,
    SCEN_DIRS,
    SCEN_META,
    JSONL_PATH,
    JOBS,
    base_variant="01_nmindui_orig",
    workers=WORKERS,
    nb_start=NB_START,
    time_budget_hours=TIME_BUDGET_HOURS,
)

print("\\n--- BLOCK 1: 04_alifeofavibecoder ON ALL 6 STRESS-6 BUILDINGS ---")
KEYS_ALIFE = [(s, 17321) for s in STRESS_ALIFE]
ROWS_ALIFE = H.summarize_paired(DONE, KEYS_ALIFE, ["04_alifeofavibecoder"], "04_alifeofavibecoder", STEPS)
H.export_results(
    OUT_DIR,
    "nb10a_p2_stress_alife6",
    DONE,
    ROWS_ALIFE,
    "04_alifeofavibecoder",
    caption="alifeofavibecoder Baseline on Full Stress-6 Extreme-Scale Unseen Buildings (30d).",
    label="tab:nb10a_p2_stress_alife6",
)

print("\\n--- BLOCK 2: STRESS-6 PART 2 PAIRED (01_nmindui_orig vs 04_alifeofavibecoder vs 15_dirb_full_clean) ---")
KEYS_P2 = [(s, 17321) for s in STRESS_P2]
ROWS_P2 = H.summarize_paired(
    DONE, KEYS_P2, ["01_nmindui_orig", "04_alifeofavibecoder", "15_dirb_full_clean"], "01_nmindui_orig", STEPS
)
H.export_results(
    OUT_DIR,
    "nb10a_p2_stress3",
    DONE,
    ROWS_P2,
    "01_nmindui_orig",
    caption="Direction B Stress-6 Part 2 (Last 3 Extreme-Scale Unseen Buildings, 30d).",
    label="tab:nb10a_p2_stress3",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb10a_p2_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


V4_GROUPS = {
    "a": ["25_dirb_v3_combo", "27_v4_cool15", "28_v4_oar"],
    "b": ["25_dirb_v3_combo", "29_v4_hp090", "30_v4_c20k"],
    "c": ["25_dirb_v3_combo", "31_v4_combo"],
}


def build_nb11a_v3_screen(part: int, *, v4_group=None) -> dict:
    if v4_group is not None:
        arms = V4_GROUPS[v4_group]
        prefix = f"nb13{v4_group}"
        out_name = prefix + "_out"
        title = f"# Direction B v4 paired screen {v4_group}\n\n"
    elif part == 1:
        arms = ["20_l3a_v3_fix_c30k", "21_l3a_v3_fix_c45k", "22_plus_occ_hp080"]
        out_name = "nb11a_p1_out"
        prefix = "nb11a_p1"
        title = "# NB11a Part 1: Direction B v3 LB Push Screen — L3a_v3_fixed (C30k/C45k) & High-Pass m2_slow (21 eps, ~2.0h)\n\n"
    else:
        arms = ["23_plus_aci_a007", "24_plus_oar_water", "25_dirb_v3_combo"]
        out_name = "nb11a_p2_out"
        prefix = "nb11a_p2"
        title = "# NB11a Part 2: Direction B v3 LB Push Screen — ACI a=0.07, ASHRAE G36 OAR Water & v3 Combo (21 eps, ~2.0h)\n\n"
    md = title + f"- Scenarios: `NB4-6` + `building_0502/fairbanks_1` (7 scenarios x 30d)\n- Arms: {arms}"
    c3 = f'''# ===================== CELL 3: SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META = H.build_nb4_6_scenarios(ROOT, OUT_DIR, include_minneapolis=(not SMOKE))
if not SMOKE:
    s502_name, s502_dir, s502_meta = H.build_generated_seed_scenario(ROOT, OUT_DIR, seed=502, weather="fairbanks_1")
    SCENARIOS.append(s502_name)
    SCEN_DIRS[s502_name] = s502_dir
    SCEN_META[s502_name] = s502_meta
else:
    SCENARIOS = SCENARIOS[:2]

ARMS = {arms!r}
BASE_ARM = ARMS[0]
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"Scenarios ({{len(SCENARIOS)}}): {{SCENARIOS}}")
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
H.export_results(
    OUT_DIR,
    "{prefix}",
    DONE,
    ROWS,
    BASE_ARM,
    caption="Direction B {prefix} on NB4-6 + 0502 (30d).",
    label="tab:{prefix}",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell(out_name, default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb11_ood12_arm(arm: str, tag: str) -> dict:
    md = (
        f"# NB11 {tag}: Direction B v3 OOD-12 Confirmation (`{arm}`, 12 Episodes, ~2.2h)\n\n"
        f"- Scenarios: EXACT IDENTICAL `OOD-12` 30-day registry as `nb6a-d`, `nb9b`, `nb9c`\n"
        f"- Arm: `{arm}` (1:1 paired against `15_dirb_full_clean`, `04_alifeofavibecoder`, `01_nmindui_orig`)"
    )
    c3 = f'''# ===================== CELL 3: OOD-12 SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META, OOD12_MANIFEST = H.build_ood12_scenarios(ROOT, OUT_DIR)
if SMOKE:
    SCENARIOS = SCENARIOS[:2]
ARMS = [{arm!r}]
BASE_ARM = {arm!r}
OCC_SEED = 17321
JOBS = [(s, arm, OCC_SEED, STEPS) for s in SCENARIOS for arm in ARMS]
print(f"OOD-12 Scenarios ({{len(SCENARIOS)}}): {{SCENARIOS}}")
print(f"Total jobs: {{len(JOBS)}}")
'''
    c4 = f'''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "{tag}_episodes.jsonl"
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
    "{tag}",
    DONE,
    ROWS,
    BASE_ARM,
    caption="Direction B v3 OOD-12 Confirmation ({tag}, 30d).",
    label="tab:{tag}",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell(f"{tag}_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb11c_occ3seed_hp() -> dict:
    md = (
        "# NB11c: 3-Seed Occupancy Precision Gate for High-Pass m2_slow (`22_plus_occ_hp080`, 9 Episodes, ~1.2h)\n\n"
        "- Scenarios: `{fairbanks_1, denver_2, singapore_7}` x seeds `(17321, 2026, 99991)` = 9 eps\n"
        "- Strict gate: `Precision >= 99.8%` vs `15_dirb_full_clean` (`99.937%`, `28.56%` recall)."
    )
    c3 = '''# ===================== CELL 3: 3-SEED OCCUPANCY SCENARIOS =====================
import hashlib as _hl

OCC_SCENS = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_8/singapore_7",
]
if SMOKE:
    OCC_SCENS = OCC_SCENS[:2]

SCEN_DIRS = {}
SCEN_META = {}
for s in OCC_SCENS:
    SCEN_DIRS[s] = H.resolve_shipped_scenario_dir(ROOT, s)
    b = s.split("/")[0]
    byaml = Path(ROOT) / "smart_buildings" / "buildings" / f"{b}.yaml"
    SCEN_META[s] = {
        "nz": 54 if "train_4" in b else 35,
        "yaml_sha256": _hl.sha256(byaml.read_bytes()).hexdigest()[:12] if byaml.exists() else "shipped",
    }

SEEDS = [17321, 2026, 99991] if not SMOKE else [17321]
ARMS = ["22_plus_occ_hp080"]
BASE_ARM = "22_plus_occ_hp080"
JOBS = [(s, "22_plus_occ_hp080", sd, STEPS) for s in OCC_SCENS for sd in SEEDS]
print(f"Total 3-seed jobs: {len(JOBS)}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb11c_occ3seed_hp_episodes.jsonl"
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
OCC_KEYS = [(s, sd) for s in OCC_SCENS for sd in SEEDS]
ROWS = H.summarize_paired(DONE, OCC_KEYS, ARMS, BASE_ARM, STEPS)
for row in ROWS:
    prec = row["gt_precision_pct"]
    ok = (not np.isnan(prec)) and (prec >= 99.8)
    print(
        f"  [OCC GATE] {row['variant']:22s}: precision={prec:.3f}% "
        f"(TP={row['gt_rel_tp']}, FP={row['gt_rel_fp']}, tot={row['gt_rel_tot']}) | PASS(>=99.8%)={ok}"
    )
H.export_results(
    OUT_DIR,
    "nb11c_occ3seed_hp",
    DONE,
    ROWS,
    BASE_ARM,
    caption="3-Seed Occupancy Precision Gate for High-Pass m2_slow (alpha=0.80).",
    label="tab:nb11c_occ3seed_hp",
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb11c_occ3seed_hp_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb12a_v3_stress6_occ3seed() -> dict:
    md = (
        "# NB12a: Direction B v3 Final Gates — Stress-6 + 3-Seed Occupancy (`25_dirb_v3_combo`, 15 Episodes, ~2.5h)\n\n"
        "- **Block 1 (Stress-6, 6 eps):** EXACT IDENTICAL `stress6_manifest.json` as `nb10a_p1/p2` for 1:1 pairing vs `01_nmindui_orig`, `04_alifeofavibecoder`, and `15_dirb_full_clean`.\n"
        "- **Block 2 (3-Seed Occ Precision Gate, 9 eps):** `{fairbanks_1, denver_2, singapore_7}` x `(17321, 2026, 99991)` on `25_dirb_v3_combo`."
    )
    c3 = '''# ===================== CELL 3: STRESS-6 + 3-SEED OCC JOBS =====================
import hashlib as _hl

SCEN_DIRS = {}
SCEN_META = {}

STRESS_ALL, stress_dirs, stress_meta, STRESS6_MANIFEST = H.build_stress6_scenarios(ROOT, OUT_DIR)
if SMOKE:
    STRESS_ALL = STRESS_ALL[:1]
for s in STRESS_ALL:
    SCEN_DIRS[s] = stress_dirs[s]
    SCEN_META[s] = stress_meta[s]

OCC_SCENS = [
    "building_train_1/fairbanks_1",
    "building_train_4/denver_2",
    "building_train_8/singapore_7",
]
if SMOKE:
    OCC_SCENS = OCC_SCENS[:2]
for s in OCC_SCENS:
    SCEN_DIRS[s] = H.resolve_shipped_scenario_dir(ROOT, s)
    b = s.split("/")[0]
    byaml = Path(ROOT) / "smart_buildings" / "buildings" / f"{b}.yaml"
    SCEN_META[s] = {
        "nz": 54 if "train_4" in b else 35,
        "yaml_sha256": _hl.sha256(byaml.read_bytes()).hexdigest()[:12] if byaml.exists() else "shipped",
    }

SEEDS = [17321, 2026, 99991] if not SMOKE else [17321]
JOBS = [(s, "25_dirb_v3_combo", 17321, STEPS) for s in STRESS_ALL]
for s in OCC_SCENS:
    for sd in SEEDS:
        JOBS.append((s, "25_dirb_v3_combo", sd, STEPS))
print(f"Stress-6 ({len(STRESS_ALL)}) + 3-Seed Occ ({len(OCC_SCENS)*len(SEEDS)}) = {len(JOBS)} jobs")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb12a_v3_final_gates_episodes.jsonl"
DONE = H.run_jobs(
    ROOT,
    SCEN_DIRS,
    SCEN_META,
    JSONL_PATH,
    JOBS,
    base_variant="25_dirb_v3_combo",
    workers=WORKERS,
    nb_start=NB_START,
    time_budget_hours=TIME_BUDGET_HOURS,
)
ROWS_S6 = H.summarize_paired(DONE, [(s, 17321) for s in STRESS_ALL], ["25_dirb_v3_combo"], "25_dirb_v3_combo", STEPS)
H.export_results(OUT_DIR, "nb12a_v3_stress6", DONE, ROWS_S6, "25_dirb_v3_combo", "Direction B v3 Combo on Stress-6.", "tab:nb12a_v3_stress6")

OCC_KEYS = [(s, sd) for s in OCC_SCENS for sd in SEEDS]
ROWS_OCC = H.summarize_paired(DONE, OCC_KEYS, ["25_dirb_v3_combo"], "25_dirb_v3_combo", STEPS)
for row in ROWS_OCC:
    prec = row["gt_precision_pct"]
    print(f"  [OCC GATE v3] precision={prec:.3f}% (TP={row['gt_rel_tp']}, FP={row['gt_rel_fp']}) | PASS(>=99.8%)={prec >= 99.8}")
H.export_results(OUT_DIR, "nb12a_v3_occ3seed", DONE, ROWS_OCC, "25_dirb_v3_combo", "Direction B v3 Combo 3-Seed Occ Gate.", "tab:nb12a_v3_occ3seed")
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb12a_v3_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_nb12b_v3_track2_277() -> dict:
    md = (
        "# NB12b: Direction B v3 Track 2 Compliant (`26_dirb_v3_combo_277`, >=277.15 K, 7 Episodes, ~1.2h)\n\n"
        "- Scenarios: `NB4-6` + `building_0502/fairbanks_1` (7 scenarios x 30d)\n"
        "- Arm: `26_dirb_v3_combo_277` (Track 2 freeze-safe `standby_floor_k=277.15 K` version of `25_dirb_v3_combo`)"
    )
    c3 = '''# ===================== CELL 3: SCENARIOS & ARMS =====================
SCENARIOS, SCEN_DIRS, SCEN_META = H.build_nb4_6_scenarios(ROOT, OUT_DIR, include_minneapolis=(not SMOKE))
if not SMOKE:
    s502_name, s502_dir, s502_meta = H.build_generated_seed_scenario(ROOT, OUT_DIR, seed=502, weather="fairbanks_1")
    SCENARIOS.append(s502_name)
    SCEN_DIRS[s502_name] = s502_dir
    SCEN_META[s502_name] = s502_meta
else:
    SCENARIOS = SCENARIOS[:2]
ARMS = ["26_dirb_v3_combo_277"]
BASE_ARM = "26_dirb_v3_combo_277"
JOBS = [(s, BASE_ARM, 17321, STEPS) for s in SCENARIOS]
print(f"Track 2 v3 scenarios ({len(SCENARIOS)}): {SCENARIOS}")
'''
    c4 = '''# ===================== CELL 4: RUN & REPORT =====================
JSONL_PATH = OUT_DIR / "nb12b_v3_track2_episodes.jsonl"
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
ROWS = H.summarize_paired(DONE, [(s, 17321) for s in SCENARIOS], ARMS, BASE_ARM, STEPS)
H.export_results(OUT_DIR, "nb12b_v3_track2", DONE, ROWS, BASE_ARM, "Direction B v3 Track 2 Compliant (>=277.15 K).", "tab:nb12b_v3_track2")
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("nb12b_v3_out", default_steps=8640, default_budget_h="7.5")),
            make_code_cell(embed_cell()),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_sub_dirb_v3_final(*, v4=False) -> dict:
    md = (
        "# Submission: Direction B v3 Unified 3-Pillar Grand-Slam (`25_dirb_v3_combo`, 0 CMA-ES)\n\n"
        "Pure Kaggle competition submission serving the **12/12 UNDEFEATED OOD-12 (`-5.50%` vs `nmindui_orig`, `-5.96%` vs `alifeofavibecoder`, `-3.60%` vs `Sub #2 0.00941`)** "
        "and **7/7 UNDEFEATED NB4-6 + `0502` (`-2.94%` / `-2.19%`)** unified 3-pillar stack:\n"
        "- **Pillar 1:** `L1-Fix` Joseph Selective-Channel MAP-RLS + Online Softmax BMA + `L1b` Online ACI Conformal/70W Directional Margin\n"
        "- **Pillar 2:** `L2-Inv` Decoupled High-Pass Shadow `m2_slow` (`alpha=0.80`, `99.97%` 3-seed Precision, `40.8%` Recall, `SNR=23.4`) + Exact Binomial Holiday + `5.0 K` Cliff-Bounded Release\n"
        "- **Pillar 3:** `L3a_v3_fixed` Per-AHU Vectorized Arrival-Aware Minimum-Expected-Reward Late-Start (`C_0=30000`, PR #2 tank inertia, bit-exact cooling fallback)\n"
        "- **Attributed Physics Hygiene:** `H1` (`ELEC_W=2.20`) + `H2` (`18:55` trim) + `H3` (guarded per-zone Night Flush). **ZERO CMA-ES.**"
    )
    c3 = '''# ===================== CELL 3: PRE-SUBMIT SMOKE SANITY CHECK =====================
SUB_KWARGS = {
    "observer_mode": "bma_2state",
    "legacy_v1": False,
    "occ_enabled": True,
    "occ_innov_source": "m2_slow",
    "standby_floor_k": None,
    "l1_joseph_enabled": True,
    "lag_heat_enabled": False,
    "aci_margin_enabled": True,
    "binomial_holiday_enabled": True,
    "occ_release_cold_k": 5.0,
    "occ_slow_disturbance_rate": 0.80,
    "late_start_v2_enabled": True,
    "c0_comf_w_per_k": 30000.0,
    "electric_weight_override": 2.20,
    "evening_trim_enabled": True,
    "night_flush_enabled": True,
}

if not IS_RERUN:
    import gc
    from smart_buildings import evaluate as ev
    from pillars_policy import SafePolicyWrapper
    from direction_b_policy import DirectionBPolicy

    os.chdir(ROOT)
    smoke_scen = Path(ROOT) / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"
    env = ev.load_hybrid_environment(smoke_scen / "config.gin")
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, smoke_scen)
    pol = SafePolicyWrapper(DirectionBPolicy(meta, env.action_spec(), **SUB_KWARGS))
    tr.reset()
    obs = tr.last_obs
    for _ in range(5):
        raw_act = pol.get_action(obs)
        act = ev.validate_action(raw_act, env.action_spec())
        obs, _, term, trunc, _ = tr.step(act)
        if term or trunc:
            break
    print(f"[SMOKE OK] 5 steps completed cleanly | guarded_steps={pol.guarded_steps} | slow_rate={pol.inner._SLOW_DISTURBANCE_RATE} | c0={pol.inner.c0_comf_w_per_k}")
    del tr, env, pol
    gc.collect()
'''
    c4 = '''# ===================== CELL 4: KAGGLE INFERENCE SERVER =====================
os.chdir(ORIG_CWD)
print(f"[INFER] Starting SmartBuildingsInferenceServer (DirectionBPolicy v3 Final) with {SUB_KWARGS}", flush=True)

from kaggle_evaluation import smart_buildings_inference_server
from pillars_policy import SafeSubmissionMixin
from direction_b_policy import DirectionBPolicy


class SubmissionPolicy(SafeSubmissionMixin, DirectionBPolicy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, **SUB_KWARGS)


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT)
)
'''
    if v4:
        md = "# Direction B v4 submission: 31_v4_combo\n\nExploratory cooling trim, hot water reset and occupancy filter (0.90)."
        c3 = c3.replace("if not IS_RERUN:", """SUB_KWARGS.update(occ_slow_disturbance_rate=0.90, cooling_trim_steps=3, hot_water_oar_enabled=True)
if not IS_RERUN:""").replace('    print(f"[SMOKE OK]', '    assert pol.guarded_steps == 0\n    print(f"[SMOKE OK]')
        c4 = c4.replace("v3 Final", "v4 combo")
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("sub_dirb_v4_combo_out" if v4 else "sub_dirb_v3_final_out")),
            make_code_cell(embed_cell(include_harness=False)),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


def build_sub_dirb_v2_clean() -> dict:
    md = (
        "# Submission: Direction B v2 Clean Grand-Slam (`15_dirb_full_clean`, 0 CMA-ES)\n\n"
        "Pure Kaggle competition submission serving ONLY the 5 modules that passed Wave 1 `nb8a` with ZERO losses: "
        "`L1-Fix` Joseph Selective-Channel MAP-RLS + Online Softmax BMA + `L1b` Online ACI Conformal/70W Margin "
        "+ `L2-Inv` `m2_slow` & Binomial Holiday/5K Release + Attributed Physics Hygiene `H1` (`ELEC_W=2.20`) "
        "+ `H2` (`18:55` trim) + `H3` (guarded per-zone Night Flush). Zero `L3a`, zero `L1a`, zero CMA-ES."
    )
    c3 = '''# ===================== CELL 3: PRE-SUBMIT SMOKE SANITY CHECK =====================
SUB_KWARGS = {
    "observer_mode": "bma_2state",
    "legacy_v1": False,
    "occ_enabled": True,
    "occ_innov_source": "m2_slow",
    "standby_floor_k": None,
    "l1_joseph_enabled": True,
    "lag_heat_enabled": False,
    "aci_margin_enabled": True,
    "binomial_holiday_enabled": True,
    "occ_release_cold_k": 5.0,
    "late_start_v2_enabled": False,
    "electric_weight_override": 2.20,
    "evening_trim_enabled": True,
    "night_flush_enabled": True,
}

if not IS_RERUN:
    import gc
    from smart_buildings import evaluate as ev
    from pillars_policy import SafePolicyWrapper
    from direction_b_policy import DirectionBPolicy

    os.chdir(ROOT)
    smoke_scen = Path(ROOT) / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"
    env = ev.load_hybrid_environment(smoke_scen / "config.gin")
    tr = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, smoke_scen)
    pol = SafePolicyWrapper(DirectionBPolicy(meta, env.action_spec(), **SUB_KWARGS))
    tr.reset()
    obs = tr.last_obs
    for _ in range(5):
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
print(f"[INFER] Starting SmartBuildingsInferenceServer (DirectionBPolicy v2 Clean) with {SUB_KWARGS}", flush=True)

from kaggle_evaluation import smart_buildings_inference_server
from pillars_policy import SafeSubmissionMixin
from direction_b_policy import DirectionBPolicy


class SubmissionPolicy(SafeSubmissionMixin, DirectionBPolicy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec, **SUB_KWARGS)


smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT)
)
'''
    return make_notebook(
        [
            make_md_cell(md),
            make_code_cell(bootstrap_cell("sub_dirb_v2_clean_out")),
            make_code_cell(embed_cell(include_harness=False)),
            make_code_cell(c3),
            make_code_cell(c4),
        ]
    )


SPECS = [
    (
        "nb7_dirb_wave0_probes.ipynb",
        "dirb_wave0_probes",
        "dathoang2006/sb-nb7-dirb-wave0-probes",
        "sb-nb7-dirb-wave0-probes",
        build_nb7_wave0_probes(),
    ),
    (
        "nb8a_dirb_wave1_screen_nb4_6.ipynb",
        "dirb_wave1_screen_nb4_6",
        "dathoang2006/sb-nb8a-dirb-wave1-screen-nb4-6",
        "sb-nb8a-dirb-wave1-screen-nb4-6",
        build_nb8a_wave1_screen(),
    ),
    (
        "nb8b_dirb_wave1_canary_occ3seed.ipynb",
        "dirb_wave1_canary_occ3seed",
        "dathoang2006/sb-nb8b-dirb-wave1-canary-occ3seed",
        "sb-nb8b-dirb-wave1-canary-occ3seed",
        build_nb8b_wave1_canary_occ3seed(),
    ),
    (
        "nb8c_dirb_l3a_v3_screen.ipynb",
        "dirb_l3a_v3_screen",
        "dathoang2006/sb-nb8c-dirb-l3a-v3-screen",
        "sb-nb8c-dirb-l3a-v3-screen",
        build_nb8c_l3a_v3_screen(),
    ),
    (
        "nb9_dirb_wave2_ood12.ipynb",
        "dirb_wave2_ood12",
        "dathoang2006/sb-nb9-dirb-wave2-ood12",
        "sb-nb9-dirb-wave2-ood12",
        build_nb9_wave2_ood12(),
    ),
    (
        "nb9_dirb_wave2_ood12.ipynb",
        "dirb_wave2_ood12_dusk",
        "dusk0068/sb-nb9-dirb-wave2-ood12",
        "sb-nb9-dirb-wave2-ood12",
        build_nb9_wave2_ood12(),
    ),
    (
        "nb9b_dirb_clean_ood12.ipynb",
        "dirb_clean_ood12",
        "dathoang2006/sb-nb9b-dirb-clean-ood12",
        "sb-nb9b-dirb-clean-ood12",
        build_nb9b_clean_ood12(),
    ),
    (
        "nb9c_dirb_core_ood12.ipynb",
        "dirb_core_ood12",
        "dathoang2006/sb-nb9c-dirb-core-ood12",
        "sb-nb9c-dirb-core-ood12",
        build_nb9c_core_ood12(),
    ),
    (
        "nb10a_dirb_final_gates_p1.ipynb",
        "dirb_final_gates_p1",
        "dathoang2006/sb-nb10a-dirb-final-gates-p1",
        "sb-nb10a-dirb-final-gates-p1",
        build_nb10a_final_gates_p1(),
    ),
    (
        "nb10a_dirb_final_gates_p2.ipynb",
        "dirb_final_gates_p2_dusk",
        "dusk0068/sb-nb10a-dirb-final-gates-p2",
        "sb-nb10a-dirb-final-gates-p2",
        build_nb10a_final_gates_p2(),
    ),
    (
        "nb11a_dirb_v3_screen_p1.ipynb",
        "dirb_v3_screen_p1",
        "dathoang2006/sb-nb11a-dirb-v3-screen-p1",
        "sb-nb11a-dirb-v3-screen-p1",
        build_nb11a_v3_screen(1),
    ),
    (
        "nb11a_dirb_v3_screen_p2.ipynb",
        "dirb_v3_screen_p2",
        "dathoang2006/sb-nb11a-dirb-v3-screen-p2",
        "sb-nb11a-dirb-v3-screen-p2",
        build_nb11a_v3_screen(2),
    ),
    (
        "nb11b_dirb_v3_ood12_l3a.ipynb",
        "dirb_v3_ood12_l3a",
        "dathoang2006/sb-nb11b-dirb-v3-ood12-l3a",
        "sb-nb11b-dirb-v3-ood12-l3a",
        build_nb11_ood12_arm("20_l3a_v3_fix_c30k", "nb11b_ood12_l3a"),
    ),
    (
        "nb11d_dirb_v3_ood12_combo.ipynb",
        "dirb_v3_ood12_combo",
        "dathoang2006/sb-nb11d-dirb-v3-ood12-combo",
        "sb-nb11d-dirb-v3-ood12-combo",
        build_nb11_ood12_arm("25_dirb_v3_combo", "nb11d_ood12_combo"),
    ),
    (
        "nb11c_dirb_v3_occ3seed_hp.ipynb",
        "dirb_v3_occ3seed_hp_dusk",
        "dusk0068/sb-nb11c-dirb-v3-occ3seed-hp",
        "sb-nb11c-dirb-v3-occ3seed-hp",
        build_nb11c_occ3seed_hp(),
    ),
    (
        "nb_sub_regime_bma_v2.ipynb",
        "sub_regime_bma_v2",
        "dathoang2006/sb-sub-regime-bma-v2",
        "sb-sub-regime-bma-v2",
        build_sub_regime_bma_v2(),
    ),
    (
        "nb_sub_dirb_v1.ipynb",
        "sub_dirb_v1",
        "dathoang2006/sb-sub-dirb-v1",
        "sb-sub-dirb-v1",
        build_sub_dirb_v1(),
    ),
    (
        "nb_sub_dirb_v2_clean.ipynb",
        "sub_dirb_v2_clean",
        "dathoang2006/sb-sub-dirb-v2-clean",
        "sb-sub-dirb-v2-clean",
        build_sub_dirb_v2_clean(),
    ),
    (
        "nb_sub_dirb_v3_final.ipynb",
        "sub_dirb_v3_final",
        "dathoang2006/sb-sub-dirb-v3-final",
        "sb-sub-dirb-v3-final",
        build_sub_dirb_v3_final(),
    ),
    (
        "nb12a_dirb_v3_stress6_occ3seed.ipynb",
        "dirb_v3_stress6_occ3seed",
        "dathoang2006/sb-nb12a-dirb-v3-stress6-occ3seed",
        "sb-nb12a-dirb-v3-stress6-occ3seed",
        build_nb12a_v3_stress6_occ3seed(),
    ),
    (
        "nb12b_dirb_v3_track2_277.ipynb",
        "dirb_v3_track2_277_dusk",
        "dusk0068/sb-nb12b-dirb-v3-track2-277",
        "sb-nb12b-dirb-v3-track2-277",
        build_nb12b_v3_track2_277(),
    ),
]


def v4_submission_specs():
    slug = "sb-sub-dirb-v4-combo"
    yield ("nb_sub_dirb_v4_combo.ipynb", "sub_dirb_v4_combo", f"dathoang2006/{slug}",
           slug, build_sub_dirb_v3_final(v4=True))


def v4_specs():
    for group in V4_GROUPS:
        slug = f"sb-nb13{group}-dirb-v4-screen"
        yield (f"nb13{group}_dirb_v4.ipynb", f"dirb_v4_{group}", f"dathoang2006/{slug}",
               slug, build_nb11a_v3_screen(0, v4_group=group))


def main(specs=SPECS):
    for nb_name, push_subdir, kernel_id, title, nb_obj in specs:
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
    import sys
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--v4", action="store_true")
    mode.add_argument("--submit-v4", action="store_true")
    args = parser.parse_args()
    main(v4_submission_specs() if args.submit_v4 else v4_specs() if args.v4 else SPECS)
