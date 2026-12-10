#!/usr/bin/env python3
"""Unified 1:1 paired verification & summary across Phase A + Direction B Final Gates."""

import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path("/mnt/lamviec/PROJECTS/ML/research_plan/results")
PA = ROOT / "phase_a"
DB = ROOT / "direction_b"


def sign_test_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_jsonl_glob(base_dir, pattern="*episodes*.jsonl", rename_map=None):
    out = {}
    for p in sorted(Path(base_dir).rglob(pattern)):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                continue
            v = r["variant"]
            if rename_map and v in rename_map:
                v = rename_map[v]
                r = dict(r, variant=v)
            key = (r["scenario"], v, int(r.get("occ_seed", 17321)), int(r["steps"]))
            out[key] = r
    return out


def summarize(done, pair_keys, arms, base_arm, steps=8640, title="", sigma_a0=None):
    print(f"\n{'='*20} {title} (vs {base_arm}) {'='*20}")
    print(
        f"{'arm':28s} {'n':>2s} {'W/T/L':>7s} {'Score':>8s} {'dScore%':>8s} {'MeanRel%':>8s} "
        f"{'95% CI':>17s} {'p_sign':>6s} {'Worst%':>7s} {'dComf%':>7s} {'ms/st':>6s} {'gtP/R%':>11s} {'SNR':>5s}"
        + ("  |z|_A0" if sigma_a0 else "")
    )
    rng = np.random.default_rng(0)
    rows = {}
    for v in arms:
        keys = [(s, sd) for (s, sd) in pair_keys if (s, base_arm, sd, steps) in done and (s, v, sd, steps) in done]
        if not keys:
            print(f"{v:28s}  MISSING (0/{len(pair_keys)})")
            continue
        sb = np.array([done[(s, base_arm, sd, steps)]["loss"] for (s, sd) in keys], dtype=float)
        sc = np.array([done[(s, v, sd, steps)]["loss"] for (s, sd) in keys], dtype=float)
        rel = (sc - sb) / np.maximum(sb, 1e-12)
        d_score = 100.0 * (sc.mean() / max(sb.mean(), 1e-12) - 1.0)
        mean_rel = 100.0 * float(rel.mean())
        w = int(np.sum(rel < -1e-4))
        l = int(np.sum(rel > 1e-4))
        t = len(keys) - w - l
        boots = rng.choice(rel, size=(10000, len(rel)), replace=True).mean(axis=1)
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5]) * 100.0
        pv = sign_test_p(w, l)
        dc = 100.0 * float(np.mean([done[(s, v, sd, steps)]["comfort"] - done[(s, base_arm, sd, steps)]["comfort"] for (s, sd) in keys])) / max(sb.mean(), 1e-12)
        ms = float(np.mean([done[(s, v, sd, steps)]["ms_per_step"] for (s, sd) in keys]))
        rel_tot = sum(done[(s, v, sd, steps)].get("gt_rel_tot", 0) for (s, sd) in keys)
        rel_tp = sum(done[(s, v, sd, steps)].get("gt_rel_tp", 0) for (s, sd) in keys)
        aft_e = sum(done[(s, v, sd, steps)].get("gt_aft_empty", 0) for (s, sd) in keys)
        aft_tp = sum(done[(s, v, sd, steps)].get("gt_aft_tp", 0) for (s, sd) in keys)
        prec = 100.0 * rel_tp / rel_tot if rel_tot > 0 else float("nan")
        rec = 100.0 * aft_tp / aft_e if aft_e > 0 else float("nan")
        snr = float(np.mean([done[(s, v, sd, steps)].get("diagnostics", {}).get("occ_mean_snr_ratio", 0.0) for (s, sd) in keys]))
        z_str = f"  {abs(d_score)/sigma_a0:5.2f}" if sigma_a0 else ""
        p_str = f"{prec:5.1f}" if not math.isnan(prec) else "  n/a"
        r_str = f"{rec:4.1f}" if not math.isnan(rec) else " n/a"
        print(
            f"{v:28s} {len(keys):2d} {w:2d}/{t:1d}/{l:2d} {sc.mean():8.5f} {d_score:+8.2f} {mean_rel:+8.2f} "
            f"[{ci_lo:+6.2f},{ci_hi:+6.2f}] {pv:6.4f} {100*rel.max():+7.2f} {dc:+7.2f} {ms:6.2f} {p_str}/{r_str} {snr:5.2f}{z_str}"
        )
        rows[v] = {
            "n": len(keys), "W": w, "T": t, "L": l, "score": float(sc.mean()), "d_score_pct": d_score,
            "mean_rel_pct": mean_rel, "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "p_sign": pv,
            "worst_pct": 100.0 * float(rel.max()), "d_comf_pct": dc, "ms": ms, "prec": prec, "rec": rec, "snr": snr,
        }
    return rows


def main():
    # ==================== 1. OOD-12 ====================
    m_pa = json.loads(next(PA.rglob("ood12_manifest.json")).read_text())
    m_9b = json.loads(next((DB / "nb9b_clean_ood12_full").rglob("ood12_manifest.json")).read_text())
    m_9c = json.loads(next((DB / "nb9c_core_ood12").rglob("ood12_manifest.json")).read_text())

    def _sig(m):
        return [(x["seed"], x["scenario"], x["nz"], x["n_ahu"], x["yaml_sha256"]) for x in m]

    assert _sig(m_pa) == _sig(m_9b) == _sig(m_9c), "OOD-12 manifest mismatch!"
    print("[VERIFIED] OOD-12 manifest 100% IDENTICAL across Phase A nb6a-d, nb9b, and nb9c (12/12 SHA-256 match)!")

    ood_done = {}
    for d in [
        PA / "sb-nb6a-phase-a-ood12-base-noise",
        PA / "sb-nb6b-phase-a-ood12-bma-vs-regime",
        PA / "sb-nb6c-phase-a-ood12-combo-controls",
        PA / "sb-nb6d-phase-a-ood12-static50-floor277",
        DB / "nb9b_clean_ood12_full",
        DB / "nb9c_core_ood12",
    ]:
        if d.exists():
            ood_done.update(load_jsonl_glob(d))

    ood_keys = [(x["scenario"], 17321) for x in m_pa]
    # Compute exact A0 std_rel
    sb_a0 = np.array([ood_done[(s, "01_nmindui_orig", 17321, 8640)]["loss"] for (s, _) in ood_keys])
    sc_a0 = np.array([ood_done[(s, "02_a0_null_001pa", 17321, 8640)]["loss"] for (s, _) in ood_keys])
    sigma_a0 = float(np.std((sc_a0 - sb_a0) / sb_a0, ddof=1) * 100.0)
    print(f"OOD-12 A0 noise std_rel = {sigma_a0:.3f}%")

    ood_arms = [
        "01_nmindui_orig",
        "02_a0_null_001pa",
        "04_alifeofavibecoder",
        "06_static_scaleprior",
        "07_static_50_50",
        "05_regime_plus_bma_v2_m2slow",
        "03_bma_v2_fixed",
        "14_dirb_core_clean",
        "15_dirb_full_clean",
    ]
    summarize(ood_done, ood_keys, ood_arms, "01_nmindui_orig", title="OOD-12 UNIFIED", sigma_a0=sigma_a0)
    summarize(ood_done, ood_keys, ["04_alifeofavibecoder", "03_bma_v2_fixed", "14_dirb_core_clean", "15_dirb_full_clean"], "04_alifeofavibecoder", title="OOD-12 vs ALIFE", sigma_a0=sigma_a0)

    print("\n--- OOD-12 Per-Building Breakdown (14_core & 15_full vs 01_nmindui_orig & 04_alife) ---")
    print(f"{'scenario':28s} {'nz':>2s} {'nmindui':>8s} {'alife':>8s} {'14_core':>8s} {'d14%':>7s} {'15_full':>8s} {'d15%':>7s} {'d15_cmf':>8s}")
    for x in m_pa:
        s = x["scenario"]
        r0 = ood_done.get((s, "01_nmindui_orig", 17321, 8640))
        ra = ood_done.get((s, "04_alifeofavibecoder", 17321, 8640))
        r14 = ood_done.get((s, "14_dirb_core_clean", 17321, 8640))
        r15 = ood_done.get((s, "15_dirb_full_clean", 17321, 8640))
        if r0 and r14 and r15:
            d14 = 100 * (r14["loss"] / r0["loss"] - 1)
            d15 = 100 * (r15["loss"] / r0["loss"] - 1)
            d15c = 100 * (r15["comfort"] - r0["comfort"]) / r0["loss"]
            print(f"{s:28s} {x['nz']:2d} {r0['loss']:8.5f} {ra['loss']:8.5f} {r14['loss']:8.5f} {d14:+7.2f} {r15['loss']:8.5f} {d15:+7.2f} {d15c:+8.2f}")

    # ==================== 2. STRESS-6 ====================
    m_p1 = json.loads(next((DB / "nb10a_final_gates_p1").rglob("stress6_manifest.json")).read_text())
    m_p2 = json.loads(next((DB / "nb10a_final_gates_p2").rglob("stress6_manifest.json")).read_text())
    assert _sig(m_p1) == _sig(m_p2), "Stress-6 manifest mismatch between p1 and p2!"
    print("\n[VERIFIED] Stress-6 manifest 100% IDENTICAL between nb10a_p1 and nb10a_p2 (6/6 SHA-256 match)!")

    s6_done = {}
    s6_done.update(load_jsonl_glob(DB / "nb10a_final_gates_p1"))
    s6_done.update(load_jsonl_glob(DB / "nb10a_final_gates_p2"))
    s6_keys = [(x["scenario"], 17321) for x in m_p1]
    summarize(s6_done, s6_keys, ["01_nmindui_orig", "04_alifeofavibecoder", "15_dirb_full_clean"], "01_nmindui_orig", title="STRESS-6 UNIFIED", sigma_a0=sigma_a0)
    summarize(s6_done, s6_keys, ["04_alifeofavibecoder", "15_dirb_full_clean"], "04_alifeofavibecoder", title="STRESS-6 vs ALIFE", sigma_a0=sigma_a0)

    print("\n--- Stress-6 Per-Building Breakdown ---")
    print(f"{'scenario':28s} {'bkt':>6s} {'nz':>2s} {'na':>2s} {'nmindui':>8s} {'alife':>8s} {'dAlife%':>8s} {'15_full':>8s} {'d15%':>7s} {'d15_cmf':>8s}")
    for x in m_p1:
        s = x["scenario"]
        r0 = s6_done.get((s, "01_nmindui_orig", 17321, 8640))
        ra = s6_done.get((s, "04_alifeofavibecoder", 17321, 8640))
        r15 = s6_done.get((s, "15_dirb_full_clean", 17321, 8640))
        if r0 and ra and r15:
            da = 100 * (ra["loss"] / r0["loss"] - 1)
            d15 = 100 * (r15["loss"] / r0["loss"] - 1)
            d15c = 100 * (r15["comfort"] - r0["comfort"]) / r0["loss"]
            print(f"{s:28s} {x.get('bucket',''):>6s} {x['nz']:2d} {x['n_ahu']:2d} {r0['loss']:8.5f} {ra['loss']:8.5f} {da:+8.2f} {r15['loss']:8.5f} {d15:+7.2f} {d15c:+8.2f}")

    # ==================== 3. 3-SEED OCCUPANCY GATE ====================
    occ_done = {}
    occ_done.update(load_jsonl_glob(PA / "sb-nb5b-phase-a-coupling-p2", rename_map={"01_coupled_m2_m2": "01_nmindui_orig"}))
    occ_done.update(load_jsonl_glob(DB / "nb8b_canary_occ3seed"))
    occ_done.update(load_jsonl_glob(DB / "nb10a_final_gates_p1"))
    occ_scens = ["building_train_1/fairbanks_1", "building_train_4/denver_2", "building_train_8/singapore_7"]
    occ_seeds = [17321, 2026, 99991]
    occ_keys = [(s, sd) for s in occ_scens for sd in occ_seeds]
    summarize(
        occ_done,
        occ_keys,
        ["01_nmindui_orig", "02_coupled_m3_m3", "04_coupled_bma_bma", "02_phase_a_l1fix", "15_dirb_full_clean"],
        "01_nmindui_orig",
        title="3-SEED OCCUPANCY GATE (3 scens x 3 seeds = 9 eps)",
    )
    for arm in ["01_nmindui_orig", "02_phase_a_l1fix", "15_dirb_full_clean"]:
        tp = sum(occ_done[(s, arm, sd, 8640)]["gt_rel_tp"] for (s, sd) in occ_keys if (s, arm, sd, 8640) in occ_done)
        fp = sum(occ_done[(s, arm, sd, 8640)]["gt_rel_fp"] for (s, sd) in occ_keys if (s, arm, sd, 8640) in occ_done)
        tot = sum(occ_done[(s, arm, sd, 8640)]["gt_rel_tot"] for (s, sd) in occ_keys if (s, arm, sd, 8640) in occ_done)
        ae = sum(occ_done[(s, arm, sd, 8640)]["gt_aft_empty"] for (s, sd) in occ_keys if (s, arm, sd, 8640) in occ_done)
        atp = sum(occ_done[(s, arm, sd, 8640)]["gt_aft_tp"] for (s, sd) in occ_keys if (s, arm, sd, 8640) in occ_done)
        prec = 100.0 * tp / tot if tot else float("nan")
        rec = 100.0 * atp / ae if ae else float("nan")
        print(f"  [OCC 3-SEED] {arm:22s}: Precision={prec:.3f}% (TP={tp}, FP={fp}, tot={tot}) | AftRecall={rec:.2f}% | PASS(>=99.8%)={prec >= 99.8}")

    # ==================== 4. NB8c v2 (L3a_v3 & Track 2 277K) ====================
    nb8c_done = {}
    nb8c_done.update(load_jsonl_glob(DB / "nb8a_screen_nb4_6"))
    nb8c_done.update(load_jsonl_glob(DB / "nb8b_canary_occ3seed"))
    nb8c_done.update(load_jsonl_glob(DB / "nb8c_l3a_v3_screen_v2"))

    nb4_6 = [
        "building_train_1/fairbanks_1",
        "building_train_4/denver_2",
        "building_train_1/atlanta_2",
        "building_train_1/phoenix_5",
        "building_train_8/singapore_7",
        "building_train_1/minneapolis_1",
    ]
    c_arms = [
        "01_nmindui_orig",
        "15_dirb_full_clean",
        "16_dirb_l3a_v3_c10k",
        "17_dirb_l3a_v3_c18k",
        "18_dirb_l3a_v3_c30k",
        "19_dirb_full_clean_277",
    ]
    summarize(nb8c_done, [(s, 17321) for s in nb4_6], c_arms, "15_dirb_full_clean", title="NB8c v2 on NB4-6 (vs 15_dirb_full_clean)")
    summarize(nb8c_done, [(s, 17321) for s in nb4_6], c_arms, "01_nmindui_orig", title="NB8c v2 on NB4-6 (vs 01_nmindui_orig)")
    summarize(nb8c_done, [("building_0502/fairbanks_1", 17321)], c_arms, "15_dirb_full_clean", title="NB8c v2 on 0502 Canary (vs 15_dirb_full_clean)")
    summarize(nb8c_done, [("building_0502/fairbanks_1", 17321)], c_arms, "01_nmindui_orig", title="NB8c v2 on 0502 Canary (vs 01_nmindui_orig)")


if __name__ == "__main__":
    main()
