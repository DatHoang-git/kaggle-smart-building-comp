#!/usr/bin/env python3
"""1:1 paired analysis for Direction B v3 LB Push arms (20..25) vs 15_dirb_full_clean, 04_alife, 01_nmindui."""

import json, math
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


def load_dir(d):
    out = {}
    if not Path(d).exists():
        return out
    for p in sorted(Path(d).rglob("*episodes*.jsonl")):
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if "error" in r:
                continue
            out[(r["scenario"], r["variant"], int(r.get("occ_seed", 17321)), int(r["steps"]))] = r
    return out


def summarize(done, scens, arms, base_arm, title):
    print(f"\n{'='*18} {title} (vs {base_arm}) {'='*18}")
    print(
        f"{'arm':24s} {'n':>2s} {'W/T/L':>7s} {'Score':>8s} {'dScore%':>8s} {'MeanRel%':>8s} "
        f"{'95% CI':>17s} {'p_sign':>6s} {'Worst%':>7s} {'dComf%':>7s} {'ms/st':>6s} {'gtP/R%':>11s} {'SNR':>5s}"
    )
    rng = np.random.default_rng(0)
    for v in arms:
        keys = [s for s in scens if (s, base_arm, 17321, 8640) in done and (s, v, 17321, 8640) in done]
        if not keys:
            print(f"{v:24s}  MISSING")
            continue
        sb = np.array([done[(s, base_arm, 17321, 8640)]["loss"] for s in keys])
        sc = np.array([done[(s, v, 17321, 8640)]["loss"] for s in keys])
        rel = (sc - sb) / np.maximum(sb, 1e-12)
        ds = 100.0 * (sc.mean() / sb.mean() - 1.0)
        mr = 100.0 * rel.mean()
        w = int(np.sum(rel < -1e-4))
        l = int(np.sum(rel > 1e-4))
        t = len(keys) - w - l
        boots = rng.choice(rel, size=(10000, len(rel)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5]) * 100.0
        pv = sign_test_p(w, l)
        dc = 100.0 * np.mean([done[(s, v, 17321, 8640)]["comfort"] - done[(s, base_arm, 17321, 8640)]["comfort"] for s in keys]) / sb.mean()
        ms = np.mean([done[(s, v, 17321, 8640)]["ms_per_step"] for s in keys])
        tp = sum(done[(s, v, 17321, 8640)].get("gt_rel_tp", 0) for s in keys)
        tot = sum(done[(s, v, 17321, 8640)].get("gt_rel_tot", 0) for s in keys)
        ae = sum(done[(s, v, 17321, 8640)].get("gt_aft_empty", 0) for s in keys)
        atp = sum(done[(s, v, 17321, 8640)].get("gt_aft_tp", 0) for s in keys)
        pr = 100.0 * tp / tot if tot else float("nan")
        rc = 100.0 * atp / ae if ae else float("nan")
        snr = np.mean([done[(s, v, 17321, 8640)].get("diagnostics", {}).get("occ_mean_snr_ratio", 0.0) for s in keys])
        p_s = f"{pr:5.1f}" if not math.isnan(pr) else "  n/a"
        r_s = f"{rc:4.1f}" if not math.isnan(rc) else " n/a"
        print(
            f"{v:24s} {len(keys):2d} {w:2d}/{t:1d}/{l:2d} {sc.mean():8.5f} {ds:+8.2f} {mr:+8.2f} "
            f"[{lo:+6.2f},{hi:+6.2f}] {pv:6.4f} {100*rel.max():+7.2f} {dc:+7.2f} {ms:6.2f} {p_s}/{r_s} {snr:5.2f}"
        )


def main():
    done = {}
    for d in [
        DB / "nb8a_screen_nb4_6",
        DB / "nb8b_canary_occ3seed",
        DB / "nb8c_l3a_v3_screen_v2",
        DB / "nb11a_v3_screen_p1",
        DB / "nb11a_v3_screen_p2",
    ]:
        done.update(load_dir(d))

    nb4_6 = [
        "building_train_1/fairbanks_1",
        "building_train_4/denver_2",
        "building_train_1/atlanta_2",
        "building_train_1/phoenix_5",
        "building_train_8/singapore_7",
        "building_train_1/minneapolis_1",
    ]
    arms = [
        "01_nmindui_orig",
        "15_dirb_full_clean",
        "20_l3a_v3_fix_c30k",
        "21_l3a_v3_fix_c45k",
        "22_plus_occ_hp080",
        "23_plus_aci_a007",
        "24_plus_oar_water",
        "25_dirb_v3_combo",
    ]
    summarize(done, nb4_6, arms, "15_dirb_full_clean", "NB4-6 v3 vs 15_dirb_full_clean")
    summarize(done, nb4_6, arms, "01_nmindui_orig", "NB4-6 v3 vs 01_nmindui_orig")
    summarize(done, ["building_0502/fairbanks_1"], arms, "15_dirb_full_clean", "0502 Canary v3 vs 15_dirb_full_clean")
    summarize(done, ["building_0502/fairbanks_1"], arms, "01_nmindui_orig", "0502 Canary v3 vs 01_nmindui_orig")

    print("\n--- Per-Scenario Breakdown vs 15_dirb_full_clean (%) ---")
    all_s = nb4_6 + ["building_0502/fairbanks_1"]
    hdr = f"{'scenario':30s} {'15_cln':>8s} " + " ".join(f"{a[:10]:>10s}" for a in arms[2:])
    print(hdr)
    for s in all_s:
        r15 = done.get((s, "15_dirb_full_clean", 17321, 8640))
        if not r15:
            continue
        vals = []
        for a in arms[2:]:
            ra = done.get((s, a, 17321, 8640))
            vals.append(f"{100*(ra['loss']/r15['loss']-1):+10.2f}" if ra else f"{'---':>10s}")
        print(f"{s:30s} {r15['loss']:8.5f} " + " ".join(vals))

    # OOD-12 if pulled
    ood = {}
    for d in [
        PA / "sb-nb6a-phase-a-ood12-base-noise",
        PA / "sb-nb6b-phase-a-ood12-bma-vs-regime",
        DB / "nb9b_clean_ood12_full",
        DB / "nb9c_core_ood12",
        DB / "nb11b_v3_ood12_l3a",
        DB / "nb11d_v3_ood12_combo",
    ]:
        ood.update(load_dir(d))
    m_pa = json.loads(next(PA.rglob("ood12_manifest.json")).read_text())
    ood_scens = [x["scenario"] for x in m_pa]
    ood_arms = ["01_nmindui_orig", "04_alifeofavibecoder", "14_dirb_core_clean", "15_dirb_full_clean", "20_l3a_v3_fix_c30k", "25_dirb_v3_combo"]
    if any((ood_scens[0], a, 17321, 8640) in ood for a in ["20_l3a_v3_fix_c30k", "25_dirb_v3_combo"]):
        summarize(ood, ood_scens, ood_arms, "15_dirb_full_clean", "OOD-12 v3 vs 15_dirb_full_clean")
        summarize(ood, ood_scens, ood_arms, "01_nmindui_orig", "OOD-12 v3 vs 01_nmindui_orig")


if __name__ == "__main__":
    main()
