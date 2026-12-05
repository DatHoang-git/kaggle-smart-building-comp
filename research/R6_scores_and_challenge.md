# R6: scores and challenge details (notes)

Caveat: all arXiv content below came from a small model's summary of the fetched page (WebFetch), not verbatim text. Numbers should be checked against the PDF before use.

## 1. arXiv 2611.33656 (Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings)
Source: https://arxiv.org/html/2611.33656 (also https://arxiv.org/pdf/2611.33656)

Table 1 (section 6), mean |r̄|, lower is better:
| Policy | Validation (stock) | Validation (boiler-fixed) | Stress (stock) | Holdout (stock) | Public |
|---|---|---|---|---|---|
| PID baseline (starter kit) | 0.034134 | 0.036033 | 0.10132 | 0.042057 | 0.06404 |
| Guideline 36 basic | 0.007430 | 0.007431 | 0.022678 | 0.006700 | 0.01385 |
| Guideline 36 tuned | 0.005513 | 0.005493 | 0.016779 | 0.004805 | 0.01044 (partly tuned on public) |
| G36-t + 5 C deep-cold floor | 0.005548 | - | 0.017160 | 0.004804 | - |
| First model-based (v0c) | 0.005674 | 0.005670 | 0.017416 | - | 0.01095 |
| Hand-set constants (v1n) | 0.005115 | 0.005115 | 0.016532 | - | 0.01026 |
| Submitted (v1r) | 0.004956 | 0.004956 | 0.016088 | 0.004004 | 0.00996 |
| v1r + 5 C frost target | 0.005060 | - | 0.016915 | 0.004034 | - |
| Latest (v1y) | 0.004821 | 0.004798 | 0.015503 | - | 0.00961 |

- Ratios (submitted vs PID): 0.145 validation, 0.159 stress, 0.095 holdout, 0.156 public.
- Public leaderboard rank: not reported. Section 8 says v1y (0.00961) is 2.0x the leading team's 0.00470. NOTE: the leader value here (0.00470) differs from the 0.00447 in the task brief; check which snapshot is current.
- Metric (section 3, Eq. 1): r_t = 0.6 p_t - 0.2 e_t - 0.2 c_t; scenario score = |mean reward|; leaderboard averages 30 scenarios.
- Validation (val18p, section 5, App. C): generated; six new buildings, three official weather strips not in train (18 scenarios). Train30 is used only for regression checks.
- Stress (hard18x): generated buildings with real-year NOAA ISD-Lite airport weather (18 scenarios); used in selection, so not clean held-out.
- Holdout (hold18): generated 9 Nov, six new buildings, 2023 weather from six US airports; design committed before runs; scored once.
- Ablation (section 6, Fig. 4, App. B.8-B.9), ROM, 18 scenarios per set (degradation vs full):
  - Freeze RLS (prior only): +4.4% val, +8.1% stress, +1.9% holdout.
  - Global prior, RLS on: +2.3%, +1.7%, +2.8%.
  - Global prior, RLS frozen (both removed): +28%, +20%, +42.1%.
- RLS init (section 4.1, App. A): global prior theta_g = (0.018, 0.115, 0.31, 0.05, 0.3, 0.08), median of offline fits on one dev building. P0 = diag(1e-5, 1e-3, 1e-3, 1e-3, 1e-2, 1e-3). Forgetting factor lambda = 0.9995.
- Floor-plan prior (section 4.2, Eq. 4): heat gain scales with 1/n_i, envelope with e_i/n_i. Rooms up to 50 cells keep theta_g. Heat-gain scale s = 1 cold, 0.35 warm. Heat-gain part gives most of the prior effect.
- Warm-up (section 6, App. B.8): 64% of prior's excess loss on validation falls in first 7 days; identification carries later weeks (12-13% of frozen-RLS loss in week one).
- RLS safeguards (App. B.11): covariance rescaled if trace > 1; coefficients projected to physical ranges; steps with non-finite or >=3 K increments skipped.
- Planning horizon (section 4.3, App. A): H = 2 (tuned; hand-set was 3). No one-step vs two-step comparison reported.
- Did NOT work:
  - CMA-ES constants (section 6, Fig. 5, App. B.5-B.6): validation x0.9755 but stress x1.041 vs hand-set; one extreme-cold scenario; reverting two RLS constants (lambda = 0.99906, slab constant) fixed it.
  - Full-scale heat-gain prior (App. B.13): warm weather s=1 overestimated gain 3.3x; RLS took weeks to fix.
  - Frozen identification in BOPTEST (section 6, Table 4, App. B.26): least stable arm; 39% more energy than full controller in typical heating case, 2.5x discomfort.
  - 5 C frost target (section 7, Table 3): costs about 1.02-1.05x on formal scores.

## 2. arXiv 2610.18511 (The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale)
Source: https://arxiv.org/html/2610.18511 (also https://arxiv.org/pdf/2610.18511)

- Hidden test: 6 held-out buildings from same generator and parameter ranges, withheld seeds (section 1.4). 5 held-out weather stations that appear nowhere in training (section 1.4). Paper does NOT name stations, cities, climate types, or start dates, and does not say whether test climates differ in type.
- Scoring (section 1.6): r_t = 0.6 p_t - 0.2 c_t - 0.2 e_t. Each scenario = 8,640 steps (30 days, 5-min). Metric = MAE against zero = negative mean of per-scenario mean reward; lower is better. Headline = mean over 30 pairs (6 buildings x 5 stations), no grouping. Deterministic simulator, each pair run once. Top 7 re-run at fixed simulator commit before final standings.
- Public/private (section 2.1): development phase scores a rotating publicly visible subset of (building, weather) pairs; final phase scores complete held-out set on private board. Public subset size not stated.
- Baselines (section 1.7): no numeric public/private scores given. Qualitatively bang-bang is the low end; upper end is pid_water or, in hot humid weather, fixed_setpoint. No single baseline best everywhere. Baseline code ships with starter kit.
- Compute/runtime (sections 2.1-2.2): isolated container, no network; per-rollout wall-clock capped at 10x bang-bang runtime; code scanned for hard-coded building IDs or sensor signatures (disqualification risk); Kaggle Notebooks. Hardware limits not given.
- Observation (section 1.5): per zone air temp, heating/cooling setpoints, damper, reheat, airflow setpoint; per AHU supply-air temp, static pressure, airflow, recirculation, fan status; plant HWS supply-water temp; building occupancy and comfort-schedule flags; environment outside air temp, time of day, day of week; metadata (action indices, field names, AHU-zone map, floor plan, schedule, normalisation constants).
- Weather forecast: none listed; only current outside air temperature.

## 3. arXiv 2611.35718 (Diagnosing the Transfer Gap of a Physics Prior Planner for HVAC Control)
Full text NOT read. Attempts:
- https://arxiv.org/html/2611.35718: rate limited (repeated, including after waits).
- https://arxiv.org/pdf/2611.35718: rate limited.
- https://arxiv.org/abs/2611.35718: rate limited.
- https://www.alphaxiv.org/abs/2611.35718: abstract only.
- https://www.alphaxiv.org/pdf/2611.35718: page showed "Loading PDF" only, no body.
- https://searcharxiv.org/abs/2611.35718: abstract and metadata only (dated 2026-11-26; authors Rudra, Rahman, Fouzder, Rohan, Fuyad).
- Semantic Scholar: blocked by robots policy.

Abstract-level facts (from alphaxiv and searcharxiv abstracts):
- Unpaired public score 0.0182 for the planner as submitted; more than twice its held-out score and a third above its shipped scenario score (no exact values for the latter two).
- After four refinements, public score 0.0160; grid score 0.0142 (three refinements selected on grid).
- Planner degrades most in large rooms, where the prior overstates airflow effect. Stress grid described only as "harsher"; perturbation method not stated.
- Public scores track the grid's small rooms; a reimplemented public one-step inversion scores over a third lower there.
- Planner with an approximate perfect model beats the original on eight scenarios, so a better model alone does not close the gap.
- Two simulator inconsistencies and two reward omissions reported (details not given).
NOT obtained: stress grid definition, room-size specifics, exact fixes.

## 4. Other write-ups search
- No Kaggle notebook, discussion, or GitHub repo for this competition found in search.
- https://internshala.com/competitions/neurips-2026-smart-buildings-competition/ : organiser University of Washington; prize pool US$40,000; Kaggle Notebooks required; metric, split, leaderboard values, and write-up links NOT stated. Dates shown are 13 Oct 2026 start, 13 Nov research-paper deadline, 3 Jan 2027 entry, 15 Jan 2027 final; page labelled "Closed" (inconsistent). Not used in analysis.
- https://neurips.cc/virtual/2026/174517 : "Reinforcement Learning with Verifiable Rewards for HVAC Control" (Shioda, Nagai). Not about this competition; thermal storage planning task. No leaderboard.
- https://www.opentrain.ai/papers/online-identification-can-replace-a-floor-plan-prior-on-unseen-buildings--arxiv-2611.33656/ : aggregator summary of 2611.33656; no rank; no discussion links.
- https://arxiv.org/html/2410.03756v2 (Smart Buildings Control Suite, 2024 benchmark): prior work, not this competition.
- Not read: https://az.linkedin.com/in/fidan-guliyeva ("Toward the Self-Driving Building"): robots policy blocked; contents unknown.
- No reports found with leaderboard scores above or below 0.01 other than those in the arXiv papers above.

## Unverified / open
- Leader value: 0.00470 (2611.33656 section 8) vs 0.00447 (task brief). Snapshot may differ.
- Our public score 0.00994 (task brief) vs 0.00996 (2611.33656 Table 1 "Submitted"); may be the same controller at a different snapshot.
- 2611.35718 public 0.0182 is for a different planner version from 2611.33656 v1r; do not conflate.
