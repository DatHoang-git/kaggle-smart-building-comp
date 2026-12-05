# R3 - Cross-domain ideas (research notes)

Scope: find tricks that gave gains beyond a strong physics/model-based baseline in problems structurally similar to SBSim HVAC control. Notes below are from pages actually fetched (or search snippets where stated). URLs are given for each item.

Reference numbers supplied by the orchestrator (not verified here): v6 train-scenario mean 0.00689; v6 public 0.00994; public leader 0.00447 (score = mean |reward|/step, lower is better).

---

## A. Smart Buildings / SBSim-specific sources

### A1. Smart Buildings Challenge paper (competition description)
- URL: https://arxiv.org/pdf/2610.18511
- Procedurally generated buildings (2-4 floors, layout, occupancy, envelope, AHU/zone config). Train set: 6 buildings x 5 climate strips = 30 dev scenarios. Eval: 6 unseen buildings x 5 climate stations absent from training = 30 scored scenarios (sec 1.4).
- Reward per 5-min step: r = 0.6 p - 0.2 c - 0.2 e, each term <= 0, 30-day scenarios (sec 1.6). Metric: MAE against zero of mean per-step reward (sec 1.6).
- **Development phase scores a ROTATING PUBLIC SUBSET of pairs**; final phase re-evaluates on full held-out set; top 7 re-run end-to-end (sec 2.1). This is a concrete mechanism for part of the public vs train difference (public number is a subset estimate).
- Baselines: bang_bang, fixed_setpoint, pid, pid_water (+ All Off). No numeric baseline scores given (sec 1.7).
- No MPC/RL numbers given; no public/private gap analysis given (sec 2.1).

### A2. Competitor write-up on the same competition (most important find)
- URL: https://arxiv.org/abs/2611.33656 (PDF: https://arxiv.org/pdf/2611.33656), Shieh & Fu, "Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings", submitted 2026-11-26.
- Controller: per-zone first-order grey-box model (6 coefficients), updated every 5-min step by RLS (forgetting factor 0.9995); initial coefficients from a floor-plan prior (zone cell counts, exterior contact) with global fallback (sec 4.1-4.2). Planner: model rolled H = 2 steps (10 min), admissible heat interval per zone = range that puts predicted temperature at step H inside the band [T_lo+0.28, T_hi-0.26] (sec 4.3, App A). Plant mapping picks lowest airflow/pressure that delivers the heat; electricity weighted 2x gas in cost estimate (App A, eq 9).
- Results (ratios vs PID baseline, lower = better): validation 0.145, stress 0.159, holdout 0.095 (sec 6, Table 1). Ratios vs ASHRAE G36-t: 0.899 / 0.959 / 0.833.
- Derived raw scores (my arithmetic from the paper's numbers, cross-checked two ways): validation about 0.0049-0.0050; stress about 0.0161; holdout about 0.0040. (PID validation = 0.034, stress = 0.101, holdout = 0.042057 per sec 5/6/B.24.) Caveat: their validation/holdout sets are NOT our train or public sets, so these are not directly comparable to 0.00689 or 0.00994.
- Ablation (sec 6, Fig 4): removing both prior and RLS costs 28% / 20% / 42% on validation / stress / holdout. Freezing RLS alone costs 4.4% / 8.1%. Global prior instead of zone prior (RLS kept) costs 2.3% / 1.7% (App B.8). 64-70% of the prior-removal loss falls in the first 7 days; "the prior carries the first days and the transients, identification the weeks after" (sec 6).
- **Tuning lesson**: CMA-ES-tuned constants improved validation by factor 0.9755 (all 18 scenarios better) but scored 1.041x on stress; loss from building 14006 in one extreme-cold scenario; fixed by reverting two RLS-related constants (forgetting factor and slab constant). Authors say they would have kept the tuned constants without the stress set (sec 6, App B.5).
- **Frost / unoccupied-zone target**: score regret is zero when unoccupied, so empty zones can float; coldest stress scenario had zones at -30.3 C; a soft 5 C floor for unoccupied zones raised score by factor about 1.021 / 1.051 / 1.007 (val/stress/holdout) i.e. it COSTS score but prevents extreme cold (sec 7, Table 1, Table 3, App B.21). This is a robustness insurance, not a gain.
- Holdout: 6 new buildings, 3 weather strips each from 6 US airports; design committed before runs; v1r = 0.004004 vs PID 0.042057; 95% bootstrap interval over buildings 0.075-0.119 ratio (sec 6, App B.24).
- Caveat: on a BOPTEST office case the results did not carry over (App B.26), and the author says the rollout uses only ~2 steps.

### A3. Energy floor paper on SBSim
- URL: https://arxiv.org/pdf/2606.01665 (arXiv 2606.01665)
- Defines an energy floor: deterministic minimum-action policy (both actions at -1 every step) = $35.51/day, of which electricity 99.8% (sec 1, 3.2, 4.2).
- SAC with pre-filled buffer reaches $37.18/day, 4.7% above floor, 9.9% below schedule baseline (Table 1).
- Buffer bias: 96% of an SAC-vs-floor gap came from demonstration bias (sec 3.4, 5).
- Expanding water-temperature range 10 K saves only $0.03 (sec 4.2). Conclusion text: further gains require on/off control or variable-speed fans (sec 5/7). Section 5: gains become measurable in colder climates with outdoor-setpoint gaps above 15-20 K.
- Discount factor issue: gamma_eff = 0.891 (sec 3.5); correcting to 1.0 changes cost little under energy-only reward; under comfort-weighted reward the longer horizon raises cost 3.6% (sec 3.5, 4.2).
- Relevance: supports our finding that energy is near floor; implies a 2.2x leader gap is unlikely to come from energy alone (inference).

### A4. Smart Buildings Control Suite (SBSim origin)
- URL: https://arxiv.org/pdf/2410.03756
- Reward: comfort + energy cost + carbon, each in [-1,0]; comfort loss zero inside setpoints and for unoccupied zones; occupancy stochastic (App B.1). Baseline: operator RBC; MPC mentioned only as aspirational (App A). No numeric baseline scores in visible text.
- Authors: generalisation across buildings is hard, every building unique (sec 1, 5, App D). Thermal latency; heavy energy weights push agent to lower water temperature (App B.4).

### A5. Smart Buildings Contest Runner Up (2025)
- URL: https://neurips.cc/virtual/2025/136542 - no technical details available on the page.

### A6. Not found
- No public write-up of top-leaderboard solutions for the 2026 Smart Buildings competition was found (search returned only the competition description and A2).

---

## B. Competitions with a leaderboard gap between physics baselines and winners

### B1. CityLearn Challenge 2021 winner (ZO-iRL) - "Winning the CityLearn Challenge"
- arXiv: https://arxiv.org/pdf/2212.01939 ; AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/26671
- Policy = solution of a parametric linear program (rolling 24-h horizon, first action executed). Only the 24 hourly "virtual prices" are learned; adapted online by evolutionary search over episodes (3 candidates, softmax weighting, reward-weighted sampling) with a trajectory-based guidance rule (+0.02 on two highest-net-use hours, zero-sum) (sec 2.2, 3.1, 5, App B.1).
- Official score 0.944 vs RBC (about 5.6% below RBC) vs 1.070 for next-best ICD-CA / IDLab and 1.130 for Breakfast Club (sec 5, Tables 1-2, my conversion).
- Carbon: 1.003, slightly worse than RBC (sec 5). Early weeks have a learning cost (App C.3).
- Transfer: low-dimensional parameters of a physics-based planner tuned online per building; no per-building tuning of structure.

### B2. CityLearn 2022 overview (top-5 approaches)
- URL: https://proceedings.mlr.press/v220/nweye23a/nweye23a.pdf (abstract page: https://proceedings.mlr.press/v220/nweye23a.html)
- 1st "Together": GBDT forecasts + stochastic optimisation (MindOpt) + MAPPO + rolling horizon; ensemble (sec 3.1, App B.2). Lesson: pre-trained forecasting helped; optimisation generalised better, RL better on known data; ensembling helped.
- 2nd: DP labels refined by CMA-ES-trained MLP policy; blended across seeds (sec 3.2). Lesson: CMA-ES suits ~100 parameters or fewer.
- 3rd: MPC with linear programming and linear-regression forecasts (sec 3.3).
- 4th: unweighted average of hand-crafted rule (XGBoost + decision tree) and shared-parameter SAC; rule thresholds tuned on train (sec 3.4). Lesson: one shared policy generalised better than one per house; ensembling SAC with expert rules beat either alone.
- 5th: imitation of DP-derived labels, ensemble of MLPs (sec 3.5).
- Participant medians (phase III private): evaluation 0.907 (sec 2.5). Poorly tuned RBC was beaten by all; fine-tuned RBC above median participant (sec 2.5). Winner-vs-baseline numbers only in figure B.1 (not read).

### B3. Autonomous Greenhouse Challenge 4th edition
- Press: https://www.wur.nl/en/news/winner-4th-autonomous-greenhouse-challenge-announced
- Paper with table: https://pmc.ncbi.nlm.nih.gov/articles/PMC12299141/
- Winner IDEAS (Zhejiang): net profit 0.34 EUR/m2/day vs 0.18 (MuGrow), 0.13 (Trigger, Reference), 0.12 (Agrifusion), 0.04 (Tomatonuts) (paper Table, sec on performance).
- Gap explained by plant density (39.7 pots/m2 vs 23-33 for others) and light use efficiency (10.7 vs 7-8.4 g/mol), not by a better control loop; costs per m2 similar (PMC12299141).
- Retrospective: harvesting 5-11 days earlier would have raised profit by 17-50% for some teams (PMC12299141).
- Hortidaily: teams harvested on average a week late; a team said "good AI alone wasn't enough"; plant-density bet paid off; one team capped density out of pest fear (https://www.hortidaily.com/article/9696098/all-or-nothing-strategy-pays-of-in-autonomous-greenhouse-challenge/).
- Lesson: the largest gain came from a structural (non-control) decision made early, and from timing decisions, not from the controller. Authors note algorithm code undisclosed.

### B4. L2RPN NeurIPS 2020 retrospective
- URL: https://arxiv.org/pdf/2103.03104
- Top teams: 4 of top 5 used RL, but two strong entries were largely rule-based; authors say this "sets bounds" on ML added value (sec 3.2).
- All top-10 teams used simulation to validate candidate actions and select among shortlisted ones (sec 3.2). Action space cut to <= 1000 (or 200) via expert rules before learned prioritisation (sec 3.2.1).
- Robustness scores: rl_agent 59.26 vs binbinchen 46.89; expert system baseline ~25 (sec 2.3, 3.1, Table 1). Evolutionary policy training added ~10 points after a 45-point plateau (sec 3.1).
- Overfitting: an open-feedback leader lost ~10 points on hidden test (sec 4.3).

### B5. L2RPN Tutor rule-based vs RL (Manchester/Fraunhofer comparative study)
- URL: https://arxiv.org/pdf/2304.00765
- Adding N-1 safety heuristics and topology reversion to a greedy expert raised mean score 38.44 -> 48.90 (+27%) (sec 7.1, Table 1). RL hybrid 49.12, not significantly different (p = 0.845) (sec 7.1, Table 2). Authors say RL superiority not demonstrated; gain came from heuristic components (sec 7.3).

### B6. BOPTEST ADRENALIN smart-building HVAC challenge (2024)
- Paper: https://eta-publications.lbl.gov/publications/smart-building-hvac-control (JBPS 2026, DOI 10.1080/19401493.2026.2656363) - full text NOT read.
- 138 participants, 9% valid final-stage (abstract page). Thermal energy cost reductions 36-76% vs baseline across scenarios (abstract page).
- EPFL winners "placed first, third and fourth" with data-driven MPC, human-preference optimisation, Bayesian optimisation (https://actu.epfl.ch/news/la-wins-the-boptest-challenge-smart-building-hvac-).
- Codalab competition page: https://codalab.lisn.upsaclay.fr/competitions/19660 (no results visible).

---

## C. Data-centre and building-plant control

### C1. DeepMind data centre cooling (2016)
- URL: https://deepmind.google/blog/deepmind-ai-reduces-google-data-centre-cooling-bill-by-40/
- Ensemble NNs predict average future PUE; two more ensembles predict temperature and pressure over next hour; candidate actions simulated and checked against operating limits (blog). Cooling energy -40%, PUE overhead -15%. Constraints and candidate search details not given.
- Baseline was a human-tuned rule system, so the gain is not measured against a model-based baseline.

### C2. Google 2018 MPC for data centre cooling (Lazic et al.)
- URL: https://papers.NeurIPS.cc/paper_files/paper/2018/file/059fdcd96baeb75112f09fa1dcc740cc-Paper.pdf
- Linear ARX model with exogenous inputs (5 past steps), re-optimised each step, quadratic cost, ~1.2K variables (sec 4.1-4.3). Cost ratio vs local PID 94% and 90.7% (sec 5.2); quadratic cost proxy about 18% lower (Table 3).
- Two named drivers: (i) explicit exploration data (random-walk) gave a better model than a week of historical PID data (sec 5.1, Table 2); (ii) joint control of all AHUs plus running process variables at slightly higher values (sec 5.2, 6).
- Only the first action is executed; temperatures are soft, not hard constraints (sec 4.3).

### C3. Meta simulator-based RL for DC cooling (2024)
- URL: https://engineering.fb.com/2024/09/10/data-center-engineering/simulator-based-reinforcement-learning-for-data-center-cooling-optimization/
- Physics-based simulator; agent sets the supply-airflow setpoint because the article says that lever has the greatest impact; reports fan energy -20% and water -4% vs the BMS setpoint (article). Transfer method not detailed.

### C4. Learned terminal cost in convex MPC for building control (MPC-CL)
- URL: https://arxiv.org/pdf/2210.10203 (Arroyo et al., "From Model-Based to Model-Free")
- Exact model assumed (A.1) and perfect forecasts (A.2): so the comparison is fair for a physics baseline.
- Learned linear terminal cost per time interval, trained by differentiating through the MPC (sec 3.4, 3.6, 4.1). With a 1-hour lookahead, MPC-CL cost 1071 vs 1067 for 4-hour plain MPC and 1315 for 1-hour plain MPC (19% better at same lookahead) (sec 5.3.1, TOU). DPC with 15-min lookahead had 1.8% error vs optimal (sec 5.3.2).
- Learned policy pre-cools around 10-11 am for load shifting (sec 5.3.2). Failure: on a hot restrictive-power day the RL policy did not pre-cool enough (sec 5.3.3).

### C5. Zero-shot PEARL (online model-based RL for building control)
- URL: https://arxiv.org/pdf/2206.14191
- Oracle with 10 years of pretraining only 1.3-2.5% lower emissions than PEARL (sec 5.1). Planner choice (MPPI vs random shooting) mattered more than network type (sec 5.3). RL only beat RBC in one of three buildings (sec 5.1).

### C6. Domain-randomised RL vs MPC (NOMAD-RL)
- URL: https://arxiv.org/pdf/2609.05822
- NOMAD-RL: 14.5% more costly than per-zone MPC with exact model in a 3-zone building; 46.6% more costly than MPC in shifted single zone (sec 3.1-3.2). No held-out unseen-building test (sec 4).

### C7. District heating supply temperature (DQN)
- URL: https://arxiv.org/pdf/2012.09508
- Optimised linear water curve (PSO-tuned) and tuned PID as baselines; DRL energy savings only 2.15-2.19% vs baseline on 11 apartments (Table 1). Authors: the optimised baseline is already strong (sec 3). Trained on 7 cities' weather, tested on an unseen city.

---

## D. Residual, rollout and structured-policy methods

### D1. Residual Policy Learning
- URL: https://arxiv.org/pdf/1812.06298v2.pdf
- pi = pi_base + f_theta, residual zero-initialised so it does not start worse (sec IV-A). Two-frame averaging helped in noise (sec IV-C).
- Gains over base: Push ~0.5 -> ~1.0, PickAndPlace 0.5 -> 1.0 after ~1M steps (~10x faster than scratch); NoisyHook 0.15 -> ~0.8; ComplexHook 0.55 -> just under 0.8 (sec V-E, table). Limit: needs a good base policy; base controller must be imperfect but decent (sec VI).

### D2. Rollout (Bertsekas survey)
- URL: https://www.mit.edu/~dimitrib/Rollouts_Survey.pdf
- One-step lookahead on a heuristic's cost-to-go guarantees no worse cost than the base heuristic under sequential consistency/improvement (Props 1-2, sec 1-2). Parallel rollout: combine several base heuristics by min cost (sec 2.1). No numerical experiments (sec 1 says gains "often dramatic").

### D3. Differentiable simulator + structured policy (HDPO) for inventory
- URL: https://arxiv.org/pdf/2306.11246
- HDPO average gaps to known optimum 0.03-0.35% (sec 3.3, Tables 1, 4). Generic deep RL (A3C) 3.0-6.7% gaps on Zipkin instances; capped base-stock up to 1.63% (Table 2).
- Vanilla network overfit: cost up 22% with 16 scenarios and 50 stores; symmetry-aware shared-store network within 5% of best and within 10% with only 2 training scenarios (sec 4.1-4.3).

### D4. Wind-farm yaw RL
- URL: https://arxiv.org/html/2506.06204v2
- Reward defined as relative gain over a perfect-tracking baseline; learned policy gains up to 14% in high-wake cases vs a heuristic baseline, loses in low-wake cases (sec 4.3). Cited reason: unclear, possibly architecture or reward (sec 4.3).

### D5. Elevator group control
- URL: https://arxiv.org/html/2507.00011v1
- RL beats a strong ETD heuristic by about 2 s per passenger (~10% wait) but uses more energy; no energy savings reported (sec 3.1, 4). Trade-off fixed by reward weights (sec 4).

### D6. EV charging with unknown departure (decision-focused forecasting)
- URL: https://arxiv.org/pdf/2606.19199
- RL with real departure times reduced reward penalty -167 -> -115 (about 31% better than no forecast; Table 1). Decision-focused forecaster gives about 14% reward gain over no forecast in its best setting, 5% over MSE forecaster (sec 4-5). Limitations: small simulated data, no MPC comparison.

### D7. Traffic signals and other searches
- Searches for traffic-signal "gains disappear" studies returned no usable page; not read.

---

## E. Conservative / hidden-set robustness observations
- Competition overview (A1) and A2 agree: public subset rotating; stress set exposed tuning overfit (A2 sec 6).
- L2RPN (B4): top public leader lost 10 points on hidden test (sec 4.3).
- Lux/Kaggle game-agent searches returned no usable write-ups; not read.

---

## F. Could not read / limitations
- ADRENALIN full paper (JBPS, Taylor & Francis): abstract only.
- CityLearn 2022 winners' per-building numbers: only in figure B.1, not read.
- DeepMind 2016 full paper / constraint list: not available.
- Greenhouse 4th edition: no full paper text for IDEAS; second-place (AgriFusion) method not described beyond press.
- Elevator and traffic figures: not in text.
- HDPO sections 5.6-5.7 truncated in the fetch.
- Kaggle public write-ups for the 2026 Smart Buildings competition: none found.
- Could not access SBSim leaderboard, our simulator or the public leader's method; all leader-gap conclusions are inference.
