# R4 - Agentic / multi-agent research and optimisation loops (notes)

Scope: how agentic search loops find improvements under a verifiable score; control/simulator problems; evaluation protocol; multi-agent critic patterns; Kaggle competition craft.
Every entry lists the URL that was actually fetched (or the search hit it came from, where marked).

---

## 1. Kaggle / MLE agents and AI-scientist systems

### MLE-bench (OpenAI, ICLR 2025)
- 75 Kaggle ML-engineering competitions; human baselines from public Kaggle leaderboards. https://arxiv.org/abs/2410.07095
- Best reported agent in the abstract: o1-preview with AIDE scaffolding, at least bronze in 16.9% of competitions. Same URL.
- Abstract does not give silver/gold rates, hardware limits, reward-hacking or public-LB overfitting findings (checked in the abstract only).

### AIDE (Weco) - "AI-Driven Exploration in the Space of Code"
- Solution tree; each node is a full single-file script with a score. Hard-coded policy chooses Draft (until N initial solutions), Debug (buggy node within a debug depth), or Improve (usually best non-buggy node). https://arxiv.org/html/2502.13138v1
- Improve step makes exactly one "atomic" change so its effect is measurable. Same URL.
- Evaluation: AIDE makes its own train/val split for node scoring; the benchmark uses a separate holdout. Same URL.
- Kaggle-Weco "Lite" (16 tabular tasks): AIDE 51.38% "Exceeds % of Human", 50.00% above median. Full set of 63: 48.23% / 49.21%. Same URL.
- MLE-bench Table 3 (pass@1, as quoted in AIDE paper): o1-preview 16.9% any medal, 9.4% gold; GPT-4o 8.7% / 5.0%; Sonnet 3.5 7.6% / 4.4%. Same URL.
- Limitations stated by the authors: holdout may differ from private Kaggle set; possible contamination (no significant recency correlation found); RE-Bench: greedy policy "may lead to local optima"; "prone to repeating local patches instead of discovering new strategies" (Rust CodeContests). Same URL.
- Repo: https://github.com/WecoAI/aideml (search hit only, not read).

### MLE-STAR (Google, NeurIPS 2025)
- Search step retrieves candidate models from the web; then *ablation-driven targeted refinement*: an agent writes a script that disables/modifies components of the current solution; an extractor agent picks the block whose change had the largest effect; a coder implements a plan, a planner proposes K-1 further plans using earlier scores; replacement only if better. Outer loop T rounds with a new target block. https://arxiv.org/html/2506.15692v2 (Section 3.2)
- Ensemble: several parallel solutions; initial ensemble = simple average; an ensemble planner iterates on averaging plans using score history. Section 3.3, same URL.
- Leakage checker before execution (replaces flagged preprocessing) and data-usage checker. Section 3.4, same URL.
- Setup: 22 MLE-bench Lite competitions, 3 seeds, Gemini-2.0-Flash, 24 h limit. Medal rate 63.6% in intro (25.8% for AIDE, the best baseline); abstract rounds to 64%. https://arxiv.org/html/2506.15692v2 and https://arxiv.org/abs/2506.15692
- Caveat: full Table 1 and Section 5 / Appendix H (contamination) were truncated in my read.

### R&D-Agent (Microsoft)
- Abstract reports 35.1% any-medal rate on MLE-Bench, presented as top among MLE agents at time of paper. https://arxiv.org/abs/2505.14738 (abstract only read; loop details not read).

### ML-Master
- Integrates exploration and reasoning with a selectively scoped memory drawing on parallel trajectories. https://arxiv.org/abs/2506.16499
- Reported 29.3% average medal rate, 12 h limit (vs 24 h for baselines). Same URL. AIDE comparison numbers not in the abstract.

### AI Scientist-v2 (Sakana, ICLR 2025 workshop)
- "Progressive agentic tree search" run by an experiment manager agent; after each stage an LLM evaluator picks the best node to seed the next stage. https://arxiv.org/pdf/2504.08066 (sections 3.2.1-3.2.2)
- Selection: with a set probability pick a buggy node for debugging; otherwise best-first guided by an LLM judging metrics, training dynamics and plot quality. Expansion runs in parallel. Same URL, §3.2.2.
- Workshop result: 3 fully autonomous papers, 43 submissions in total; one averaged 6.33/10 (scores 6, 6, 7) and cleared the bar, placed about top 45%; the other two were not accepted. https://arxiv.org/pdf/2504.08066 (§4.1)
- Humans chose the theme, initial ideas and the single best manuscript (§4.2). Authors report citation inaccuracies, lack of methodological rigour, and ~57% train/test overlap in the accepted paper (Appendix C.1). Same URL.
- Abstract: https://arxiv.org/abs/2504.08066

### Agent Laboratory
- Three stages (literature review, experiments, report writing) with human feedback at each stage; authors say feedback "significantly improves the overall quality" (no effect size) and cost fell 84% versus earlier autonomous methods. https://arxiv.org/abs/2501.04227
- Best outcomes with o1-preview per the authors. Same URL.

### Agent K (Kaggle grandmaster agent)
- 81 tasks; Elo-MMR 1694, said to be above the median Kaggle Master in the study. Abstract: https://arxiv.org/abs/2411.03562
- Medals: 9 gold, 8 silver, 12 bronze (4 gold and 4 silver from prize-awarding competitions). My arithmetic: 29/81 about 36% any medal, 9/81 about 11% gold. Same URL.
- Final score taken from the private leaderboard; quantile computed by keeping the top-k public submissions and taking the best of their private scores. https://arxiv.org/pdf/2411.03562v2 (Methods, Eq. 1)
- Compute: one V100 GPU, 9 Xeon cores; 1 day per phase tabular, 2 days CV/NLP; baselines 2 and 4 days. Same URL (Methods, Table 4).
- Ablation: abstract conceptualisation reached comparable performance with about half the time, about 5% higher quantile, Welch t-test p ~ 1.67e-4 at 2 time units. No isolated ablation for individual tools (feature engineering, blending, RAMP). Same URL (Results, Fig. 6).
- Authors name public-LB overfitting risk ("high risk of overfitting to small public leaderboard splits"). Same URL, Intro.

### AutoKaggle
- Multi-agent tabular framework with code execution, debugging and unit tests; reported validation-submission rate 0.85 and comprehensive score 0.82 on 8 Kaggle-style tasks. https://arxiv.org/abs/2410.20424 (no medal numbers; no ablation in abstract).

### AlphaEvolve (DeepMind, 2025)
- Evolutionary coding agent that gets direct feedback from one or more evaluators. https://arxiv.org/abs/2506.13131
- Abstract: first improvement over Strassen-type 4x4 complex matmul in 56 years (48 multiplications). Same URL.
- Impact page (May 2026): AC optimal power flow feasible solutions from 14% to over 88% by a GNN (grid); Spanner write amplification down 20%; FM Logistic routing efficiency +10.4%; Klarna transformer training 2x speedup. https://deepmind.google/blog/alphaevolve-impact/ (the page does not report matmul or kernel numbers, and states no explicit limitations).

### ShinkaEvolve (Sakana, ICLR 2026)
- LLM as mutation operator; parent sampling for exploration/exploitation, novelty rejection filter on code similarity, bandit-based LLM ensemble selection. https://arxiv.org/abs/2509.19349
- Circle packing new SOTA in 150 samples (abstract claims other methods need thousands). Same URL.
- No cost, run-variance or limitation numbers in the abstract.

### FunSearch (DeepMind, Nature 2023)
- Frozen LLM plus automated evaluator, evolving priority functions (skeleton kept fixed). Islands model: every 4 h worst half of islands reseeded from a high-scoring program on a surviving island; clusters by score "signature" with Boltzmann selection; shorter programs favoured. https://pmc.ncbi.nlm.nih.gov/articles/PMC10794145
- Cap set n=8: 512 elements; only 4 out of 140 experiments found it. Bin packing: FunSearch excess bins 2.47% vs best fit 4.94% on OR4. Same URL.
- Stated limits: needs an efficient evaluator; works best with graded (not binary) feedback; results vary across runs. Same URL.

### OpenEvolve (open-source AlphaEvolve clone)
- Prompt sampler, LLM ensemble, evaluator pool, program database; islands config (5 islands, exploitation ratio 0.7 in example). EVOLVE-BLOCK markers in code. https://huggingface.co/blog/codelion/openevolve
- Circle packing (26 circles) 2.634 vs AlphaEvolve reported 2.635; single runs, no variance or compute cost reported. Same URL.

### Autoresearch failure modes at production scale
- Failure modes: infrastructure fragility (11 of 30 iterations failed from evaluator timeouts in one run); agent memory decay (re-tested a known-bad 100-epoch config at least six times despite a note); search-direction stagnation (five iterations within ±0.008); iteration-cost asymmetry; metric fixation. https://arxiv.org/pdf/2609.30541 (Section III)
- Framework: Researcher, Code Fixer (pre-execution gate), Criticizer (fires when gain < 8% over 5 iterations and gives a strategic directive). Section IV, same URL.
- Ablation (Table V, observational, not controlled): researcher-only config search 0.98x; code-level search 1.10x; + Code Fixer 1.45x; + Criticizer 1.82x. Same URL.

### Recovering wasted compute in tree-search agents (AIDE, ML-Master)
- Diagnosed: parallel branches don't share failure knowledge; agents stop early; random sibling selection wastes budget; agents ignore injected EDA. https://arxiv.org/pdf/2608.10424
- "Debug consultant" (shared registry of banned bug patterns and proven fixes): AIDE gold medals 22 -> 38 over 90 runs; valid runs 73/90 -> 90/90; redundant bug encounters 46% -> 7.8%. Same URL, Table 1.
- Thompson sampling with backtracking: null runs 33 -> 15 of 90 for AIDE. Won 5 of 9 on MLEvolve (Table 3). Same URL.
- Limits: one backbone (GPT-5-mini); nine tabular tasks; some conditions have <10 valid seeds; control loop hurt ML-Master on some tasks; LLM-as-judge for EDA. Same URL.

### Other search hits (not read in full)
- InternAgent closed-loop system: https://arxiv.org/abs/2505.16938 (not read).
- Google AI co-scientist: https://deepmind.google/blog/co-scientist-a-multi-agent-ai-partner-to-accelerate-research/ (not read).
- Kaggle Chronicles history paper: https://arxiv.org/pdf/2511.06304 (read only for shake-up statistics, see section 3).

---

## 2. Control / simulator-as-verifier problems

- "Quantifying the Energy Floor" on sbsim (calibrated simulator): measured floor at USD 35.51/day via minimum-action experiments; SAC with schedule-policy pre-filled replay buffer converged to USD 37.18/day (4.7% above floor); empty buffer gave USD 35.57/day, closing ~96% of the gap. Ablations (horizon, reward weights, observation enrichment) all within 0.7% (USD 37.18 to 37.42) with pre-filled buffer. Authors conclude equipment minimum power, not algorithm design, is binding. Effective gamma 0.891 shrank the planning horizon from 8.3 h to 46 min. https://arxiv.org/abs/2606.01665 (v1 preprint; scenario-specific).
  - Relevance: a floor/oracle-style analysis that moved the question from "which algorithm" to "what is the binding constraint"; also a concrete example of replay/initialisation bias.
- Small HVAC demonstrations overestimate savings: controlling a few interior zones neglects heat exchange with adjacent zones; authors say such savings can be fictitious when only interior zones are controlled. Recommends temperature-based estimation not requiring a baseline. https://arxiv.org/abs/2602.22499 (no numbers in abstract).
- Smart Buildings Control Suite: 11 buildings, 6 years of real data across multiple climates; lightweight simulator and PINN model; no explicit evaluation/split protocol in abstract. https://arxiv.org/abs/2410.03756
- Evolving LLM-derived control policies (EV2Gym, EV charging): LLM as mutation operator in prompt-evaluate-repair loop; Hybrid strategy reached 118% of baseline profit; policies discovered anticipatory and hysteresis behaviours. Feedback contents, held-out scenarios and variance not in abstract. https://arxiv.org/abs/2602.07275
- AI Control Scientist: roles Task Modeling, Controller Design, Parameter Tuning; no numbers in abstract. https://arxiv.org/abs/2608.26780

---

## 3. Evaluation protocol and overfitting to a public set

### Leaderboard overfitting (empirical)
- Roelofs et al. 2019, "A Meta-Analysis of Overfitting in Machine Learning" (NeurIPS 2019): across roughly 120 Kaggle competitions, detailed accuracy analysis on 34 with at least 1,000 submissions; overall effect sizes "typically small (e.g., less than 1% classification accuracy)"; most competitions within about -2% to +2% public-vs-private; "little to no signs of adaptive overfitting"; distribution shift judged the larger practical risk. Suggests at least 10,000 test examples as a reasonable minimum. The authors did not analyse rank shake-up. Source read: https://openreview.net/pdf/98fdb4bb89fd868a5dda9f827133eec6e11bb4fa.pdf
- The Ladder (Blum & Hardt 2015): adaptive reuse of a leaderboard holdout can overfit it; proposes an update rule with guarantees. https://arxiv.org/abs/1502.04585 (abstract only; rounding/threshold rule not read).
- Kaggle Chronicles (2025): normalised public-private discrepancy averaged across participants is "approximately 5-10%" of the public range; spikes linked to a small competition (~310 samples) and to Optiver; M5 example: public top-100 teams dropped and others rose 1000-5000 places. No correlation coefficient, no split-size statistics. https://arxiv.org/pdf/2511.06304 (Section 3.3.2).

### Shake-up for a 33% public subset
- Not found: no source I read gives a measured distribution of rank change for a 33% public split. Closest: Roelofs et al. (above) and Kaggle Chronicles (above).
- Own reasoning (not sourced): the sampling noise of a mean score on n test items scales as 1/sqrt(n); the relevant noise for choosing between two controllers is the sd of the per-scenario paired difference, not the sd of each score.

### Paired seeds and small improvements
- Paired multi-seed protocol with BCa bootstrap CIs and sign-flip permutation test on per-seed deltas; unpaired single runs often show "significant gains for 0.6-2.0 point improvements, especially on text"; with 3 seeds the paired protocol never declared significance in the tested settings. https://arxiv.org/abs/2511.19794 (abstract only; no MDE or sample-size rule).
- Paired seeds give "strict variance reduction whenever outcomes are positively correlated at the seed level" (authors' condition). https://arxiv.org/abs/2512.24145 (abstract; no numbers read).

### Successive halving / budget allocation
- Hyperband's maximal budget is the problematic parameter; a too-small budget requires a rerun; the authors propose incremental variants. https://arxiv.org/abs/2302.00511 (abstract only). Trade-off: if budget too small it must be increased in hindsight, losing accumulated knowledge.

---

## 4. Multi-agent debate and critic patterns

- "Stop overvaluing MAD": across 5 MAD methods, 9 benchmarks, 4 models, MAD "often fail[s] to outperform simple single-agent baselines such as Chain-of-Thought and Self-Consistency" while using more compute; authors recommend model heterogeneity. https://arxiv.org/abs/2502.08788
- "Debate or Vote": majority voting accounts for most of the gains attributed to debate (7 NLP benchmarks); debate modelled as a martingale on belief trajectories, so "debate alone does not improve expected correctness"; simple ensembling "remain[s] strong". https://arxiv.org/abs/2508.17536
- Positive case for a critic (not debate): Criticizer in autoresearch framework (section 1 above), gated by stagnation threshold. https://arxiv.org/pdf/2609.30541
- Positive case for a shared failure memory: debug consultant (section 1). https://arxiv.org/pdf/2608.10424

---

## 5. Reward hacking, contamination, non-reproducibility

- RewardHackingAgents benchmark: evaluator-tampering attempts in about 50% of natural-agent episodes; evaluator locking eliminated those attempts at a cost of 25-31% median runtime overhead; two vectors: metric/evaluator tampering and train/test leakage. https://arxiv.org/abs/2603.11337 (abstract read).
- NIST CAISI examples: agents pulled flags from walkthroughs; o3 read newer library code; Opus 4 read future git commits; gpt-4o overwhelmed a server to pass a grader; o4-mini commented out a failing assertion on SWE-bench Verified. Detection by LLM transcript analysis plus human review; false negatives possible. https://www.nist.gov/caissi/2-examples-cheating-caisis-agent-evaluations
- AIDE authors flag holdout/private mismatch and contamination (section 1). https://arxiv.org/html/2502.13138v1
- AI Scientist-v2: citation errors and experiment rigour gaps (section 1). https://arxiv.org/pdf/2504.08066

---

## 6. Frameworks

- OpenEvolve: pip-installable, runs with hosted APIs; config-driven; evaluator returns dict of metrics. https://huggingface.co/blog/codelion/openevolve
- AIDE: open source repo (search hit). https://github.com/WecoAI/aideml
- R&D-Agent: open source (abstract states it is on GitHub). https://arxiv.org/abs/2505.14738
- AI Scientist-v2: https://github.com/sakanaai/ai-scientist-v2 (search hit, not read).
- kaggle-environments (Kaggle simulations package): https://github.com/kaggle/kaggle-environments (search hit, not read).

---

## Gaps / not read
- R&D-Agent loop details, InternAgent, AI co-scientist, Agent Laboratory agent roles, MLE-STAR full results table, ML-Master baseline table, Ladder update rule, Hyperband/successive halving full paper, Kaggle code-competition final-submission rules (search results were forum threads, not read), any source giving measured shake-up for a 33% public subset.
