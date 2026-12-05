# R1 - Optimal start / warm-up under random arrivals (research notes)

Scope: stochastic start-time control for HVAC with random occupancy arrival. Sources read by WebFetch unless marked "snippet only".
Model facts used for my own checks are from the shared project context (per-person arrival hazard 1/36 per 5-min step, 6:00-12:59).

## A. Sourced findings (with URL)

### A1. Occupancy-driven MPC, online occupancy model (single zone simulation)
- URL: https://arxiv.org/pdf/1403.4662 (Model Predictive HVAC Control with Online Occupancy Model)
- Two-state periodic Markov occupancy, Bayesian online update, forgetting factor lambda = 0.974 best (Sec 4.2, 6.2).
- Stage cost weights discomfort by occupancy probability Gamma: g = Gamma*beta*(x - tau)^2 + r|u| (Sec 5, Eq 20). Future occupancy taken from current observation, avoiding 2^N trajectories (Eqs 21-22).
- Table 1 (two months, one zone): MPC 2493 kWh (19% below schedule), 270 total discomfort; occupancy-triggered 2237 kWh (27% below schedule) but 396 discomfort; scheduled 3088 kWh, discomfort 108. So energy-saving triggered control paid ~3.7x the discomfort of the schedule. Caveat: author's own schedule baseline, one zone.

### A2. Expected-discomfort planning with probabilistic occupancy (AdaHeat)
- URL: https://eprints.soton.ac.uk/374066/1/AdaHeat2015.pdf
- Expected discomfort = occupancy probability x |deviation| (Sec 3.1/3.4); planner minimises weighted expected discomfort + cost via DP/shortest path over 1 h horizon, 5-min steps; replans each step (Sec 3.4, 4.2).
- Occupancy from schedule-based predictor, median accuracy ~80% (Sec 4.3). Thermal model is 3-state gray box with EKF-estimated coefficients; 95th pct error 0.95 C at 2 h (Sec 3.2, 4.2).
- No percentage energy saving reported; always-off gives ~154 C.h discomfort at zero cost (Fig 1-2). Single house, single winter day.
- Takeaway: exactly the "probability-weighted penalty" structure needed for our per-zone problem.

### A3. Residential occupancy-aware HVAC: value of perfect forecast and reactive override
- URL: https://nrel.gov/docs/fy21osti/78401.pdf (Turley et al. 2020, Energies 13, 5396)
- Predicted occupancy (non-probabilistic, hourly-average threshold) state-matching error 8-44% across homes (Sec 2.3, Table 5).
- Energy savings / unmet occupied time (Tables 9-10): reactive 9.1% / 2.6%; predictive universal 10.9% / 7.3%; hybrid (prediction + reactive override for missed arrivals) 4.3% / 2.0%; hybrid tuned 5.7% / 2.1%; conventional 0% / 2.4%.
- MPC Atlanta: predicted occupancy 7.5% and 10.4% savings; perfect forecast 12.9% and 13.3% savings, discomfort 21.0 Kh in both (Sec 5.4). Perfect forecast improved savings by 5.4 and 2.9 percentage points.
- Takeaway: forecast error is costly; a reactive override for unpredicted arrivals removes the comfort loss of pure prediction (but also much of the saving). Relevant: our oracle gap is the analogue of this "perfect forecast" gain.

### A4. Discomfort vs energy vs forecast accuracy (university office, simulation)
- URL: https://arxiv.org/pdf/1705.02058 (A Systematic Approach for Exploring Tradeoffs in Predictive HVAC Control)
- Reducing occupancy false-positive rate 25% -> 15% saved ~7.3% energy; 15% -> 5% saved ~9.3% (Sec 5.1). Reducing false-negative rate 25% -> 15% cut daily MissTime by 13.5% (Sec 5.3).
- The paper has no true perfect-vs-imperfect comparison; the "Oracle" is only conceptual (Sec 3).
- Takeaway: occupancy error matters asymmetrically; false positives (heating an empty zone) cost energy at roughly 7-9% per 10 points, not a huge share.

### A5. Scenario/chance-constrained MPC and the energy-vs-violation trade-off
- URL: https://arxiv.org/pdf/2412.09238 (Disturbance-Adaptive Data-Driven Predictive Control, DAD-DPC)
- Stochastic MPC usually needs disturbance distributions that are hard to get (Sec I, II-B). Adaptive violation budget alpha: at a 5% violation target, energy was 69.9%, 88.8%, 72.9% of default controller on BOPTEST cases 1-3 (Table V). Tightening from 10% to 5% violations raised energy 2.8-5.0% and cut violations 40-80% (Sec IV-V).
- Takeaway: a violation-rate budget is a clean knob; the quantile alpha in our rule plays the same role.
- URL: https://ar5iv.labs.arxiv.org/html/2012.02011 (Scenario-based NMPC for building heating). Abstract/intro only: says deterministic MPC depends heavily on forecast quality; occupancy treated as a fixed weekly schedule (Sec 2.1). No numbers retrieved (truncated).
- URL: https://repository.tudelft.nl/record/uuid:79c32ad4-f1de-4669-b110-4e3bb884f419 (TU Delft scenario-based MPC office heating). Abstract only, no numbers.

### A6. Approximate DP / exit-time formulation with occupant behaviour
- URL: https://engineering.purdue.edu/~jianghai/Publication/ACC2018_BuildingADP.pdf
- Defines a discounted cost with an exit-time term; value iteration converges (Theorem 1). Occupant preference modelled as Markov with probabilities depending on indoor temperature. Average cost 168 (ADP) vs 245 (LQR), ~31% lower on this combined comfort+effort cost (derived from the averages). Energy and violation not reported separately. Occupant arrival itself is not modelled.
- Takeaway: scenario MPC "assumes fixed disturbance distributions", so the authors argue DP is the route when occupancy depends on the state; our arrival process does not depend on the state, so a fixed-distribution approach is adequate.

### A7. Optimal-start / just-in-time start in scheduled buildings
- URL: https://re.public.polimi.it/bitstream/11311/1278362/1/energies-17-04401-v2.pdf (warehouse, EnergyPlus, Bologna)
- Start time = predicted ramp-up duration + safety margin (20 min office, 44 min storage conservative; 4 and 6 min semi-conservative). Occupancy NOT modelled (fixed 7-17 schedule). Whole-building saving 7.6% (conservative) to ~10% (semi-conservative) vs fixed schedule (Table 9; text and table labels disagree).
- Takeaway: in a fixed-schedule setback, just-in-time start saves ~8-10%; this is a bigger gap than our current 1 h ramp, which is already a quasi-fixed lead, so expect much less here.

### A8. Optimal-start PNNL field study (rooftop units)
- URL: https://www.osti.gov/biblio/2440867 (Implementation and validation of optimal start control strategy for air conditioners and heat pumps, Applied Thermal Engineering 257A)
- Current practice starts 60-120 min before occupancy on fixed schedules, identified as energy-wasteful. Four data-based optimal-start methods saved 2-5 kWh/day/unit; savings larger in heating season. All four models performed poorly on Mondays, where shorter starts gave larger errors. No numeric comfort error reported. Model structures and start-time formula not visible in the abstract page.

### A9. Long/early warm-up ramps and flat optimum (academic building, field test)
- URL: https://escholarship.org/content/qt6zw3x4rt/qt6zw3x4rt.pdf (ASHRAE-style optimal start and morning warm-up study, climate zone 3B)
- Compares Setback (1.5 h warm-up), Long Warmup (3 h, optimal start tuning), No Setback. Long Warmup: heating energy "little measurable difference" from baseline; supply-fan energy ~10% lower (limited data). Peak load reduced more on colder mornings. No comfort metrics. Authors note limited days and no lead-time sweep beyond 1.5 vs 3 h.
- Takeaway: doubling the lead did not change heating energy measurably. Supports a flat optimum for lead time.

### A10. Precooling / thermal mass is lossy for energy, can win on cost
- URL: https://www.osti.gov/biblio/2496207 (PNNL, simulation-based parametric analysis of optimal precooling for demand flexibility)
- Precooling increases total energy use ("energy penalty") but can save cost; savings bigger in heavy-mass buildings; 225 simulations (3 mass levels x 5 outdoor profiles x 15 TOU plans). Cooling load mattered more than outdoor conditions. No percentages in the summary.
- URL: https://eta-publications.lbl.gov/sites/default/files/409braun-october.pdf (Braun, Chicago/Seattle/Boston/Miami/Phoenix precool field and simulation)
- Under favourable rates, cost fell 17-23% (light to extended precool) and ~41% (max discharge) vs night setup in Chicago. Total energy can rise because envelope gains increase: Seattle energy cost rose 18-25% under near-flat rates. Earlier start (1 A.M. vs 3 A.M.) and discharge into on-peak helped. Seattle negative savings -10% to -20%. Warm sunny climates gave smaller relative savings. Night ventilation / chiller-efficiency benefits were suggested but not quantified.
- Takeaway: pre-conditioning wins when price spread or demand charges pay for the energy penalty. Our reward has no price spread (per shared context), so it should lose on energy; the only win is comfort penalty avoidance.

### A11. Vacancy is not automatically an opportunity
- URL: https://wcec.ucdavis.edu/wp-content/uploads/2016/07/Occupancy-Sensing-Thermostats.pdf (Pritoni, Woolley, Modera, Energy and Buildings 127, 2016)
- Academic-period savings from occupancy-responsive setback were 0-10% cooling and ~6-8% heating; non-academic cooling 21-29%. Section 4.1: short, scattered vacancies lead to little temperature drift and recovery energy offsets savings; synchronised vacancies save more.
- Takeaway: for our random per-person arrival with short gaps, recovery energy can eat much of the gain. Supports keeping a tight, short warm-up.

### A12. Occupancy-count estimation accuracy (Bayesian and regression)
- URL: https://arxiv.org/pdf/1706.05286v1 (CD-HOC, CO2-based occupancy counting)
- Exact-count accuracy 94.3-94.7% in an academic staff room vs 90.4% SVR; cinema only 46-48% exact. Forecast horizon up to 10 days lost ~6.9% accuracy (Sec 5.2-5.3). Bayesian methods cited only in related work.
- URL: https://nrel.gov/docs/fy21osti/78401.pdf again for 8-44% occupancy prediction error.
- Takeaway: count sensing from building-level signal is accurate in some rooms, poor in others; per-zone identity is not recoverable from a single building count.

### A13. Deadline/stochastic-deadline heating (DP/MDP for water heating)
- URL: https://arxiv.org/html/2601.18123 (Deadline-aware energy-efficient control of domestic water heater)
- Deadline is deterministic here, not random. Savings are against bang-bang (PPO 26% at 30 steps, 69% at 90 steps), a weak baseline. Not transferable to our case except the MDP framing.

### A14. Coarse ASHRAE/handbook statements
- URL: https://handbook.ashrae.org/Handbooks/A19/IP/a19_ch43/a19_ch43_ip.aspx (ASHRAE Handbook, HVAC Applications ch.43 Supervisory control)
- No section gives an optimal-start lead rule; says building thermal response and internal-gain forecast models "e.g., learned by the controller" support optimal start. Precool strategies "work best when dynamic optimization is applied using forecasts". No savings for optimal start given.

### A15. ETA field study of setback / optimal start (general)
- URL: https://eta-publications.lbl.gov/sites/default/files/2026-11/field-measured_energy_savings_0.pdf (ASHRAE G36 field savings)
- Only 2-60% HVAC savings for the G36 scope overall, median 21%; optimal start not measured as a separate strategy. Not useful for numbers on start time.

## B. Not read / blocked
- https://ojs.aaai.org/index.php/AAAI/article/view/7802/7661 : blocked by bot protection (Anubis). Repeatedly surfaced in searches for stochastic/occupancy HVAC; could not verify content.
- https://www.aaltodoc.aalto.fi/... (Bayesian CO2 occupancy filter): blocked by Anubis; the arXiv CD-HOC paper was read instead, which is a different method.
- https://www.dcsc.tudelft.nl/~bdeschutter/pub/rep/19_011.pdf : redirected to a department home page; not followed.
- https://bies.lbl.gov/publications/implications-office-building-thermal : redirect not followed; osti 6090119 read instead (no numbers).
- G36 (ASHRAE guideline PDF) and the full escholarship G36 self-tuning paper: not fetched; ASHRAE/escholarship optimal-start chapter details (ramp rule, self-tuning) NOT confirmed.
- No Fairbanks / cold-climate specific optimal-start study found (one search, results general; the Alaska heat-pump and thermal-mass hits were not about start timing).
- No closed-form stochastic-arrival optimal-start result found in the literature via search; the derivation in section C is mine, not sourced.

## C. My derivations (NOT sourced; check before use)

### C1. Quantile (newsvendor) rule for the reach-band time
Zone temperature approaches band from setback with first-order dynamics. Let x be the time the zone reaches the band. Let A be the first-arrival time of a person in the zone (random). Cost:
  J(x) = c_e * E[(A - x)^+]  (warm but unoccupied)  +  c_p * E[(x - A)^+]  (occupied but cold)
dJ/dx = -c_e * P(A > x) + c_p * P(A < x) = 0  =>  F_A(x*) = c_e / (c_e + c_p).
So the reach-band time is the alpha-quantile of the arrival distribution, alpha = c_e/(c_e+c_p).
- Per-person hazard h = 1/36 per 5-min step. For one person: P(A <= k steps after 6:00) = 1-(35/36)^k.
- Quantile times (1 person, from 6:00): alpha 0.3 -> 7:04; 0.5 -> 8:03; 0.7 -> 9:34; 0.9 -> 12:50.
- For two persons, first-arrival hazard doubles: alpha 0.5 -> 7:02.
- Check against the shared-context figure: P(zone has an arrival in the first hour, 12 steps) = 0.29 (1 person), 0.49 (2 persons); a 50/50 mix gives ~0.39. The stated 46% implies slightly more 2-person zones or different step counting. Consistent enough.
- Time-varying alpha: c_e(t) is proportional to the envelope heat loss rate, roughly UA*(T_band - T_out(t)), which is largest at the coldest pre-dawn hours (Fairbanks). So alpha should be smaller (earlier reach) when cheap, and the loss is largest at 4-7 h, which matches the measured 44% of Fairbanks loss in hours 4-7 only if the penalty is dominant. Expect alpha(t) to vary with T_out.

### C2. Probability-threshold policy (AdaHeat-type, practical form)
Heat to the band when P(zone occupied within the next L minutes) >= alpha, where L is the rise time from the RLS model. Equivalent to C1 with a model-based lead. Parameters: alpha in [0.2, 0.8]; prior people-per-zone n in {1, 1.5, 2}; cap the earliest start at 6:00 (no pre-6 heating for unoccupied zones).

### C3. Value of the building-level count (Bayesian filter)
Under the stated model each person is independent with hazard h. If total people per building N is known, the count k(t) of arrived people gives the remaining hazard (N - k) h, so the building-wide probability of occupancy is observable. But zone identity is not: all zones share the same aggregate policy. The count can refine alpha(t) building-wide, not which zone is occupied. Thus it can capture only the aggregate-timing part of the oracle gain.
Estimate (my judgement): the oracle's 3.95% at Fairbanks includes per-zone identity and exact future arrivals. A building-level filter captures perhaps 20-40% of that, i.e. 0.8-1.6% at Fairbanks. Supporting analogue: in Turley et al. (A3), predicted-occupancy control reached about 58% (House 2) and 78% (House 5) of the savings of perfect forecasting in Atlanta (7.5% and 10.4% vs 12.9% and 13.3%). Their forecast error (8-44%) is much larger than a count filter would give, so this is a rough, optimistic-looking analogue, not a bound.

### C4. Why a flat ramp can be near-optimal
- The expected cost is piecewise linear in x with slope set by F_A(x) - alpha. Near the optimum the cost is flat when F_A is flat (low arrival rate), so moving the start by ~1 h changes cost by roughly c * integral of |F_A - alpha| over the gap. With the per-person arrival spread over 3 h (mean), that integral is small; A9 (Long Warmup vs 1.5 h, no energy difference) fits.
- It fails when: (a) penalty is steep and occupancy is concentrated (synchronised arrivals, e.g. non-academic buildings in A11); (b) heating capacity is limited so the ramp cannot be compressed late; (c) outdoor swing is large so c_e(t) moves across the window.

### C5. Conditions under which pre-conditioning wins despite losses
- Price spread or demand charges (A10: Chicago 17-41% cost savings with energy penalty).
- Penalty steeper than hold cost (C1, large c_p/c_e).
- Nonlinear efficiency: heating COP or boiler efficiency that drops with supply temperature, so a fast late ramp at high supply temperature may cost more energy than a slow early one at low supply temperature. This can flip the sign of "warm-up is lossy". Not quantified in my sources; I could not find a sourced number.
- Concave energy cost (e.g., block tariff): early smoothing wins. Not relevant under the shared reward (linear).
- Diurnal swing: pre-heating at the coldest hour is the most lossy; starting after sunrise is cheaper. This favours a late but fast ramp when T_out rises (not at Fairbanks pre-dawn).

## D. Parametric policy to test (proposal)
- Parameters: alpha in {0.2, 0.3, 0.4, 0.5, 0.6}; n_people_prior in {1, 1.5, 2}; ramp cap (earliest start) 5:30-6:00; use RLS rise time to set lead; no pre-6 heating for unoccupied zones.
- Optional: time-varying alpha(t) = alpha0 * (1 + k*(T_band - T_out(t))/(T_band - T_out_ref)) with k in {0, 0.5}.

## E. Cheapest experiment (3-day window)
- Scenario: Fairbanks_1 plus two train scenarios with the same seeds (common random numbers). Run 3 simulated days (not 30) for each variant: v6 baseline, alpha in {0.3, 0.5}, n prior in {1, 2}.
- Metric: paired relative change in mean |reward| per step over the 3 days, averaged over 5 seeds.
- Kill: if the best variant is worse than v6 by more than 0.5% on any scenario, or the average gain is below 0.5% across 5 seeds (paired), drop the idea.
- Pass: gain of at least 1% on Fairbanks with at least 4 of 5 seeds positive.

## F. Honest gain estimate for Fairbanks
- Oracle bound: 3.95% at Fairbanks_1 (from shared context). Realistic building-level filter or quantile policy captures perhaps 20-40% of that: 0.8-1.6% at Fairbanks. Given Fairbanks is 42% of total v6 loss, the overall gain is ~0.3-0.7%.
- Public leaderboard gap to the leader is roughly 55% (0.00994 vs 0.00447). Start timing alone cannot close it.

## G. Open questions / things that could make the prior wrong
- Measured failure of band-edge pre-heating (1-7% worse) suggests hold cost c_e is larger than my linear model implies, or that the ramp is power-limited, or that comfort penalty is smaller than assumed. Check the ratio c_e/c_p in the sim before trusting alpha.
- The AAAI 7802 paper (possibly the key stochastic occupancy HVAC reference) was not readable.
