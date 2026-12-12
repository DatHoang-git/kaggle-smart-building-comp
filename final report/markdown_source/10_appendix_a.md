---
created: 2026-12-11
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
status: draft
tags:
  - report
  - smart_buildings
  - appendix
---

## Appendix A. ==Which buildings and conditions were compared?==

### A.1 ==Reconstructing the local suites==

==We used the Round 2 simulator and the floor-plan and scenario generators distributed with the challenge [2, 3]. The public leaderboard evaluates hidden episodes. The local suites below are our own constructions. Each cell in Table 4 pairs the weather trace in its row with a supplied training plan or a generator seed.==

**Table 4. ==Weather and building assignments.==** ==Parentheses give the number of zones. Repeated training identifiers denote the same floor plan.==

| ==Weather trace== | ==Dev plan== | ==OOD-12 seeds== | ==Stress-6 seed== |
| :--- | ---: | :--- | ---: |
| ==Fairbanks 1== | ==1== | ==702 (22), 716 (60)== | ==814 (25)== |
| ==Minneapolis 1== | ==1== | ==703 (38), 717 (30)== | ==818 (65)== |
| ==Denver 2== | ==4== | ==705 (60), 719 (51)== | ==815 (21)== |
| ==Atlanta 2== | ==1== | ==706 (64), 722 (33)== | ==819 (65)== |
| ==Phoenix 5== | ==1== | ==707 (42), 723 (64)== | ==816 (23)== |
| ==Singapore 7== | ==8== | ==715 (31), 724 (37)== | ==820 (78)== |

==For OOD-12 we scanned seeds from 701 upward and accepted the first twelve valid buildings with 20–65 zones. We assigned the six traces in order, twice. For Stress-6 we scanned from 801, accepting three buildings with 8–26 zones and three with 65–88. Alternating the two groups gave one size per climate. This design probes extremes but cannot estimate a size effect at fixed weather.==

==The generation rules are in== `notebook/build_direction_b_notebooks.py`. ==The manifests in== `research_plan/results/direction_b/` ==record the selected buildings. Table 1 takes the public scores of the two baselines from== `README.md` ==and those of Intermediate and Full from== `notebook/KAGGLE_EXPERIMENT_LINKS.md`. ==All four are the team's own submissions, and the two baselines are submissions of public code [10, 12]. No independent leaderboard export is available, so the public column rests on the team's records.==

### A.2 ==Pairing and scoring==

==The main building comparisons use 30-day episodes with occupancy seed 17321. Table 3 adds seeds 2026 and 99991 for the Fairbanks, Denver and Singapore development scenarios. Each detector pair sees matching occupancy realizations. The Minneapolis check uses building 604 with Minneapolis 1 and the same three seeds. The cold-start diagnostic uses building 502 with Fairbanks 1. Neither diagnostic enters the suite means.==

==Let $b_i$ and $l_i$ denote reference and candidate losses on building $i$. The percentage change in mean loss is $100(\sum_i l_i/\sum_i b_i-1)$. Giving each building's percentage change equal weight instead yields the mean of $100(l_i/b_i-1)$. We use unrounded episode scores for both. Table 2 changes the reference after each row. Win counts exclude ties within 0.01% of the reference.==

==A released zone-step counts as correct only when the simulator records no occupants in that zone. Precision pools all releases during scheduled hours. Afternoon recall divides correct releases from 13:00 onward by all empty zone-steps in that window, restricted to scheduled hours with nonzero building occupancy. A detector making no releases has undefined precision.==
