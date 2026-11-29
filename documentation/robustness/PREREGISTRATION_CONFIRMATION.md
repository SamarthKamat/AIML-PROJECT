# Pre-registration 2: confirmation study (verify-then-optimise)

Committed **before** any confirmation-study simulation was run (see git history). The first pre-registered study
(PREREGISTRATION.md, 24 worlds, seeds 1001-1024) rejected the severity rule R50 and the value of unverified predicted links, and produced
one **exploratory** finding: the MILP using only *observed* links (C-obs) beat no intervention under severe shocks in 92 % of worlds.
This second study tests that finding, and the report's recommendation ("use link prediction to choose which suppliers to verify"), on
**new** data.

## Worlds
* **24 new networks**, generator seeds **2001-2024** (no overlap with seed 42 or 1001-1024).
* New joint Latin-hypercube draw (seed **2027**) over the same ranges as study 1 (visibility, overhead, penalty, interruption, duration,
  spare capacity, alternate risk). Joint draw only. Frozen policy: same model classes and hyperparameters, retrained per world, no
  re-selection. **100 common-random-number replications** per world, severity and arm.

## Arms
* A (none), B (rule-based, observed graph), C (MILP, observed + top-500 predicted links, unverified), C-obs (MILP, observed graph).
* **C-ver100 / C-ver500 (verify-then-optimise):** procurement checks the top-100 / top-500 predicted links; links that exist are added
  to the known graph with their true dependency shares; links that do not exist are discarded. MILP as in C.
* Rules (severity mix, equal weights): **R-obs** = A for mild, B for moderate, C-obs for severe; **R-ver** = A / B / C-ver500.

## Hypotheses and pass criteria (severe shock unless stated)
* **H5 (confirms the exploratory finding):** C-obs has lower mean cost than A in >= 75 % of worlds **and** lower CVaR95 than A in >= 75 %.
* **H6 (value of verification):** C-ver500 has lower mean cost than C-obs in >= 60 % of worlds.
* **H7 (replication of study 1):** unverified predicted links hurt: C has higher mean cost than C-obs in >= 60 % of worlds.
* **H8 (recommended policy):** R-obs (and separately R-ver) is supported if, in >= 80 % of worlds, its mixture expected cost is within
  2 % of the best of {A, B, C, R-obs, R-ver} **and** its mixture CVaR95 is lower than that of A.

## Reported descriptively (no pass criterion)
* Value per verified candidate: (cost(C-obs) - cost(C-ver_k)) / k, and per confirmed link, median across worlds.
* Number of confirmed links among the top-100 / top-500 candidates.
