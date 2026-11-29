# Pre-registration: multi-world robustness study (frozen policy)

Committed **before** any multi-world simulation was run (see git history for the timestamp). Responds to the second-review
priority action 2 ("test the frozen policy across independently generated networks and jointly varied economic/structural
parameters; report expected cost and downside risk before recommending a severity-contingent rule") and action 3 (prediction-to-action audit).

## Worlds
* **24 independent synthetic networks**, generator seeds 1001-1024 (base study used seed 42; it is *not* part of this sample).
* Parameters drawn **jointly** per world with a Latin hypercube (seed 2026), uniform ranges:

| Parameter | Range | Base value |
|---|---|---|
| Tier-2 link visibility | 0.25-0.65 | 0.45 |
| Tier-3 link visibility | 0.05-0.30 | 0.15 |
| Recovery-management overhead (INR/day) | 0-50,000 | 25,000 |
| Shortage penalty (share of price) | 0.05-0.30 | 0.15 |
| Interruption cost (INR/plant-day) | 25,000-150,000 | 75,000 |
| Nominal disruption duration (days) | 30-90 | 60 |
| Alternates' spare capacity multiplier | 0.5-1.5 | 1.0 |
| Alternates' failure-risk multiplier | 0.5-2.0 | 1.0 |

* Visibility is a **structural** parameter (applied when the network is generated). Every world is simulated twice: under **base
  economics** (isolates network variation) and under its **joint draw** (network + economic + structural variation).

## Frozen policy (nothing re-tuned per world)
* Risk model: XGBoost with the base hyperparameters + Platt scaling, retrained on each world's own training months.
* Link model: MLP pair model (selected in the base study), seed 0, base hyperparameters; top-500 candidates; **no model re-selection**.
* Policies A (none), B (rule-based, observed graph), C (MILP, observed+predicted graph) exactly as in the base study, plus
  ablation arms C-obs (MILP, observed graph) and C-oracle (MILP, true graph).
* Shock: five largest Tier-2 cocoa-bean traders lose 25/50/100 % capacity (mild/moderate/severe).
* **100 common-random-number replications** per world x economics x severity x arm.

## Severity-contingent rule (defined from the base study, before this run)
* **R50**: optimise (C) if the reported capacity loss >= 50 %, otherwise do nothing (A).
* **R100** (alternative): optimise only if the reported capacity loss is 100 %.

## Outcomes and decision criterion
* Per world, severity and policy: mean impact, 95th percentile (P95) and CVaR95 (mean of the worst 5 % of replications).
* Severity mix for rule evaluation: equal weights on mild, moderate and severe.
* **R50 is recommended only if**, in at least 80 % of worlds (under joint draws), its mixture expected cost is within 2 % of the
  lowest of {A, B, C, R50, R100} **and** its mixture CVaR95 is lower than that of always-A. Otherwise the report says so.
* Value of predicted links: VPL = cost(C-obs) - cost(C); value of perfect link information EVPI = cost(C-obs) - cost(C-oracle);
  capture ratio VPL/EVPI (severe shock), with its distribution across worlds.

## Prediction-to-action audit
* Alternate-risk calibration: reliability (ECE, Brier, observed vs predicted rate) of the Platt-calibrated 30-day risk on each
  world's test months, overall and for the cocoa-chain suppliers that serve as alternates.
* Decision timing (severe shock): detection day, first order day, first delivery day vs first shortage day.
* Monthly action rule (D1) back-test per world: realised cost vs monitor-only and perfect foresight on the test months.
