# Pre-registration 3: real-network validation on SupplyGraph

Committed **before** any of the analyses below were run. The analysis code (`ml/experiments/real_validation.py`) is committed in the
same commit. Only structural counts (numbers of pairs) were inspected beforehand; no outcome, correlation or model score was computed.

## Why

The second review and the paper's own limitations note that every network-level result (hidden exposure, value of link prediction,
recovery policy) was obtained on synthetic networks. This study tests the two mechanisms that the recommendations rest on, using the
real FMCG network in SupplyGraph (Wasi et al., 2024; 40 products, 221 days of production, factory issue, sales order and delivery).

## Data and the observed/hidden split (fixed)

- **Observed graph (what a buyer sees in a product catalogue):** pairs sharing a product group or sub-group, 179 pairs.
- **Hidden links (shared upstream resource):** pairs that share a production plant but are **not** catalogue pairs, 224 pairs.
  Shared plant is the real counterpart of the synthetic "hidden shared Tier-2/3 supplier".
- **Candidate pairs:** all 601 product pairs not in the observed graph. 224 are hidden links (base rate 37%).
- Chronological split identical to Experiment 2B (60/20/20 by date, 7-day embargo). Label: `service_shortfall_7d`.

## Hypotheses and pass criteria

**H9: Hidden links can be recovered from transaction data alone (real analogue of RQ2).**
- Score each candidate pair by the Spearman correlation of the two products' daily production series, using **training dates only**.
- Primary metric: ROC-AUC for separating hidden links from other candidate pairs.
- Pass: ROC-AUC ≥ 0.65 **and** the lower bound of a 95% node-bootstrap CI (1,000 resamples of products) > 0.50.
- Secondary, reported only: factory-issue correlation; Adamic-Adar on the observed graph; precision@50; precision@224.

**H10: Shortfalls propagate along real hidden links (real analogue of the cascade mechanism).**
- Baseline: logistic regression on the 15 own-product features of Experiment 2B, plus the product's own realised shortfall seven days
  earlier (the label at t−7, which is fully known at t).
- Test model: baseline plus two neighbour features over the **full** graph (observed + hidden): the mean realised shortfall at t−7
  of the neighbours, and their mean 7-day fill rate.
- Metric: test PR-AUC gain over the baseline. Platt calibration on the validation split, as in Experiment 2B.
- Pass: gain > 0 with a 95% CI excluding 0 (moving-block bootstrap over test dates, block = 7 days, 1,000 resamples) **and** the
  gain exceeds the 95th percentile of gains from 200 degree-preserving rewirings of the full graph (permutation p < 0.05).

**H11: Recovered links restore the early-warning value that hidden links carry (real analogue of H6).**
- Compare the H10 test model with neighbours from (i) the observed graph only, (ii) observed + top-224 predicted pairs from H9's
  primary score, (iii) the full graph.
- Pass: gain(ii) − gain(i) ≥ 0.5 × (gain(iii) − gain(i)), and gain(iii) > gain(i).

## Reporting

- All three verdicts are reported whatever the outcome, together with every secondary number listed above.
- Analyses not listed here will be labelled exploratory.
- The data are real; the economic results of the paper remain synthetic, and this study does not change that.
