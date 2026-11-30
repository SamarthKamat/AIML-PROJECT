# Final Revision Log (V3): Response to the Second Review (24B-V2, 25.8/30)

## Latest addition: pre-registered real-network study (study 3)

- **Why:** the remaining technical-quality weakness was that no network-level claim had been tested on real data.
- **Design:** pre-registered in `documentation/robustness/PREREGISTRATION_REAL.md` (commit ef7f316, together with the analysis code, before
  any run). On the real SupplyGraph FMCG network, catalogue links (same product group, 179 pairs) are treated as observed and the 224
  shared-plant pairs outside the catalogue as hidden upstream links.
- **Results:**

  | Hypothesis | Result | Verdict |
  |---|---|---|
  | **H9** hidden links recovered from production co-movement | ROC-AUC 0.65 [0.54, 0.78]; 88% precision in top 50 vs 37% base rate | **confirmed** |
  | **H10** neighbours' shortfall improves 7-day forecast | PR-AUC gain −0.005 [−0.013, +0.010]; p = 0.55 vs rewired graphs | not supported |
  | **H11** predicted links recover that gain | no gain to recover | not supported |

- **Paper:** RQ5 added; three rows added to Table VII; short methods and results subsections; abstract, threats and conclusion updated.
  The paper is still 6 pages.
- **Reproducibility:** CI re-runs study 3 and compares it with the committed summary. The audit now has 118 checks: H9 is recomputed
  from the raw files, and a check confirms the pre-registration predates the results.

## Earlier addition: pre-registered confirmation study (study 2)

- **Design.** 24 brand-new networks (seeds 2001–2024, new joint draw, seed 2027). Pre-registered in
  `documentation/robustness/PREREGISTRATION_CONFIRMATION.md` (commit 141dd62, before running).
- **New arm.** Verify-then-optimise: check the top-100/500 predicted links and keep only real ones.
- **Results** (Table VII, Fig. 5):

  | Hypothesis | Result | Verdict |
  |---|---|---|
  | **H5** C-obs beats no intervention under severe shocks | cheaper in 88%, lower CVaR95 in 92% | **confirmed** |
  | **H7** Unverified predicted links hurt | costlier in 96% | **replicated** |
  | **H6** Verification adds value | 50% / 38% (top 500 / top 100) | **not supported** |
  | **H8** Severity rules meet the strict criterion | R-obs 54%, R-ver 62% | **not supported** |

  R-obs was still the most frequent best policy (42%), 0.7% above the best in the median network, with 23% lower tail cost than doing
  nothing.
- **Paper changes.**
  - The study-1 exploratory claim is replaced by the confirmed H5.
  - The recommendation is corrected: link prediction maps hidden exposure; it is not an optimiser input.
  - New "all pre-registered tests" table.
  - Fig. 5 now combines both studies.
  - The study-1 detail table and the ablation table were folded into the text to stay at 6 pages.
- **Audit.** Extended to **108** numbers. It includes the 43,200 confirmation rows and checks that pre-registration 2 predates its
  results.


Final PDF: `Supply_Chain_Black_Box_IEEE.pdf` (6 pages including references, IEEE two-column). It compiles with no errors, no overfull
boxes and no undefined references, and all pages were inspected visually.

## Response to each priority action

| Review item | What was done | Evidence |
|---|---|---|
| **1.** Table VIII heading used "C−A saving" against an A−C convention; reconcile ranges with every row | • Column renamed to "A−C saving" for both severe (Cr) and mild (L); caption defines the sign (positive = C cheaper).<br>• The text now enumerates every row: 2.58–4.35 Cr across the 11 cost/capacity/visibility/base rows; 4.20/3.47 Cr for alternate-failure ×0.5/×2 (different random stream); 0.21/7.74 Cr for 30/90-day outages.<br>• Mild column: −0.81 to −0.83 L in 13 rows, 0.00 L at 30 days, −5.12 L at 90 days. | Table VI in the paper; `tables/sens.tex` |
| **2.** Test the frozen policy on independently generated networks with jointly varied economic/structural parameters; report expected cost and downside risk before recommending a severity rule | **New pre-registered study.**<br>• Design: 24 networks (seeds 1001–1024); joint Latin-hypercube draws of visibility, overhead, penalty, interruption, duration, spare capacity and alternate risk; frozen policy; 100 CRN replications; 72,000 simulations.<br>• Outcomes: expected cost and CVaR95.<br>• Decision criterion fixed in advance. | `documentation/robustness/PREREGISTRATION.md` (commit 220b84e, before any run); `ml/experiments/multiworld*.py`; `experiments/multiworld/` |
| **3.** Prediction-to-action audit (alternate-risk calibration, decision timing); keep the real-vs-simulated distinction | **New Table VIII.**<br>• Alternate-risk calibration in the base network and across 24 worlds.<br>• Decision timing: detection, order and delivery days vs the first shortage.<br>• Monthly rule D1 back-tested across 24 worlds.<br>• The real-vs-simulated distinction is kept throughout. | `experiments/prediction_action/`, `experiments/multiworld/summary.json` |
| Reproducibility: "documented routes, not independently executed"; link must open without sign-in | • Public GitHub Actions workflow re-runs the pipeline on GitHub-hosted machines at every push. It downloads and hash-checks DataCo, regenerates the synthetic data (byte-identical), re-trains E1 (identical metrics), and runs 73 checks, the 98-number audit and 35 tests.<br>• A fresh anonymous clone was tested: it found and fixed a real bug (tests failed in a fresh clone because a gitignored SQLite folder was missing).<br>• Exact version pins; README "Reproduce in 10 minutes" section.<br>• Repository confirmed public (HTTP 200 without credentials). | CI run [46260943827](https://github.com/SamarthKamat/AIML-PROJECT/actions/runs/46260943827) (14/14, 73/73, 87/87 at that commit, 35/35); `experiments/REPRODUCTION_CHECK.md` |
| Achievement: monthly mitigation rule shows no operational benefit | Back-tested across 24 worlds: cheaper than monitor-only in 54% of worlds, median −0.3%. Reported as no demonstrated benefit. | Table VIII |
| Technical quality: one network, one-factor sensitivity | Addressed by the 24-world joint-draw study. | Table VII, Fig. 5 |

## What the new study found (pre-registered outcomes, joint draws)

- **R50 not recommended.** The severity rule met its criterion in **8%** of worlds (target 80%).
- **Cost–risk trade-off.**
  - The rule-based policy B had the lowest expected cost over the severity mix in **67%** of worlds.
  - The optimisation policies had the lowest tail cost (CVaR95) most often (C: 71%).
- **Severe shocks:** C was cheaper than A in **46%** of worlds but had lower CVaR95 in **79%**.
- **Base-network attribution did not generalise.**
  - Predicted links raised severe-shock cost in **88%** of worlds (median ₹0.28 crore).
  - Perfect link knowledge still helped (median ₹0.04 crore).
- **Exploratory (labelled, not pre-registered).** The MILP using only observed links beat A in **92%** and B in **79%** of worlds for
  severe shocks, with lower CVaR95 than A in 92%.
- **Paper's recommendation, revised accordingly:** optimise for severe shocks on verified links; use link prediction to choose which
  suppliers to verify, not as optimiser input.

## Other changes

- **Paper restructured to fit 6 pages:**
  - RQ4c added to the research map.
  - New Table VII (multi-world), Table VIII (audit) and Fig. 5.
  - The link-prediction table and the wide nine-scenario table were folded into the text, with their numbers kept.
  - Related-work table condensed.
- **Figure 4** shows impact, unmet demand, minimum service and cheapest policy, with the requested caption.
- **Report-number audit** extended from 87 to **98** checks: multi-world numbers recomputed from 72,000 raw rows, and the
  pre-registration timing checked from git history.
- **README:** reproduction section, CI badge, data-access steps.
- **AI-use declaration** updated (still accurate; see `AI_USE_DECLARATION.md`, including the course-policy note).

## Not verifiable from this environment

- **Live Render site:** this environment's network blocks `onrender.com`.
- **Exploratory findings:** they need their own pre-registered confirmation.
- **Course AI-content limit:** the 20% limit in the template is not met on the git evidence. See `AI_USE_DECLARATION.md`.
