# Project Status

Legend: **P** planned · **I** implemented · **T** tested · **V** experimentally validated · **D** demonstrated (in running app / screenshots)

| Phase | Item | Status |
|---|---|---|
| 1 | Document review and requirements extraction | I — `documentation/research/REQUIREMENTS_AND_FEEDBACK_MATRIX.md` |
| 2 | Proposal, literature review, dataset verification | I — `PROPOSAL_AND_LITERATURE_REVIEW.md`, `DATASET_CATALOG.md` |
| 3 | Data acquisition and engineering (synthetic generator, real processing, validation, MySQL) | I T — 178 data checks pass (176 per-table across 14 tables + 2 cross-table); MySQL import tested |
| 4 | Exploratory analysis | I — profiles in the data dictionary, dashboard, notebook |
| 5 | Supervised ML (Exp 1, Exp 3) | I T V |
| 6 | Calibration and decision engine | I T V D |
| 7 | GNN and link prediction (Exp 2A/2B) | I V (negative result reported) |
| 8 | Cascading simulation (Exp 4) | I T V D |
| 9 | Nine-scenario evaluation | I T V D — 500 CRN replications, 73/73 verification checks, 118/118 report-number audit |
| 10 | Alternative-supplier optimisation | I T V D |
| 10a | Pre-registered study 1: 24 independent networks, joint parameter draws | I V — R50 rule rejected (8 % vs 80 %); predicted links hurt in 88 % |
| 10b | Pre-registered study 2 (confirmation): 24 new networks, verify-then-optimise | I V — H5 confirmed, H7 replicated, H6 and H8 not supported |
| 10d | Pre-registered study 3: real SupplyGraph network | I V — H9 confirmed (hidden shared-plant links recovered from production data, ROC-AUC 0.65); H10, H11 not supported |
| 10c | Prediction-to-action audit (alternate-risk calibration, decision timing, monthly rule back-test) | I V |
| 11 | Flask backend (31 routes) | I T D |
| 12 | React frontend (12 pages) | I T D — Playwright, zero console errors |
| 13 | AI assistant | I T D — Gemini tool calling executed with a live key; router fallback on free-tier throttling |
| 14 | Testing and validation | T — 35/35 pytest on SQLite; 20/20 API tests on MySQL; public GitHub Actions CI re-runs data generation, E1 training, 73 checks, 118-number audit and tests on every push |
| 15 | IEEE report and documentation | I — 6-page PDF (incl. references), Overleaf package, `submission/` folder |
| 16 | Presentation and viva | I — 22-slide PPTX, viva Q&As incl. all three pre-registered studies |
| 17 | Rubric audit and packaging | I — `RUBRIC_AUDIT.md`, deliverables ZIP |

## Dataset status
* DataCo (real): downloaded, hash-verified, processed (172,765 rows). Raw file not committed (size/licence caution); `download_real.sh` restores it.
* SupplyGraph (real): committed under LGPL-2.1 with its licence; one duplicated node removed and documented.
* Synthetic: 14 tables, seed 42, regenerable.

## Model status
`models/`: four Exp 1 classifiers (+ calibrators), five Exp 2A link models (`.pt`), Exp 3 XGBoost classifier and regressor.

## Errors encountered and resolved
PyPI CPU torch index blocked → CUDA wheels from PyPI; Debian `blinker` conflict; PuLP 4.x API break → pinned 2.9.0; pickled class in `__main__`;
SQLite datetime binding; MySQL reserved words; SPA deep links; NaN in JSON; simulator inventory cap and hard exclusion (modelling defects);
recovery-time censoring (horizon 120 → 180 days).

## Known limitations
Cost results are synthetic (one generator family, 49 networks); the real-network study tests link recovery and propagation, not savings; economics are illustrative; GNNs did not help; unverified predicted links raise
recovery cost and verification did not lower it; the monthly action rule shows no operational benefit; no severity rule met the strict
pre-registered criterion; Gemini is rate-limited on the free tier; AI-generated content exceeds the course's 20 % guideline until the team
rewrites it (see `documentation/final_report/AI_USE_DECLARATION.md`).

## Deadlines (template)
Second review: 20 Nov 2026 · Final submission: 4 Dec 2026 (11:59 PM AoE).
