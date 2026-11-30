# Supply Chain Black Box

**AI-powered hidden supplier dependency discovery, cascading risk prediction and intelligent supply chain recovery**
AIMLBT project · PGDM Big Data Analytics · Goa Institute of Management · FMCG (chocolate & malt-based beverages)

> **Data notice.** The supplier network, disruptions, inventory, BOMs and all INR amounts of the demonstration company
> *Cocoa & Malt Foods Ltd* are **synthetic** (fictional). Two **real** public datasets are used in separate experiments:
> DataCo Smart Supply Chain (shipment delays) and SupplyGraph (real FMCG product graph). Simulated money is never an observed company loss.
> Predicted supplier links are **candidates**, never confirmed relationships.

## What is in this repository

| Area | Location | Status |
|---|---|---|
| Synthetic FMCG ecosystem generator (14 tables, seed 42) | `ml/data_generation/` | implemented · tested |
| Real data processing (DataCo, SupplyGraph) | `ml/data_engineering/process_real.py` | implemented · verified |
| Exp 1 supplier disruption prediction + calibration + decision policy | `ml/experiments/exp1_supplier_risk.py` | experimentally validated |
| Exp 2A link prediction (CN, AA, PA, Node2Vec, MLP, GCN, GraphSAGE, GAT) | `ml/experiments/exp2a_link_prediction.py` | experimentally validated |
| Exp 2B graph vs tabular risk classification (synthetic + real SupplyGraph) | `ml/experiments/exp2b_graph_risk.py` | experimentally validated |
| Exp 3 shipment delay classification & regression (real DataCo) | `ml/experiments/exp3_delivery_delay.py` | experimentally validated |
| Exp 4 cascading-disruption simulator (Monte Carlo) | `ml/simulation/cascade.py` | implemented · tested |
| Exp 5 recovery MILP + nine-scenario evaluation | `ml/optimisation/recovery.py`, `ml/simulation/scenarios.py` | experimentally validated |
| Business decision engine (13-step workflow) | `ml/decision/engine.py` | implemented · tested via API |
| Flask REST API (JWT, 30+ endpoints) + MySQL schema | `backend/` | implemented · tested |
| React control tower (12 pages) | `frontend/` | implemented · built · screenshotted |
| AI assistant (Gemini function calling + deterministic fallback) | `backend/app/assistant.py` | both paths executed; Gemini (free tier, 5 req/min) falls back to the tested router when throttled |
| Independent result verification | `ml/experiments/verify_results.py` → `experiments/VERIFICATION_REPORT.md` | executed (73/73) |
| Report-number audit (every quoted number recomputed from raw results) | `ml/experiments/audit_report_numbers.py` → `experiments/REPORT_NUMBER_AUDIT.md` | executed (118/118) |
| Pre-registered study 1: 24 independent networks, joint parameter draws | `documentation/robustness/PREREGISTRATION.md`, `ml/experiments/multiworld*.py`, `experiments/multiworld/` | executed |
| Pre-registered study 2: confirmation on 24 new networks, verify-then-optimise | `documentation/robustness/PREREGISTRATION_CONFIRMATION.md`, `experiments/confirmation/` | executed |
| Pre-registered study 3: real-network validation on SupplyGraph | `documentation/robustness/PREREGISTRATION_REAL.md`, `ml/experiments/real_validation.py`, `experiments/real_validation/` | executed (re-run in CI) |
| Prediction-to-action audit | `experiments/prediction_action/` | executed |
| IEEE paper (6 pages incl. references) | `documentation/final_report/`, copy in `submission/` | compiled PDF |

## Results at a glance (synthetic networks; simulated INR)

| Question | Answer | Evidence |
|---|---|---|
| Does the observed network hide upstream exposure? | Yes: Tier-2/3 exposure understated 2.1x / 10.8x | Fig. 3 |
| Do GNNs beat tabular models for supplier risk? | No; logistic regression is best | Tables III-IV |
| Does recovery optimisation with **known** links beat doing nothing in severe shocks? | **Yes, confirmed on 24 new networks** (cheaper in 88 %, lower tail cost in 92 %) | Table VII, H5 |
| Do **predicted** links improve recovery? | No: unverified links raise cost (96 % of new networks); verifying them added no value | H6, H7 |
| Can hidden links be found in **real** data? | Yes: shared-plant links recovered from production data on SupplyGraph (ROC-AUC 0.65; 88 % precision in top 50 vs 37 % base rate); neighbours' shortfalls did not improve 7-day forecasts | H9-H11 |
| Is a severity-contingent rule proven? | No: near-best and lower tail cost, but fails the strict 80 % criterion | H8, Table VIII |

[![reproduce](https://github.com/ShraddhaRevanShete401/Supply-Chain/workflows/reproduce/badge.svg)](https://github.com/ShraddhaRevanShete401/Supply-Chain/actions/workflows/reproduce.yml)

## Reproduce the key results (about 10 minutes, no sign-in needed)

The repository is public. Everything needed is in it, except the two real datasets, which the download script fetches from
public sources at pinned commits.

```bash
git clone -b main https://github.com/ShraddhaRevanShete401/Supply-Chain.git && cd Supply-Chain
```

```bash
python -m pip install -r requirements-ci.txt
```

```bash
bash ml/data_engineering/download_real.sh
```

```bash
python -m ml.data_generation.generate_synthetic && python -m ml.data_engineering.features_supplier && python -m ml.experiments.exp1_supplier_risk
```

```bash
python -m ml.experiments.repro_check && python -m ml.experiments.verify_results && python -m ml.experiments.audit_report_numbers && python -m pytest tests -q
```

These steps download DataCo and check its SHA-256 hash, then regenerate the synthetic data and compare it with the committed
tables (identical). They re-train the primary risk model from scratch and compare its metrics with the committed results. Finally
they run the 73 result checks, the 118-number report audit and the 35 tests.

**Independent execution.** The same steps run on GitHub-hosted machines on every push (workflow `reproduce`, badge above). The
logs and the generated reports are public under the repository's **Actions** tab.

| What to reproduce | Command | Time (4 CPUs) |
|---|---|---|
| Everything (all experiments, figures, database, tests) | `bash run_all.sh` (full requirements incl. PyTorch) | about 1.5 h |
| Pre-registered study 1 (24 networks) | `python -m ml.experiments.multiworld 24 100` then `python -m ml.experiments.multiworld_analysis` | about 1.5 h |
| Pre-registered study 2, confirmation (24 new networks) | `SCBB_STUDY=confirm python -m ml.experiments.multiworld 24 100` then `python -m ml.experiments.confirmation_analysis` | about 30 min |
| Report tables and quoted numbers | `python -m ml.experiments.paper_tables` | seconds |

**Data and access.** Synthetic data (fictional): `datasets/synthetic/` (committed; regenerable with seed 42). Real data:
- **DataCo:** Constante et al. 2019, Mendeley Data V5, CC BY 4.0, doi:10.17632/8gx2fvg2k6.5. Fetched from a pinned public
  mirror; SHA-256 checked.
- **SupplyGraph:** Wasi et al. 2024, LGPL-2.1, pinned commit of github.com/CIOL-SUST/SupplyGraph.

Both are downloaded by `ml/data_engineering/download_real.sh`; the raw files are not redistributed.

## Quick start

```bash
python -m pip install -r requirements.txt
```

```bash
bash run_all.sh
```

`run_all.sh` downloads the real datasets (pinned commits, SHA-256 verified), regenerates the synthetic data, runs every experiment,
verifies results, rebuilds figures, loads the database and runs the test suite.

### Run the application

```bash
python -m backend.database_setup --drop && python -m backend.data_import
```

```bash
python -m backend.run
```

```bash
cd frontend && npm install && npm run dev
```

Open http://localhost:5173, create an account, and explore. For a single-port deployment run `npm run build` in `frontend/`;
Flask then serves `frontend/dist` at http://localhost:5000.

### Deployment (Render)

The app is deployed as a Docker web service: https://supply-chain-black-box.onrender.com
* `Dockerfile` builds the React app, installs only runtime dependencies (`requirements-deploy.txt`, no PyTorch) and builds the demo
  SQLite database into the image; gunicorn serves API + SPA on `$PORT`. Measured memory ≈ 200 MB.
* `render.yaml` is an equivalent Blueprint (New + → Blueprint) for re-creating the service; `JWT_SECRET` is generated by Render.
* Free plan: the service sleeps after inactivity (first request takes ~1 min) and the SQLite database (incl. registered users) resets on
  every redeploy. Set `DATABASE_URL` to a managed MySQL database for persistence. `GEMINI_API_KEY` is configured on Render as a secret environment variable (never in the repository).

**MySQL.** Set `DATABASE_URL=mysql+pymysql://user:pass@localhost:3306/supply_chain_black_box` (see `.env.example`). The DDL is in
`backend/database_schema.sql` (generated from `backend/app/db.py`). Without `DATABASE_URL` the app uses SQLite. Both were tested
(MariaDB 10.11 and SQLite).

**Gemini.** Set `GEMINI_API_KEY` to enable LLM function calling; the assistant may only phrase answers from tool outputs
(database queries, model inference, simulation, optimisation) and returns the tool evidence to the UI.

## Key conventions (leakage control)

* Prediction timestamp *t* = 00:00 on the first day of a month; features use disruption records with `reported_date < t`,
  shipments with `actual_delivery_date < t`, and only `visibility = observed` relationships.
* Label: qualifying disruption (≥ 25 % capacity loss for ≥ 3 days) starting in (t, t + 30 d].
* Chronological split: train 2024-04…2025-02 · embargo 2025-03 · calibration 2025-04…06 · test 2025-07…12.
* Calibrators (Platt / isotonic) are fitted on the calibration split only; method chosen by 5-fold CV Brier within that split.
* Link prediction: test edges are removed from the message-passing graph; hidden edges are never used for training.
* Nine scenarios: identical network, demand, inventory and economics for every policy; replication *r* uses seed `base_seed + r`
  for all policies (common random numbers), 500 replications.

## Repository map

```
backend/        Flask API, schema, import, validation
frontend/       React + Vite control tower
ml/             data generation, features, experiments, graph, simulation, optimisation, decision engine
datasets/       raw/ (as downloaded) · synthetic/ · processed/ · experiment/ · data_dictionary/
models/         trained artefacts (joblib, torch state dicts)
experiments/    run.json per experiment, predictions, scenario results, VERIFICATION_REPORT.md
documentation/  research (catalog, provenance, assumptions), diagrams, testing, final_report (IEEE LaTeX + PDF)
presentation/   PPTX + viva questions
tests/          pytest suite (unit + API end-to-end)
```

## Team

Shraddha Shete (B2026102), Shirsodeep Biswas (B2026100), Jayant Kumawat (B2026078) — Goa Institute of Management, Big Data Analytics.

## AI use

See `documentation/final_report/AI_USE_DECLARATION.md`. The team must review, verify and take responsibility for all content.
