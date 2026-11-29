"""Multi-world robustness study - simulation stage (runs INSIDE one world directory; see multiworld.py).

For one generated world it simulates the frozen arms A, B, C (= C-pred), C-obs and C-oracle for the three severities under the
economics given in --econ (JSON), with common random numbers, and records per-replication impact plus decision-timing fields.
Also writes the prediction-to-action audit for that world (alternate-risk calibration, D1 back-test).
Usage (inside a world dir):  python -m ml.experiments.multiworld_sim --econ '{...}' --tag base --reps 100
"""
from __future__ import annotations

import argparse
import copy
import json

import joblib
import numpy as np
import pandas as pd

from ml.common.config import EXPDATA, EXPERIMENTS, MODELS, SEED, SYN, TEST_START
from ml.common.tracking import ece
from ml.optimisation.recovery import load_assumptions
from ml.simulation import scenarios as S
from ml.simulation.cascade import CascadeSimulator, Disruption, load_network
from ml.simulation.policies import NoIntervention, Optimised, RuleBased

ARMS = [("A", "A", "observed"), ("B", "B", "observed"), ("C", "C", "predicted"), ("C-obs", "C", "observed"), ("C-oracle", "C", "oracle")]
# confirmation study (PREREGISTRATION_CONFIRMATION.md): verify-then-optimise arms replace the oracle arm
ARMS_CONFIRM = [("A", "A", "observed"), ("B", "B", "observed"), ("C", "C", "predicted"), ("C-obs", "C", "observed"),
                ("C-ver100", "C", "verified100"), ("C-ver500", "C", "verified500")]


def verified_graph(observed: pd.DataFrame, k: int) -> pd.DataFrame:
    """Verify-then-optimise: procurement checks the top-k predicted links; the confirmed ones (ground-truth hidden edges among them)
    are added to the known graph with their true dependency shares. False candidates are discarded."""
    rel = pd.read_csv(SYN / "supplier_relationships.csv")
    cand = pd.read_csv(EXPERIMENTS / "exp2a_link_prediction" / "candidate_links.csv").sort_values("rank").head(k)
    pairs = {frozenset(p) for p in zip(cand.node_a, cand.node_b)}
    hidden = rel[rel.visibility != "observed"]
    hit = hidden[[frozenset(p) in pairs for p in zip(hidden.supplier_id, hidden.buyer_id)]].copy()
    hit["visibility"] = "verified"
    return pd.concat([observed, hit], ignore_index=True)
ECON_KEYS = {"overhead": "recovery_management_cost_per_day_inr", "penalty": "shortage_penalty_pct_of_price",
             "interruption": "production_interruption_cost_per_plant_day_inr", "duration": "nominal_disruption_duration_days"}


def simulate(econ: dict, reps: int, arms=None):
    arms = arms or ARMS
    A = copy.deepcopy(load_assumptions())
    for k, key in ECON_KEYS.items():
        if k in econ:
            A[key] = type(A[key])(econ[k]) if k != "penalty" else float(econ[k])
    net = load_network(start=A["scenario_start_date"])
    net.spare_daily = net.spare_daily * float(econ.get("spare_mult", 1.0))
    sim = CascadeSimulator(net, horizon=A["horizon_days"])
    disrupted = S.scenario_suppliers(net)
    risk = S.latest_risk(net)
    true_risk = (risk * float(econ.get("risk_mult", 1.0))).clip(0, 1)
    observed, predicted = S.knowledge_graphs(net)
    g = dict(observed=observed, predicted=predicted, oracle=pd.read_csv(SYN / "supplier_relationships.csv"),
             verified100=verified_graph(observed, 100), verified500=verified_graph(observed, 500))
    n_verified = {k: int((v.visibility == "verified").sum()) for k, v in g.items() if k.startswith("verified")}
    subs = pd.read_csv(SYN / "material_substitutes.csv")
    rows = []
    for sev_name, sev in S.SEVERITIES.items():
        for label, kind, gk in arms:
            for r in range(reps):
                draws = sim.make_draws(np.random.default_rng(A["base_seed"] + r), alt_risk=true_risk)
                rep = dict(supplier_ids=disrupted, severity=sev)
                pol = NoIntervention() if kind == "A" else (RuleBased(net, g[gk], rep, A, risk) if kind == "B"
                                                           else Optimised(net, g[gk], rep, A, risk, subs))
                out = sim.run([Disruption(disrupted, sev, 0, A["nominal_disruption_duration_days"])], pol, draws)
                m = S.metrics(out, sim, net, A, disrupted, label)
                short = np.where(out["fill"] < 0.99)[0]
                dec = getattr(pol, "decisions", [])
                log = out["recovery_log"]
                rows.append(dict(severity=sev_name, arm=label, rep=r, impact=m["financial_impact_inr"], unmet=m["unmet_demand_units"],
                                 min_service=m["min_service_level"], first_shortage_day=int(short[0]) if len(short) else -1,
                                 first_order_day=int(min(d["day"] for d in dec)) if dec else -1,
                                 first_delivery_day=int(min(o["first_delivery_day"] for o in log)) if log else -1,
                                 detection_day=int(A["detection_day"]), n_verified=n_verified.get(gk, 0)))
    return pd.DataFrame(rows)


def audit():
    """Prediction-to-action audit for this world: calibration of the risk that drives actions, and the D1 back-test."""
    snap = pd.read_csv(EXPDATA / "exp1_supplier_snapshots.csv", parse_dates=["snapshot_ts"])
    te = snap[snap.snapshot_ts >= TEST_START]
    b = joblib.load(MODELS / "exp1_xgboost.joblib")
    q = b["calibrator"].predict(b["model"].predict_proba(te[b["features"]])[:, 1])
    y = te.disruption_next_30_days.values
    sup = pd.read_csv(SYN / "suppliers.csv").set_index("supplier_id")
    cocoa = sup.index[sup.primary_material_id.isin(["M01", "M02", "M03", "M04", "M29"])]
    alt = te.supplier_id.isin(cocoa).values
    run = json.loads((EXPERIMENTS / "exp1_supplier_disruption" / "run.json").read_text())
    bo = run["business_outcome_test_inr"]
    return dict(n_test=int(len(y)), prevalence=float(y.mean()), mean_q=float(q.mean()), ece=float(ece(y, q)), brier=float(np.mean((q - y) ** 2)),
                n_alt=int(alt.sum()), alt_prevalence=float(y[alt].mean()) if alt.any() else None, alt_mean_q=float(q[alt].mean()) if alt.any() else None,
                alt_ece=float(ece(y[alt], q[alt])) if alt.any() else None,
                d1_policy=bo["expected_cost_policy (calibrated)"], d1_monitor=bo["no_action_monitor_only"], d1_oracle=bo["oracle (perfect foresight, upper bound)"],
                d1_review_all=bo["contingency_review_for_all"], seed=SEED)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", default="{}")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--out", default="multiworld")
    ap.add_argument("--confirm", action="store_true", help="use the confirmation-study arms")
    a = ap.parse_args()
    out = EXPERIMENTS / a.out
    out.mkdir(exist_ok=True)
    if a.audit:
        (out / "audit.json").write_text(json.dumps(audit(), indent=1))
    else:
        simulate(json.loads(a.econ), a.reps, ARMS_CONFIRM if a.confirm else ARMS).to_csv(out / f"sim_{a.tag}.csv", index=False)
