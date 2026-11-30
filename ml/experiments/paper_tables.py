"""Write LaTeX tables for the IEEE paper directly from saved experiment outputs.

Run: python -m ml.experiments.paper_tables  -> documentation/final_report/tables/*.tex
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.common.config import EXPERIMENTS, ROOT

OUT = ROOT / "documentation" / "final_report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def j(name):
    return json.loads((EXPERIMENTS / name / "run.json").read_text())


def f3(x):
    return f"{x:.3f}"


def exp1():
    r = j("exp1_supplier_disruption")
    rows = []
    for m, d in r["results"].items():
        n, p_, i_ = d["none"], d["platt"], d["isotonic"]
        eces = {"none": n["ece_uniform10"], "platt": p_["ece_uniform10"], "isotonic": i_["ece_uniform10"]}
        best = min(eces, key=eces.get)
        e = {k: (f"\\textbf{{{v:.4f}}}" if k == best else f"{v:.4f}") for k, v in eces.items()}
        line = (f"{m.replace('Logistic Regression', 'Logistic reg.')} & {f3(p_['roc_auc'])} & {f3(p_['pr_auc'])} & {n['brier']:.4f} & {p_['brier']:.4f} & "
                f"{e['none']} & {e['platt']} & {e['isotonic']}\\\\")
        rows.append(("\\rowcolor{gray!15}" if m == r["primary_model"] else "") + line)
    s = r["splits"]
    tex = (r"""\begin{table}[t]\centering\caption{E1: 30-day supplier disruption prediction on the untouched test split (""" +
           f"{s['test']['rows']:,} supplier-months, prevalence {100 * s['test']['prevalence']:.1f}\\%" +
           r"""). AUCs after Platt scaling; calibrators fitted on the calibration split; bold = lowest ECE; shaded = pre-specified model.}\label{tab:exp1}
\scriptsize\setlength{\tabcolsep}{2.4pt}\begin{tabular}{@{}lcccccccc@{}}\toprule
 & & & \multicolumn{2}{c}{Brier} & \multicolumn{3}{c}{ECE$_{10}$}\\\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Model & ROC-AUC & PR-AUC & raw & Platt & raw & Platt & Iso.\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "exp1.tex").write_text(tex)


def graph():
    a = j("exp2a_link_prediction")
    b = j("exp2b_graph_risk_classification")
    names = list(a["A2_results"])
    rows = []
    for n in names:
        if n in ("Adamic-Adar", "GraphSAGE+skip"):
            continue
        h = a["A1_results"][n]["hard_compatible_negatives"]
        d = a["A2_results"][n]
        sd = lambda v, k: f"{v[k]:.3f}" + (f"$\\pm${v[k + '_sd']:.3f}" if k + "_sd" in v else "")  # noqa: E731
        rows.append(f"{n.replace('Preferential Attachment', 'Pref.~attach.').replace('Common Neighbours', 'Common neigh.')} & {sd(h, 'roc_auc')} & {sd(h, 'ap')} & {sd(d, 'ap')} & {d['P@100']:.2f} & {d['R@500']:.3f} \\\\")
    tex = (r"""\begin{table}[t]\centering\caption{E2A link prediction (synthetic, 5 seeds for learned models). A1: held-out observed edges vs.\ material-compatible negatives. A2: ranking all """ +
           f"{a['A2_candidates']['n']:,} compatible unobserved pairs against {a['A2_candidates']['positives']:,} ground-truth hidden edges (base rate {a['A2_candidates']['base_rate']:.3f}" +
           r"""). Learned models: mean$\pm$sd over 5 seeds; the seed-0 MLP list used downstream has AP 0.220 and P@100 0.29. Adamic--Adar equals common neighbours. P@100/R@500 = precision of top 100/recall of top 500.}\label{tab:exp2a}\scriptsize\setlength{\tabcolsep}{2.6pt}\begin{tabular}{lccccc}\toprule
 & \multicolumn{2}{c}{A1 (held-out)} & \multicolumn{3}{c}{A2 (hidden-edge discovery)}\\\cmidrule(lr){2-3}\cmidrule(lr){4-6}
Method & ROC-AUC & AP & AP & P@100 & R@500\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "exp2a.tex").write_text(tex)
    p1, p2 = b["part1_synthetic"]["results"], b["part2_supplygraph_real"]["results"]
    fmt = lambda v: f"{v['pr_auc']:.3f}" + (f"$\\pm${v['pr_auc_sd']:.3f}" if v.get("pr_auc_sd", 0) > 0 else "")  # noqa: E731
    best = lambda tag: max(((k, v) for k, v in p1.items() if tag in k), key=lambda kv: kv[1]["pr_auc"])  # noqa: E731
    rows = [f"Logistic regression (tabular) & -- & {fmt(p2['Logistic Regression'])}\\\\",
            f"XGBoost (tabular) & {fmt(p1['XGBoost (tabular)'])} & {fmt(p2['XGBoost (tabular)'])}\\\\",
            f"MLP (features, no graph) & {fmt(p1['MLP (tabular, no graph)'])} & {fmt(p2['MLP (no graph)'])}\\\\"]
    for g in ["GCN", "GraphSAGE", "GAT"]:
        rows.append(f"{g} [observed graph] & {fmt(p1[g + ' [observed]'])} & {fmt(p2[g])}\\\\")
    for tag, lab in [("obs", "Best GNN [obs.+predicted links]"), ("oracle", "Best GNN [oracle true graph]")]:
        k, v = best("observed+predicted" if tag == "obs" else "oracle")
        rows.append(f"{lab} ({k.split()[0]}) & {fmt(v)} & --\\\\")
    tex = (r"""\begin{table}[t]\centering\caption{E2B: PR-AUC of graph vs.\ tabular risk models on the test split (Platt-calibrated; mean$\pm$sd over 5 seeds). Synthetic: 30-day disruption, prevalence """ +
           f"{100 * b['part1_synthetic']['info']['test_prevalence']:.1f}\\%; SupplyGraph (real FMCG): 7-day service shortfall, prevalence {100 * b['part2_supplygraph_real']['info']['prevalence']['test']:.1f}\\%" +
           r""". The best GNN variant is reported to favour graph models.}\label{tab:exp2b}\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{lcc}\toprule
Model [graph] & Synthetic & SupplyGraph (real)\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "exp2b.tex").write_text(tex)


def exp3():
    r = j("exp3_delivery_delay_dataco")
    rows = []
    for k, d in r["classification"].items():
        v = d["none"]
        rows.append(f"{k.replace('Baseline: shipping-mode late rate', 'Shipping-mode rate')} & {f3(v['roc_auc'])} & {f3(v['pr_auc'])} & {f3(v['f1'])} & {v['brier']:.4f}\\\\")
    reg = r["regression"]
    rr = " ; ".join(f"{k.replace('Baseline: ', '')}: {v['mae']:.3f}/{v['r2']:.3f}" for k, v in reg.items())
    tex = (r"""\begin{table}[t]\centering\caption{E3 (real DataCo): late-delivery prediction, chronological test split (""" +
           f"{r['splits']['test']['rows']:,} order lines, late rate {100 * r['splits']['test']['late_rate']:.1f}\\%" +
           r"""), threshold 0.5.}\label{tab:exp3}\scriptsize\setlength{\tabcolsep}{3.5pt}\begin{tabular}{lcccc}\toprule
Model & ROC-AUC & PR-AUC & F1 & Brier\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "exp3.tex").write_text(tex)
    (OUT / "exp3_reg.txt").write_text(rr)


def scen():
    s = pd.read_csv(EXPERIMENTS / "scenario_results.csv")
    cr = lambda v: f"{v / 1e7:.2f}"  # noqa: E731
    rows = []
    for _, r in s.iterrows():
        rows.append(f"{r.scenario} & {r.severity[:3]}. & {r.policy[0]} & {r.affected_suppliers:.1f} & {r.affected_materials:.1f} & {r.unmet_demand_units / 1e3:.1f} & "
                    f"{r.inventory_shortage_value_inr / 1e5:.1f} & {r.procurement_spend_inr / 1e5:.1f} & {r.transportation_cost_inr / 1e5:.2f} & "
                    f"{cr(r.financial_impact_inr)} [{cr(r['financial_impact_inr_p2.5'])}, {cr(r['financial_impact_inr_p97.5'])}] & {r.recovery_time_days:.0f} & "
                    f"{100 * r.alt_supplier_utilisation:.0f} & {100 * r.feasibility_full_recovery_share:.0f}\\\\" + ("\\midrule" if r.scenario in ("S3", "S6") else ""))
    tex = (r"""\begin{table*}[t]\centering\caption{Nine-scenario evaluation (means of """ + f"{int(s.replications.iloc[0])}" +
           r""" common-random-number replications; simulated INR on synthetic data). Severity = capacity loss of the five largest Tier-2 cocoa-bean traders for a nominal 60 days (log-normal). Policies: A none, B rule-based, C optimisation. L = lakh, Cr = crore; PI = 2.5--97.5th percentile over replications; Full rec.\ = replications with zero unmet demand; Alt.\ util.\ = share of alternates' spare capacity used.}\label{tab:scen}
\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{lllrrrrrrlrrr}\toprule
Scen. & Sev. & Pol. & Aff.\ sup. & Aff.\ mat. & Unmet (k units) & Inv.\ short.\ (L) & Procure.\ (L) & Transport (L) & Impact, Cr [95\% PI] & Recov.\ d & Alt.\ util.\ \% & Full rec.\ \%\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table*}""")
    (OUT / "scenarios.tex").write_text(tex)


def macros():
    """Numbers quoted in the prose, written as LaTeX macros so text and results cannot diverge."""
    m = {}
    r1 = j("exp1_supplier_disruption")
    x = r1["results"]["XGBoost"]
    m.update(XgbRaw=f"{x['none']['ece_uniform10']:.3f}", XgbCal=f"{x[r1['primary_calibration']]['ece_uniform10']:.3f}",
             XgbAUC=f"{x[r1['primary_calibration']]['roc_auc']:.3f}", XgbPR=f"{x[r1['primary_calibration']]['pr_auc']:.3f}",
             LrAUC=f"{r1['results']['Logistic Regression']['platt']['roc_auc']:.3f}", LrPR=f"{r1['results']['Logistic Regression']['platt']['pr_auc']:.3f}",
             DtRaw=f"{r1['results']['Decision Tree']['none']['ece_uniform10']:.3f}", DtCal=f"{r1['results']['Decision Tree']['platt']['ece_uniform10']:.3f}",
             TestPrev=f"{100 * r1['splits']['test']['prevalence']:.1f}", TestRows=f"{r1['splits']['test']['rows']:,}")
    ex = r1["exposure_summary"]
    m.update(GapTwo=f"{ex['true_graph_mean_by_tier']['2'] / ex['observed_graph_mean_by_tier']['2']:.1f}",
             GapThree=f"{ex['true_graph_mean_by_tier']['3'] / ex['observed_graph_mean_by_tier']['3']:.1f}")
    b = r1["business_outcome_test_inr"]
    pc = r1["decision_policy"]["policy_confusion"]
    m.update(BizNone=f"{b['no_action_monitor_only'] / 1e5:.1f}", BizCal=f"{b['expected_cost_policy (calibrated)'] / 1e5:.1f}",
             BizUncal=f"{b['expected_cost_policy (uncalibrated)'] / 1e5:.1f}", BizOracle=f"{b['oracle (perfect foresight, upper bound)'] / 1e5:.1f}",
             BizAll=f"{b['contingency_review_for_all'] / 1e5:.1f}", PolAlerts=str(pc["alerts"]), PolTP=str(pc["tp"]))
    a = j("exp2a_link_prediction")
    sel = a["candidate_model"]
    m.update(LinkSel=sel, LinkSelAP=f"{a['A2_results'][sel]['ap']:.3f}", LinkBase=f"{a['A2_candidates']['base_rate']:.3f}",
             LinkSAGEAP=f"{a['A2_results']['GraphSAGE']['ap']:.3f}", LinkSelP=f"{a['A2_results'][sel]['P@100']:.2f}",
             LinkCand=f"{a['A2_candidates']['n']:,}", LinkHid=f"{a['A2_candidates']['positives']:,}")
    r3 = j("exp3_delivery_delay_dataco")
    c = r3["classification"]
    m.update(DcXgbAUC=f"{c['XGBoost']['none']['roc_auc']:.3f}", DcXgbPR=f"{c['XGBoost']['none']['pr_auc']:.3f}",
             DcBaseAUC=f"{c['Baseline: shipping-mode late rate']['none']['roc_auc']:.3f}",
             DcRegR=f"{r3['regression']['XGBoost']['r2']:.2f}", DcBaseR=f"{r3['regression']['Baseline: shipping-mode mean']['r2']:.2f}",
             DcTest=f"{r3['splits']['test']['rows']:,}")
    s = pd.read_csv(EXPERIMENTS / "scenario_results.csv").set_index("scenario")
    cp = pd.read_csv(EXPERIMENTS / "scenario_comparison.csv")
    g = lambda sev, comp: cp[(cp.severity == sev) & (cp.comparison == comp)].iloc[0]  # noqa: E731
    ac, bc, ab = (g("Severe", "A: No intervention minus C: Optimisation"), g("Severe", "B: Rule-based minus C: Optimisation"),
                  g("Severe", "A: No intervention minus B: Rule-based"))
    m.update(SevA=f"{s.loc['S7', 'financial_impact_inr'] / 1e7:.2f}", SevB=f"{s.loc['S8', 'financial_impact_inr'] / 1e7:.2f}",
             SevC=f"{s.loc['S9', 'financial_impact_inr'] / 1e7:.2f}", SaveAC=f"{ac.mean_saving_inr / 1e7:.2f}",
             SaveACl=f"{ac.ci95_low / 1e7:.2f}", SaveACh=f"{ac.ci95_high / 1e7:.2f}", SaveBC=f"{bc.mean_saving_inr / 1e7:.2f}",
             SaveAB=f"{ab.mean_saving_inr / 1e7:.2f}", SevUnmetA=f"{s.loc['S7', 'unmet_demand_units'] / 1e3:.0f}",
             SevUnmetB=f"{s.loc['S8', 'unmet_demand_units'] / 1e3:.0f}", SevUnmetC=f"{s.loc['S9', 'unmet_demand_units'] / 1e3:.0f}",
             SevSvcA=f"{100 * s.loc['S7', 'min_service_level']:.0f}", SevSpendC=f"{s.loc['S9', 'procurement_spend_inr'] / 1e7:.2f}",
             ModExtraC=f"{(s.loc['S6', 'financial_impact_inr'] - s.loc['S4', 'financial_impact_inr']) / 1e5:.1f}",
             MildExtraC=f"{(s.loc['S3', 'financial_impact_inr'] - s.loc['S1', 'financial_impact_inr']) / 1e5:.2f}",
             ModSaveAC=f"{g('Moderate', 'A: No intervention minus C: Optimisation').mean_saving_inr / 1e5:.1f}",
             ModA=f"{s.loc['S4', 'financial_impact_inr'] / 1e5:.1f}", ModB=f"{s.loc['S5', 'financial_impact_inr'] / 1e5:.1f}",
             ModC=f"{s.loc['S6', 'financial_impact_inr'] / 1e5:.1f}", SevRed=f"{100 * (1 - s.loc['S9', 'financial_impact_inr'] / s.loc['S7', 'financial_impact_inr']):.0f}",
             FullRecC=f"{100 * s.loc['S9', 'feasibility_full_recovery_share']:.0f}", Reps=str(int(s.replications.iloc[0])),
             Censored=f"{100 * s.recovery_censored_share.max():.0f}")
    reps = pd.read_csv(EXPERIMENTS / "exp4_5_scenarios" / "scenario_replications.csv")
    win = reps.loc[reps.groupby(["severity", "replication"]).financial_impact_inr.idxmin()].groupby("severity").policy.value_counts(normalize=True)
    m.update(ModAWins=f"{100 * win.get(('Moderate', 'A: No intervention'), 0):.0f}", SevCWins=f"{100 * win.get(('Severe', 'C: Optimisation'), 0):.0f}")
    run = j("exp4_5_scenarios")
    m.update(HubObs=str(run["hub_edges"]["observed"]), HubHid=str(run["hub_edges"]["hidden"]), McSE=f"{100 * run['mc_convergence_final_relative_se']:.1f}")
    (OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")


def stats_table():
    st = json.loads((EXPERIMENTS / "statistics.json").read_text())
    e1, e3 = st["exp1"]["paired"], st["exp3"]["delta_auc_xgb_minus_mode"]
    pf = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731
    L = lambda v: f"{v / 1e5:+.2f}" if abs(v) < 1e6 else f"{v / 1e5:+.1f}"  # noqa: E731
    Lc = lambda c: f"[{c[0] / 1e5:.3f}, {c[1] / 1e5:.3f}]" if max(abs(c[0]), abs(c[1])) < 1e5 else f"[{c[0] / 1e5:.2f}, {c[1] / 1e5:.2f}]" if max(abs(c[0]), abs(c[1])) < 1e6 else f"[{c[0] / 1e5:.1f}, {c[1] / 1e5:.1f}]"  # noqa: E731
    rows = [r"\multicolumn{8}{@{}l}{\textit{Models: bootstrap, $B$=1,000, two-sided}}\\",
            f"E1 & LR$-$XGB, ROC-AUC & {e1['ROC-AUC LR - XGB']['mean']:+.3f} & [{e1['ROC-AUC LR - XGB']['ci'][0]:.3f}, {e1['ROC-AUC LR - XGB']['ci'][1]:.3f}] & -- & -- & {pf(e1['ROC-AUC LR - XGB']['p'])} & --\\\\",
            f"E1 & LR$-$XGB, PR-AUC & {e1['PR-AUC LR - XGB']['mean']:+.3f} & [{e1['PR-AUC LR - XGB']['ci'][0]:.3f}, {e1['PR-AUC LR - XGB']['ci'][1]:.3f}] & -- & -- & {pf(e1['PR-AUC LR - XGB']['p'])} & --\\\\",
            f"E1 & ECE, raw$-$Platt & {e1['ECE raw - Platt (XGB)']['mean']:+.4f} & [{e1['ECE raw - Platt (XGB)']['ci'][0]:.3f}, {e1['ECE raw - Platt (XGB)']['ci'][1]:.3f}] & -- & -- & {pf(e1['ECE raw - Platt (XGB)']['p'])} & --\\\\",
            f"E3 & XGB$-$mode, AUC & {e3['mean']:+.3f} & [{e3['ci'][0]:.3f}, {e3['ci'][1]:.3f}] & -- & -- & {pf(e3['p'])} & --\\\\",
            r"\midrule\multicolumn{8}{@{}l}{\textit{Policies: saving in INR lakh; two-sided Wilcoxon}}\\"]
    for r in st["scenarios"]:
        rows.append(f"{r['severity'][:3]}. & {r['comparison'].replace(' vs ', ' vs.\\ ')} & {L(r['mean_saving'])} & {Lc(r['ci'])} & {L(r['median'])} & {100 * r['share_second_cheaper']:.0f} & {pf(r['p_raw'])} & {pf(r['p_holm'])}\\\\")
    tex = (r"""\begin{table}[t]\centering\caption{Statistical tests. E1: bootstrap over 500 suppliers; E3: over 16,840 orders. Policies: saving = impact(first)$-$impact(second) over 500 CRN pairs, Holm over 9; CI of the mean; Med.\ = median; Win = \% of replications where the second policy is cheaper.}\label{tab:stats}
\scriptsize\setlength{\tabcolsep}{1.2pt}\begin{tabular}{@{}llrcrrrr@{}}\toprule
 & Comparison & Mean & 95\% CI & Med. & Win\% & $p$ & $p_{\mathrm{Holm}}$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "stats.tex").write_text(tex)


def ablation_table():
    f = EXPERIMENTS / "robustness" / "ablation_summary.csv"
    if not f.exists():
        return
    a = pd.read_csv(f)
    st = {(r["severity"], r["first"], r["second"]): r for r in json.loads((EXPERIMENTS / "statistics.json").read_text())["ablation"]}
    arms = list(dict.fromkeys(a.policy))
    lab = {arms[0]: ("A", "--", "--"), arms[1]: ("B-obs", "rule", "observed"), arms[2]: ("B-pred", "rule", "obs.+pred."),
           arms[3]: ("C-obs", "MILP", "observed"), arms[4]: ("C-pred = C", "MILP", "obs.+pred."), arms[5]: ("C-oracle", "MILP", "true")}
    rows = []
    for arm in arms:
        cells = []
        for sv in ["Mild", "Moderate", "Severe"]:
            r = a[(a.severity == sv) & (a.policy == arm)].iloc[0]
            cells.append(f"{r.impact_inr / 1e5:.1f}$\\pm${1.96 * r.impact_se / 1e5:.1f}")
        n, lg, g = lab[arm]
        rows.append(f"{n} & {lg} & {g} & " + " & ".join(cells) + r"\\")
    pf = lambda p: "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")  # noqa: E731
    con = []
    for x, y, t in [(arms[3], arms[4], "Links, MILP: C-obs$-$C"), (arms[1], arms[2], "Links, rule: B-obs$-$B-pred"),
                    (arms[1], arms[3], "MILP, observed: B-obs$-$C-obs")]:
        v = [st[(sv, x, y)] for sv in ["Mild", "Moderate", "Severe"]]
        con.append(f"\\multicolumn{{3}}{{@{{}}l}}{{{t}}} & " + " & ".join(f"{q['mean_saving'] / 1e5:+.1f}/{q['median'] / 1e5:+.1f}" for q in v) + r"\\")
        con.append(r"\multicolumn{3}{@{}r}{\textit{$p_{\mathrm{Holm}}$}} & " + " & ".join(pf(q["p_holm"]) for q in v) + r"\\")
    tex = (r"""\begin{table}[t]\centering\caption{Link-information ablation (RQ4b). Mean simulated impact, INR lakh $\pm$ 95\% CI (500 CRN replications); only logic or known graph changes. Lower block: paired saving, mean/median, Holm-adjusted Wilcoxon $p$ over 12 comparisons.}\label{tab:abl}
\scriptsize\setlength{\tabcolsep}{2.2pt}\begin{tabular}{@{}lllrrr@{}}\toprule
Arm & Logic & Graph known & Mild & Moderate & Severe\\\midrule
""" + "\n".join(rows) + r"\midrule" + "\n" + "\n".join(con) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "ablation.tex").write_text(tex)


def sens_table():
    """Compact one-at-a-time sensitivity table: one row per factor, low and high setting side by side."""
    f = EXPERIMENTS / "robustness" / "sensitivity.csv"
    if not f.exists():
        return
    d = pd.read_csv(f).set_index(["setting", "severity"])
    sev = lambda k: d.loc[(k, "Severe")]  # noqa: E731
    mil = lambda k: d.loc[(k, "Mild")]  # noqa: E731
    cr = lambda r: f"{r.save_C_over_A / 1e7:.2f}"  # noqa: E731
    lk = lambda r: f"{r.save_C_over_A / 1e5:+.2f}"  # noqa: E731
    factors = [("Base (200 reps)", "base", None), ("Mgmt.\\ overhead/day: 0 / 50k", "overhead 0", "overhead 50k"),
               ("Shortage penalty: 5 / 30\\%", "penalty 5%", "penalty 30%"), ("Interruption/plant-day: 25k / 150k", "interruption 25k", "interruption 150k"),
               ("Nominal duration: 30 / 90 d", "duration 30 d", "duration 90 d"), ("Alt.\\ spare capacity: $\\times$0.5 / 1.5", "spare capacity x0.5", "spare capacity x1.5"),
               ("Alt.\\ failure risk: $\\times$0.5 / 2$^\\dagger$", "alternate risk x0.5", "alternate risk x2"),
               ("Known links: $-$50\\% deep / $+$50\\% hidden", "visibility -50% deep links", "visibility +50% hidden links")]
    rows = []
    for lab, lo, hi in factors:
        if hi is None:
            r = sev(lo)
            rows.append(f"{lab} & {cr(r)} [{r.save_lo / 1e7:.2f}, {r.save_hi / 1e7:.2f}] & {lk(mil(lo))}\\\\")
        else:
            rows.append(f"{lab} & {cr(sev(lo))} / {cr(sev(hi))} & {lk(mil(lo))} / {lk(mil(hi))}\\\\")
    best_sev = set(d.xs("Severe", level="severity").best)
    best_mild = set(d.xs("Mild", level="severity").best)
    tex = (r"""\begin{table}[t]\centering\caption{One-at-a-time sensitivity (200 CRN replications per cell). Saving A$-$C = impact(A)$-$impact(C): positive means optimisation (C) is cheaper. Severe in INR crore, mild in INR lakh; each factor shows its low / high setting. The cheapest policy was """ +
           ("/".join(sorted(best_sev))) + r" for severe and " + ("/".join(sorted(best_mild))) + r""" for mild shocks in every row (ties go to A). Known-link rows change what B and C know, not the true network. $^\dagger$Changes the random stream; compare within the row. 95\% CIs for every cell: \texttt{experiments/robustness/sensitivity.csv}.}\label{tab:sens}
\scriptsize\setlength{\tabcolsep}{2.4pt}\begin{tabular}{@{}lcc@{}}\toprule
Factor: low / high setting & Severe A$-$C, Cr & Mild A$-$C, L\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "sens.tex").write_text(tex)


def stats_macros():
    st = json.loads((EXPERIMENTS / "statistics.json").read_text())
    e1 = st["exp1"]
    m = dict(CiLrRoc=f"{e1['LR']['roc'][0]:.3f}--{e1['LR']['roc'][1]:.3f}", CiXgbRoc=f"{e1['XGB']['roc'][0]:.3f}--{e1['XGB']['roc'][1]:.3f}",
             CiLrPr=f"{e1['LR']['pr'][0]:.3f}--{e1['LR']['pr'][1]:.3f}", CiXgbPr=f"{e1['XGB']['pr'][0]:.3f}--{e1['XGB']['pr'][1]:.3f}",
             DRoc=f"{e1['paired']['ROC-AUC LR - XGB']['mean']:.3f}", DRocP=f"{e1['paired']['ROC-AUC LR - XGB']['p']:.3f}",
             DEce=f"{e1['paired']['ECE raw - Platt (XGB)']['mean']:.4f}", DEceL=f"{e1['paired']['ECE raw - Platt (XGB)']['ci'][0]:.3f}",
             DEceH=f"{e1['paired']['ECE raw - Platt (XGB)']['ci'][1]:.3f}", DEceP=f"{e1['paired']['ECE raw - Platt (XGB)']['p']:.2f}",
             DcCi=f"{st['exp3']['xgb_auc_ci'][0]:.3f}--{st['exp3']['xgb_auc_ci'][1]:.3f}", DcDelta=f"{st['exp3']['delta_auc_xgb_minus_mode']['mean']:.3f}")
    sens = EXPERIMENTS / "sensitivity_lr_risk" / "scenario_results_lr_risk.csv"
    if sens.exists():
        sl = pd.read_csv(sens).set_index("scenario")
        cp = pd.read_csv(EXPERIMENTS / "sensitivity_lr_risk" / "scenario_comparison_lr_risk.csv")
        sv = cp[(cp.severity == "Severe") & (cp.comparison == "A: No intervention minus C: Optimisation")].iloc[0]
        m.update(SensSevC=f"{sl.loc['S9', 'financial_impact_inr'] / 1e7:.2f}", SensSaveAC=f"{sv.mean_saving_inr / 1e7:.2f}",
                 SensModC=f"{sl.loc['S6', 'financial_impact_inr'] / 1e5:.1f}")
    m["DcCi"] = f"{st['exp3']['xgb_auc_ci'][0]:.3f}--{st['exp3']['xgb_auc_ci'][1]:.3f}"
    m["DcOrders"] = f"{st['exp3']['n_orders']:,}"
    sc = {(r["severity"], r["comparison"]): r for r in st["scenarios"]}
    m.update(ModACmed=f"{-sc[('Moderate', 'A vs C')]['median'] / 1e5:.1f}", ModACwin=f"{100 * sc[('Moderate', 'A vs C')]['share_second_cheaper']:.0f}",
             SevACmed=f"{sc[('Severe', 'A vs C')]['median'] / 1e7:.2f}", SevACwin=f"{100 * sc[('Severe', 'A vs C')]['share_second_cheaper']:.0f}",
             MildACsd=f"{1e-3 * 0:.0f}")
    ab = EXPERIMENTS / "robustness" / "ablation_summary.csv"
    if ab.exists():
        a = pd.read_csv(ab).set_index(["severity", "policy"])["impact_inr"]
        g = lambda sv, k: a[[i for i in a.index if i[0] == sv and i[1].startswith(k)][0]]  # noqa: E731
        abl = {(r["severity"], r["first"][:6], r["second"][:6]): r for r in st["ablation"]}
        lv = abl[("Severe", "C-obs:", "C-pred")]
        lm = abl[("Moderate", "C-obs:", "C-pred")]
        mv = abl[("Severe", "B-obs:", "C-obs:")]
        m.update(AblCobs=f"{g('Severe', 'C-obs') / 1e7:.2f}", AblCpred=f"{g('Severe', 'C-pred') / 1e7:.2f}", AblOracle=f"{g('Severe', 'C-oracle') / 1e7:.2f}",
                 AblBpred=f"{g('Severe', 'B-pred') / 1e7:.2f}", AblBobs=f"{g('Severe', 'B-obs') / 1e7:.2f}",
                 AblLinkVal=f"{lv['mean_saving'] / 1e7:.2f}", AblLinkValL=f"{lv['ci'][0] / 1e7:.2f}", AblLinkValH=f"{lv['ci'][1] / 1e7:.2f}",
                 AblLinkShare=f"{100 * lv['mean_saving'] / (g('Severe', 'B-obs') - g('Severe', 'C-pred')):.0f}",
                 AblMilpVal=f"{mv['mean_saving'] / 1e7:.2f}", AblModMean=f"{lm['mean_saving'] / 1e5:.1f}", AblModMed=f"{-lm['median'] / 1e5:.1f}",
                 AblModOracle=f"{g('Moderate', 'C-oracle') / 1e5:.1f}", AblModCpred=f"{g('Moderate', 'C-pred') / 1e5:.1f}", AblModCobs=f"{g('Moderate', 'C-obs') / 1e5:.1f}")
    sp = EXPERIMENTS / "robustness" / "sensitivity.csv"
    if sp.exists():
        d = pd.read_csv(sp)
        sv = d[d.severity == "Severe"]
        nd = sv[~sv.setting.str.startswith("duration")]
        m.update(SensLo=f"{sv.save_C_over_A.min() / 1e7:.2f}", SensHi=f"{sv.save_C_over_A.max() / 1e7:.2f}",
                 SensNdLo=f"{nd.save_C_over_A.min() / 1e7:.2f}", SensNdHi=f"{nd.save_C_over_A.max() / 1e7:.2f}",
                 SensN=str(d.setting.nunique()), SensSevCbest=str(int((sv.best == "C").sum())),
                 SensMildAbest=str(int((d[d.severity == "Mild"].best == "A").sum())))
    with open(OUT / "numbers.tex", "a") as f:
        f.write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))


def decision():
    """Worked decision example from experiments/decision_example.json (output of ml.decision.engine.evaluate)."""
    d = json.loads((EXPERIMENTS / "decision_example.json").read_text())
    names = {"routine_monitoring": "Routine monitoring", "enhanced_monitoring": "Enhanced monitoring",
             "contingency_review": "Contingency review", "escalate_recovery": "Escalate \\& recover"}
    cost = d["expected_cost_by_action_inr"]
    rows = [f"{names[k]} & {v / 1e3:.1f}{' $\\leftarrow$' if k == d['recommended_action'] else ''}\\\\" for k, v in cost.items()]
    be = list(d["break_even_probabilities"].values())
    drivers = ", ".join(f"{c['feature'].replace('_', ' ').replace('mean delay days 90d', 'mean delay (90 d)').replace('max dependency pct', 'dependency share')} ({c['shap_log_odds']:+.2f})" for c in d["top_feature_contributions"][:3])
    rp = d.get("recovery_plan") or {}
    tex = (r"""\begin{table}[t]\centering\caption{Worked decision for supplier """ + d["supplier_id"] + r""" (Tier-""" + str(d["tier"]) +
           r""", synthetic) at $t$=""" + d["prediction_timestamp"][:10] + r""", produced end-to-end by the decision engine.}\label{tab:decision}
\scriptsize\setlength{\tabcolsep}{3pt}\begin{tabular}{@{}p{0.47\columnwidth}p{0.47\columnwidth}@{}}\toprule
\multicolumn{2}{@{}p{0.97\columnwidth}@{}}{Raw / calibrated 30-day risk: """ + f"{100 * d['disruption_probability']:.1f}\\,\\% / \\textbf{{{100 * d['calibrated_probability']:.1f}\\,\\%}}" +
           r""" \quad Exposure $E_i$: INR """ + f"{d['network_exposure_inr'] / 1e5:.2f}" + r""" lakh}\\
\multicolumn{2}{@{}p{0.97\columnwidth}@{}}{Break-even $q^*$: """ + " / ".join(f"{100 * b:.1f}\\,\\%" for b in be) + r""" \quad Cover: """ +
           ", ".join(f"{v:.0f} d" for v in d["inventory_coverage_days"].values()) + r"""}\\
\multicolumn{2}{@{}p{0.97\columnwidth}@{}}{SHAP drivers: """ + drivers + r"""}\\\midrule
Action & Expected cost (INR '000)\\\midrule
""" + "\n".join(rows) + r"""
\midrule\multicolumn{2}{@{}p{0.97\columnwidth}@{}}{Recovery MILP: """ + f"{rp.get('solver', {}).get('status', 'n/a')}, cost INR {rp.get('estimated_recovery_cost_inr', 0) / 1e3:.1f}k" + r"""}\\
\bottomrule\end{tabular}\end{table}""")
    (OUT / "decision.tex").write_text(tex)


def multiworld():
    mw = EXPERIMENTS / "multiworld"
    if not (mw / "summary.json").exists():
        return
    sm = json.loads((mw / "summary.json").read_text())
    t = pd.read_csv(mw / "world_policy_table.csv")
    d = pd.read_csv(mw / "sims.csv.gz")
    j = t[t.econ == "joint"]
    mix = j[j.severity.isna()]
    mmean = mix.pivot(index="seed", columns="policy", values="mean")
    mcv = mix.pivot(index="seed", columns="policy", values="cvar95")
    sev = d[(d.econ == "joint") & (d.severity == "Severe")].groupby(["seed", "arm"]).impact
    smean = sev.mean().unstack()
    scv = sev.apply(lambda x: float(np.sort(x.values)[95:].mean())).unstack()
    rows = []
    lab = {"A": "A none", "B": "B rule, observed", "C": "C MILP, obs.+pred.", "R50": r"R50 (A if $<$50\%, else C)", "R100": r"R100 (C only at 100\%)"}
    for pol in ["A", "B", "C", "R50", "R100"]:
        best = 100 * (mmean.idxmin(axis=1) == pol).mean()
        exc = 100 * (mmean[pol] / mmean.min(axis=1) - 1).median()
        cvl = 100 * (mcv[pol] <= mcv.min(axis=1) * 1.0001).mean()
        arm = pol if pol in ("A", "B", "C") else "C"
        sv_save = "--" if pol in ("A", "R50", "R100") else f"{100 * ((smean['A'] - smean[arm]) / smean['A']).median():+.0f}"
        sv_win = "--" if pol in ("A", "R50", "R100") else f"{100 * (smean[arm] < smean['A']).mean():.0f}"
        sv_cv = "--" if pol in ("A", "R50", "R100") else f"{100 * (scv[arm] < scv['A']).mean():.0f}"
        rows.append(f"{lab[pol]} & {best:.0f} & {exc:.1f} & {cvl:.0f} & {sv_save} & {sv_win} & {sv_cv}\\\\")
    arm = "C-obs"
    rows.append(r"\midrule " + f"C-obs MILP, observed$^\\ast$ & -- & -- & -- & {100 * ((smean['A'] - smean[arm]) / smean['A']).median():+.0f} & {100 * (smean[arm] < smean['A']).mean():.0f} & {100 * (scv[arm] < scv['A']).mean():.0f}\\\\")
    arm = "C-oracle"
    rows.append(f"C-oracle MILP, true graph & -- & -- & -- & {100 * ((smean['A'] - smean[arm]) / smean['A']).median():+.0f} & {100 * (smean[arm] < smean['A']).mean():.0f} & {100 * (scv[arm] < scv['A']).mean():.0f}\\\\")
    tex = (r"""\begin{table}[t]\centering\caption{Pre-registered multi-world test: 24 independently generated networks, each with a joint Latin-hypercube draw of visibility and economic parameters; frozen policy; 100 CRN replications per cell. Mixture = equal-weight mild/moderate/severe. Best\% = share of worlds with lowest expected cost; Excess = median \% above the best policy; Tail = share of worlds with the lowest CVaR$_{95}$. Severe: median saving vs.\ A (\%), share of worlds cheaper than A, share with lower CVaR$_{95}$ than A. $^\ast$Exploratory (not pre-registered).}\label{tab:mw}
\scriptsize\setlength{\tabcolsep}{1.9pt}\begin{tabular}{@{}lrrrrrr@{}}\toprule
 & \multicolumn{3}{c}{Severity mixture} & \multicolumn{3}{c}{Severe shock}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Policy & Best\% & Excess & Tail\% & Save\% & Win\% & Tail\%\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "multiworld.tex").write_text(tex)
    a, w, tb = sm["audit_base"], sm["audit_worlds"], sm["timing_base_severe"]
    pct = lambda v: f"{100 * v:.1f}\\%"  # noqa: E731
    d1b = 100 * (a["d1_policy"] - a["d1_monitor"]) / a["d1_monitor"]
    rows = [r"\multicolumn{3}{@{}l}{\textit{Risk that drives actions (Platt-calibrated XGBoost, test months)}}\\",
            f"ECE, all suppliers / cocoa alternates & {a['ece']:.3f} / {a['alt_ece']:.3f} & {w['ece_median']:.3f} / {w['alt_ece_median']:.3f}\\\\",
            f"Alternates: predicted vs.\\ realised rate & {pct(a['alt_mean_q'])} vs.\\ {pct(a['alt_prevalence'])} & {pct(w['alt_mean_q_median'])} vs.\\ {pct(w['alt_prev_median'])}\\\\",
            f"Worlds where alternates are under-predicted & -- & {100 * w['alt_underpredicted_share']:.0f}\\%\\\\",
            r"\midrule\multicolumn{3}{@{}l}{\textit{Decision timing, severe shock (day of horizon; medians)}}\\",
            f"Detection / C order / C delivery / B delivery & {tb['detection_day']} / {tb['first_order_day_median']:.0f} / {tb['first_delivery_day_median']:.0f} / {tb['B_first_delivery_day_median']:.0f} & --\\\\",
            f"First shortage without intervention (A) & {tb['A_first_shortage_day_median']:.0f} & --\\\\",
            f"C delivers before A's first shortage & {100 * tb['share_delivery_before_shortage']:.0f}\\% of reps & --\\\\",
            r"\midrule\multicolumn{3}{@{}l}{\textit{Monthly action rule D1 vs.\ monitor-only (realised, test months)}}\\",
            f"Cost change of D1 & {d1b:+.1f}\\% & {w['d1_vs_monitor_pct_median']:+.1f}\\% (median)\\\\",
            f"Worlds where D1 is cheaper & -- & {100 * w['d1_better_share']:.0f}\\%\\\\",
            f"Perfect-foresight bound below D1 & {100 * (a['d1_policy'] - a['d1_oracle']) / a['d1_oracle']:.0f}\\% & {w['d1_gap_to_oracle_pct_median']:.0f}\\% (median)\\\\"]
    tex = (r"""\begin{table}[t]\centering\caption{Prediction-to-action audit: base network (seed 42) and median over the 24 worlds. The simulator draws alternates' failures from the same calibrated risk, so under-prediction is tested separately by the $\times$0.5/$\times$2 risk rows of Table~\ref{tab:sens}.}\label{tab:audit}
\scriptsize\setlength{\tabcolsep}{2pt}\begin{tabular}{@{}lll@{}}\toprule
Audit item & Base network & 24 worlds\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "audit.tex").write_text(tex)
    e = sm["exploratory_not_preregistered"]["joint"]["Severe"]
    m = dict(MwN=str(sm["n_worlds"]), MwCrit=f"{100 * sm['joint']['criterion_share']:.0f}", MwBbest=f"{100 * sm['joint']['mixture_best_share'].get('B', 0):.0f}",
             MwCsevWin=f"{100 * sm['joint']['severity']['Severe']['share_C_cheaper']:.0f}", MwCsevSave=f"{sm['joint']['severity']['Severe']['median_saving_pct']:.0f}",
             MwCsevTail=f"{100 * sm['joint']['severity']['Severe']['share_C_lower_cvar']:.0f}",
             MwCmodWin=f"{100 * sm['joint']['severity']['Moderate']['share_C_cheaper']:.0f}",
             MwVplNeg=f"{100 * (1 - sm['joint']['links']['vpl_positive_share']):.0f}", MwVpl=f"{-sm['joint']['links']['vpl_median_cr']:.2f}",
             MwEvpi=f"{sm['joint']['links']['evpi_median_cr']:.2f}", MwVplBase=f"{100 * (1 - sm['base']['links']['vpl_positive_share']):.0f}",
             MwCobsWin=f"{100 * e['cobs_beats_A_share']:.0f}", MwCobsB=f"{100 * e['cobs_beats_B_share']:.0f}", MwCobsTail=f"{100 * e['cobs_lower_cvar_than_A_share']:.0f}",
             MwCobsBest=f"{100 * e['cobs_cheapest_share']:.0f}",
             MwRho=f"{sm['exploratory_not_preregistered']['joint']['spearman_saving_vs_A_impact']:.2f}",
             MwHi=f"{100 * sm['exploratory_not_preregistered']['joint']['C_beats_A_share_high_exposure']:.0f}",
             MwLo=f"{100 * sm['exploratory_not_preregistered']['joint']['C_beats_A_share_low_exposure']:.0f}",
             MwCritBase=f"{100 * sm['base']['criterion_share']:.0f}", MwAltUnder=f"{100 * sm['audit_worlds']['alt_underpredicted_share']:.0f}",
             MwDone=f"{100 * sm['audit_worlds']['d1_better_share']:.0f}")
    with open(OUT / "numbers.tex", "a") as f:
        f.write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))


def confirmation():
    cf = EXPERIMENTS / "confirmation" / "summary.json"
    if not cf.exists():
        return
    c = json.loads(cf.read_text())
    s1 = json.loads((EXPERIMENTS / "multiworld" / "summary.json").read_text())
    pc = lambda v: f"{100 * v:.0f}\\%"  # noqa: E731
    verdict = lambda ok, yes="confirmed": r"\textbf{" + yes + "}" if ok else "not supported"  # noqa: E731
    rows = [f"1 & R50 meets criterion & $\\ge$80\\% & {pc(s1['joint']['criterion_share'])} & {verdict(s1['joint']['criterion_met'])}\\\\",
            r"\midrule",
            f"2 & H5 C-obs beats A (cost / CVaR) & $\\ge$75\\% & {pc(c['H5']['cobs_cheaper_than_A'])} / {pc(c['H5']['cobs_lower_cvar_than_A'])} & {verdict(c['H5']['passed'])}\\\\",
            f"2 & H6 verified links beat C-obs (500/100) & $\\ge$60\\% & {pc(c['H6']['ver500_cheaper_than_cobs'])} / {pc(c['H6']['ver100_cheaper_than_cobs'])} & {verdict(c['H6']['passed'])}\\\\",
            f"2 & H7 unverified links cost more & $\\ge$60\\% & {pc(c['H7']['C_costlier_than_cobs'])} & {verdict(c['H7']['passed'], 'replicated')}\\\\",
            f"2 & H8 R-obs meets criterion & $\\ge$80\\% & {pc(c['H8_R-obs']['criterion_share'])} & {verdict(c['H8_R-obs']['passed'])}\\\\",
            f"2 & H8 R-ver meets criterion & $\\ge$80\\% & {pc(c['H8_R-ver']['criterion_share'])} & {verdict(c['H8_R-ver']['passed'])}\\\\"]
    rv = EXPERIMENTS / "real_validation" / "summary.json"
    r = json.loads(rv.read_text()) if rv.exists() else None
    if r:
        h9, h10, h11 = r["H9"], r["H10"], r["H11"]
        p9 = h9["scores"]["production_corr"]
        rows += [r"\midrule",
                 f"3 & H9 hidden links found from data & AUC$\\ge$.65 & {p9['roc_auc']:.2f} [{p9['ci95'][0]:.2f},{p9['ci95'][1]:.2f}] & {verdict(h9['passed'])}\\\\",
                 f"3 & H10 neighbours aid forecast & gain$>$0$^\\dagger$ & ${h10['gain']:+.3f}$ & {verdict(h10['passed'])}\\\\",
                 f"3 & H11 predicted links recover gain & $\\ge$50\\% & no gain & {verdict(h11['passed'])}\\\\"]
    tex = (r"""\begin{table}[t]\centering\caption{All pre-registered tests (severe shock unless stated). Studies 1--2: synthetic (seeds 1001--1024; 2001--2024, new joint draws); result = share of worlds; criterion = within 2\,\% of the best expected cost and CVaR$_{95}$ below A. Study 3: \emph{real} SupplyGraph network. $^\dagger$CI excludes 0 and beats 95\% of degree-preserving rewirings. Hypotheses and thresholds were committed before each run.}\label{tab:prereg}
\scriptsize\setlength{\tabcolsep}{2.4pt}\begin{tabular}{@{}cllll@{}}\toprule
St. & Hypothesis & Pass if & Result & Verdict\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")
    (OUT / "prereg.tex").write_text(tex)
    mx, v = c["mixture"], c["verification"]
    m = dict(CfN=str(c["n_worlds"]), CfHfiveA=f"{100 * c['H5']['cobs_cheaper_than_A']:.0f}", CfHfiveB=f"{100 * c['H5']['cobs_lower_cvar_than_A']:.0f}",
             CfHsix=f"{100 * c['H6']['ver500_cheaper_than_cobs']:.0f}", CfHsixC=f"{100 * c['H6']['ver100_cheaper_than_cobs']:.0f}",
             CfHseven=f"{100 * c['H7']['C_costlier_than_cobs']:.0f}", CfHeightObs=f"{100 * c['H8_R-obs']['criterion_share']:.0f}",
             CfHeightVer=f"{100 * c['H8_R-ver']['criterion_share']:.0f}", CfRobsBest=f"{100 * mx['best_share'].get('R-obs', 0):.0f}",
             CfRverBest=f"{100 * mx['best_share'].get('R-ver', 0):.0f}",
             CfRobsExcess=f"{mx['excess_pct_median']['R-obs']:.1f}", CfRobsSave=f"{mx['saving_vs_A_pct_median']['R-obs']:.1f}",
             CfRobsCvar=f"{mx['cvar_reduction_vs_A_pct_median']['R-obs']:.0f}", CfBexcess=f"{mx['excess_pct_median']['B']:.1f}",
             CfVerA=f"{v['confirmed_links_top100_median']:.0f}", CfVerB=f"{v['confirmed_links_top500_median']:.0f}",
             CfCobsSave=f"{c['severe_saving_vs_A_pct_median']['C-obs']:.1f}", CfCsave=f"{c['severe_saving_vs_A_pct_median']['C']:.1f}")
    if r:
        m.update(RvAuc=f"{p9['roc_auc']:.2f}", RvLo=f"{p9['ci95'][0]:.2f}", RvHi=f"{p9['ci95'][1]:.2f}",
                 RvPfifty=f"{100 * p9['precision_at_50']:.0f}", RvBase=f"{100 * h9['base_rate']:.0f}",
                 RvFiAuc=f"{h9['scores']['factory_issue_corr']['roc_auc']:.2f}", RvAa=f"{h9['scores']['adamic_adar_observed']['roc_auc']:.2f}",
                 RvHidden=str(r["hidden_pairs"]), RvObs=str(r["observed_pairs"]), RvGain=f"{h10['gain']:+.3f}",
                 RvGainLo=f"{h10['ci95'][0]:+.3f}", RvGainHi=f"{h10['ci95'][1]:+.3f}", RvPerm=f"{h10['permutation_p']:.2f}",
                 RvBasePr=f"{h10['base_pr_auc']:.3f}")
    with open(OUT / "numbers.tex", "a") as f:
        f.write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))


if __name__ == "__main__":
    macros()
    stats_macros()
    stats_table()
    ablation_table()
    sens_table()
    multiworld()
    confirmation()
    decision()
    exp1()
    graph()
    exp3()
    scen()
    print("tables written to", OUT)
