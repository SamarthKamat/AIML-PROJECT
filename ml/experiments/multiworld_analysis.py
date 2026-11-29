"""Analysis of the pre-registered multi-world study (documentation/robustness/PREREGISTRATION.md).

Reads experiments/multiworld/{design.csv, sims.csv.gz, audit.csv} and experiments/prediction_action/ (base network) and writes
experiments/multiworld/summary.json plus report tables (tables/multiworld.tex, tables/audit.tex) and figure fig_multiworld.pdf.
All decision criteria are those fixed in the pre-registration.   Run: python -m ml.experiments.multiworld_analysis
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.common.config import EXPERIMENTS, FIGURES, ROOT  # noqa: E402

MW = EXPERIMENTS / "multiworld"
PA = EXPERIMENTS / "prediction_action"
TAB = ROOT / "documentation" / "final_report" / "tables"
SEV = ["Mild", "Moderate", "Severe"]
RULES = {"A": {s: "A" for s in SEV}, "B": {s: "B" for s in SEV}, "C": {s: "C" for s in SEV},
         "R50": {"Mild": "A", "Moderate": "C", "Severe": "C"}, "R100": {"Mild": "A", "Moderate": "A", "Severe": "C"}}


def cvar(x, a=0.95):
    x = np.sort(np.asarray(x))
    return float(x[int(np.floor(a * len(x))):].mean())


def world_policy_table(d):
    """Per world x econ x policy (incl. rules): mixture mean, P95 and CVaR95 over an equal-weight severity mix."""
    rows = []
    for (seed, econ), g in d.groupby(["seed", "econ"]):
        piv = {(s, a): gg.sort_values("rep").impact.values for (s, a), gg in g.groupby(["severity", "arm"])}
        for pol, rule in RULES.items():
            pooled = np.concatenate([piv[(s, rule[s])] for s in SEV])        # equal reps per severity => equal weights
            rows.append(dict(seed=seed, econ=econ, policy=pol, mean=float(pooled.mean()), p95=float(np.quantile(pooled, .95)), cvar95=cvar(pooled)))
            for s in SEV:
                x = piv[(s, rule[s])]
                rows.append(dict(seed=seed, econ=econ, policy=pol, severity=s, mean=float(x.mean()), p95=float(np.quantile(x, .95)), cvar95=cvar(x)))
    return pd.DataFrame(rows)


def main():
    design = pd.read_csv(MW / "design.csv")
    d = pd.read_csv(MW / "sims.csv.gz")
    aud = pd.read_csv(MW / "audit.csv")
    t = world_policy_table(d)
    mix = t[t.severity.isna()].drop(columns="severity")
    out = dict(n_worlds=int(d.seed.nunique()), reps=int(d.rep.nunique()))
    for econ in ["base", "joint"]:
        m = mix[mix.econ == econ].pivot(index="seed", columns="policy", values="mean")
        cv = mix[mix.econ == econ].pivot(index="seed", columns="policy", values="cvar95")
        best = m.min(axis=1)
        crit = ((m["R50"] <= 1.02 * best) & (cv["R50"] < cv["A"]))
        sev = t[(t.econ == econ) & t.severity.notna() & t.policy.isin(["A", "B", "C"])]
        cheapest = {s: sev[sev.severity == s].loc[lambda x: x.groupby("seed")["mean"].idxmin()].policy.value_counts(normalize=True).round(3).to_dict()
                    for s in SEV}
        sav = {}
        for s in SEV:
            p = sev[sev.severity == s].pivot(index="seed", columns="policy", values="mean")
            pc = sev[sev.severity == s].pivot(index="seed", columns="policy", values="cvar95")
            r = (p["A"] - p["C"]) / p["A"]
            sav[s] = dict(median_saving_pct=round(100 * float(r.median()), 1), q25=round(100 * float(r.quantile(.25)), 1),
                          q75=round(100 * float(r.quantile(.75)), 1), share_C_cheaper=round(float((p["C"] < p["A"]).mean()), 3),
                          share_C_lower_cvar=round(float((pc["C"] < pc["A"]).mean()), 3),
                          median_A_cr=round(float(p["A"].median()) / 1e7, 3), median_C_cr=round(float(p["C"].median()) / 1e7, 3))
        rel = (m.div(best, axis=0) - 1) * 100
        out[econ] = dict(criterion_share=round(float(crit.mean()), 3), criterion_met=bool(crit.mean() >= 0.8),
                         mixture_best_share=m.idxmin(axis=1).value_counts(normalize=True).round(3).to_dict(),
                         mixture_excess_pct_median={k: round(float(v), 1) for k, v in rel.median().items()},
                         mixture_cvar_vs_A_lower_share={k: round(float((cv[k] < cv["A"]).mean()), 3) for k in RULES if k != "A"},
                         cheapest_by_severity=cheapest, severity=sav)
        # value of predicted links (severe)
        g = d[(d.econ == econ) & (d.severity == "Severe")].groupby(["seed", "arm"]).impact.mean().unstack()
        vpl, evpi = g["C-obs"] - g["C"], g["C-obs"] - g["C-oracle"]
        ok = evpi > 0.05 * g["C-obs"]
        out[econ]["links"] = dict(vpl_median_cr=round(float(vpl.median()) / 1e7, 3), vpl_positive_share=round(float((vpl > 0).mean()), 3),
                                  evpi_median_cr=round(float(evpi.median()) / 1e7, 3),
                                  capture_median=round(float((vpl[ok] / evpi[ok]).median()), 3) if ok.any() else None, n_capture=int(ok.sum()),
                                  B_pred_note="see base study")
    # EXPLORATORY (not pre-registered): the MILP on the observed graph (C-obs) as an implementable policy
    expl = {}
    for econ in ["base", "joint"]:
        g = d[d.econ == econ].groupby(["seed", "severity", "arm"]).impact
        mean, cv = g.mean().unstack(), g.apply(cvar).unstack()
        e = {}
        for s in SEV:
            m, c = mean.xs(s, level="severity"), cv.xs(s, level="severity")
            impl = m[["A", "B", "C", "C-obs"]]
            e[s] = dict(median_lakh={k: round(float(v) / 1e5, 1) for k, v in m.median().items()},
                        cobs_cheapest_share=round(float((impl.idxmin(axis=1) == "C-obs").mean()), 3),
                        cobs_beats_A_share=round(float((m["C-obs"] < m["A"]).mean()), 3),
                        cobs_beats_B_share=round(float((m["C-obs"] < m["B"]).mean()), 3),
                        cobs_lower_cvar_than_A_share=round(float((c["C-obs"] < c["A"]).mean()), 3))
        sv = mean.xs("Severe", level="severity")
        r = (sv["A"] - sv["C"]) / sv["A"]
        e["spearman_saving_vs_A_impact"] = round(float(r.corr(sv["A"], method="spearman")), 2)
        hi = sv["A"] >= sv["A"].median()
        e["C_beats_A_share_high_exposure"] = round(float((sv["C"] < sv["A"])[hi].mean()), 3)
        e["C_beats_A_share_low_exposure"] = round(float((sv["C"] < sv["A"])[~hi].mean()), 3)
        expl[econ] = e
    out["exploratory_not_preregistered"] = expl
    # prediction-to-action audit
    out["audit_worlds"] = dict(ece_median=round(float(aud.ece.median()), 4), alt_ece_median=round(float(aud.alt_ece.median()), 4),
                               alt_mean_q_median=round(float(aud.alt_mean_q.median()), 4), alt_prev_median=round(float(aud.alt_prevalence.median()), 4),
                               alt_underpredicted_share=round(float((aud.alt_mean_q < aud.alt_prevalence).mean()), 3),
                               d1_vs_monitor_pct_median=round(float(((aud.d1_policy - aud.d1_monitor) / aud.d1_monitor * 100).median()), 2),
                               d1_better_share=round(float((aud.d1_policy < aud.d1_monitor).mean()), 3),
                               d1_gap_to_oracle_pct_median=round(float(((aud.d1_policy - aud.d1_oracle) / aud.d1_oracle * 100).median()), 1))
    if (PA / "sim_base_seed42.csv").exists():
        b = pd.read_csv(PA / "sim_base_seed42.csv")
        sv = b[b.severity == "Severe"]
        a_short = sv[sv.arm == "A"].set_index("rep").first_shortage_day
        c = sv[sv.arm == "C"].set_index("rep")
        both = (a_short >= 0) & (c.first_delivery_day >= 0)
        out["timing_base_severe"] = dict(detection_day=int(c.detection_day.iloc[0]), first_order_day_median=float(c[c.first_order_day >= 0].first_order_day.median()),
                                         first_delivery_day_median=float(c[c.first_delivery_day >= 0].first_delivery_day.median()),
                                         A_first_shortage_day_median=float(a_short[a_short >= 0].median()),
                                         share_delivery_before_shortage=round(float((c.first_delivery_day[both] < a_short[both]).mean()), 3),
                                         share_reps_A_short=round(float((a_short >= 0).mean()), 3),
                                         B_first_delivery_day_median=float(sv[(sv.arm == "B") & (sv.first_delivery_day >= 0)].first_delivery_day.median()))
        out["audit_base"] = json.loads((PA / "audit.json").read_text())
    (MW / "summary.json").write_text(json.dumps(out, indent=1))
    t.to_csv(MW / "world_policy_table.csv", index=False)
    figure(t, d, aud, design)
    print(json.dumps(out, indent=1))


def figure(t, d, aud, design):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.2, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#E6E9F0",
        "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42})
    col = {"A": "#D64545", "B": "#E0A21B", "C": "#2E9E6B", "R50": "#2F5D9F", "R100": "#7E57C2"}
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.0), gridspec_kw={"wspace": 0.55, "width_ratios": [1.2, 1, 1, 1]})
    sv = d[(d.econ == "joint") & (d.severity == "Severe")].groupby(["seed", "arm"]).impact.mean().unstack()
    arms = [("B", "B", col["B"]), ("C", "C (pred.)", col["C"]), ("C-obs", "C-obs", "#2F5D9F"), ("C-oracle", "C-orac.", "#9AA5B1")]
    for k, (a, lab, c) in enumerate(arms):
        r = 100 * (sv["A"] - sv[a]) / sv["A"]
        x = np.full(len(r), k) + np.random.default_rng(k).uniform(-0.18, 0.18, len(r))
        axs[0].scatter(x, r.clip(lower=-150), s=6, color=c, alpha=0.85, lw=0)
        axs[0].plot([k - 0.28, k + 0.28], [r.median()] * 2, color="black", lw=1)
    axs[0].axhline(0, color="grey", lw=0.6, ls=":")
    axs[0].set(xticks=range(4), xticklabels=[a[1] for a in arms], ylabel="saving vs. A (% of A's cost)", title="(a) Severe shock, 24 worlds")
    axs[0].tick_params(axis="x", labelsize=5.8)
    mix = t[(t.econ == "joint") & t.severity.isna()]
    for k, pol in enumerate(["A", "B", "C", "R50", "R100"]):
        m = mix[mix.policy == pol]
        rel = m.set_index("seed")["mean"] / mix.groupby("seed")["mean"].min()
        relc = m.set_index("seed")["cvar95"] / mix.groupby("seed")["cvar95"].min()
        axs[1].boxplot([100 * (rel - 1)], positions=[k], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col[pol], alpha=0.75, lw=0.5), medianprops=dict(color="black", lw=0.8))
        axs[2].boxplot([100 * (relc - 1)], positions=[k], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col[pol], alpha=0.75, lw=0.5), medianprops=dict(color="black", lw=0.8))
    for a, ttl, yl in [(axs[1], "(b) Expected cost", "% above best policy"), (axs[2], "(c) CVaR$_{95}$ (tail cost)", "% above best policy")]:
        a.set(xticks=range(5), xticklabels=["A", "B", "C", "R50", "R100"], title=ttl, ylabel=yl)
        a.tick_params(axis="x", labelsize=6.0)
    g = d[(d.econ == "joint") & (d.severity == "Severe")].groupby(["seed", "arm"]).impact.mean().unstack() / 1e7
    axs[3].scatter(g["C-obs"] - g["C-oracle"], g["C-obs"] - g["C"], s=9, color=col["R50"], lw=0)
    lim = max(0.05, float(np.nanmax((g["C-obs"] - g["C-oracle"]).abs())) * 1.1)
    axs[3].plot([-lim, lim], [-lim, lim], color="grey", lw=0.6, ls=":")
    axs[3].axhline(0, color="grey", lw=0.5)
    axs[3].set(xlabel="perfect-link value (INR Cr)", ylabel="predicted-link value (INR Cr)", title="(d) Value of links")
    for f in ("pdf", "png"):
        fig.savefig(FIGURES / f"fig_multiworld.{f}", bbox_inches="tight", pad_inches=0.02, dpi=220)


if __name__ == "__main__":
    main()
