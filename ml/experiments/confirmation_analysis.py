"""Analysis of the pre-registered confirmation study (documentation/robustness/PREREGISTRATION_CONFIRMATION.md).

Reads experiments/confirmation/{design.csv, sims.csv.gz} and writes experiments/confirmation/summary.json, the report table
tables/confirmation.tex, macros (appended by paper_tables) and figure fig_confirmation.pdf. Criteria are exactly those pre-registered.
Run: python -m ml.experiments.confirmation_analysis
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.common.config import EXPERIMENTS, FIGURES  # noqa: E402

CF = EXPERIMENTS / "confirmation"
SEV = ["Mild", "Moderate", "Severe"]
RULES = {"A": ("A", "A", "A"), "B": ("B", "B", "B"), "C": ("C", "C", "C"), "R-obs": ("A", "B", "C-obs"), "R-ver": ("A", "B", "C-ver500")}


def cvar(x, a=0.95):
    x = np.sort(np.asarray(x))
    return float(x[int(np.floor(a * len(x))):].mean())


def main():
    d = pd.read_csv(CF / "sims.csv.gz")
    d = d[d.econ == "joint"]
    g = d.groupby(["seed", "severity", "arm"]).impact
    mean, cv = g.mean().unstack(), g.apply(cvar).unstack()
    sv, svc = mean.xs("Severe", level="severity"), cv.xs("Severe", level="severity")
    nver = d[d.severity == "Severe"].groupby(["seed", "arm"]).n_verified.max().unstack()
    out = dict(n_worlds=int(d.seed.nunique()), reps=int(d.rep.nunique()), n_rows=int(len(d)))
    h5a, h5b = float((sv["C-obs"] < sv["A"]).mean()), float((svc["C-obs"] < svc["A"]).mean())
    h6 = float((sv["C-ver500"] < sv["C-obs"]).mean())
    h6_100 = float((sv["C-ver100"] < sv["C-obs"]).mean())
    h7 = float((sv["C"] > sv["C-obs"]).mean())
    out["H5"] = dict(cobs_cheaper_than_A=round(h5a, 3), cobs_lower_cvar_than_A=round(h5b, 3), passed=bool(h5a >= 0.75 and h5b >= 0.75))
    out["H6"] = dict(ver500_cheaper_than_cobs=round(h6, 3), ver100_cheaper_than_cobs=round(h6_100, 3), passed=bool(h6 >= 0.60))
    out["H7"] = dict(C_costlier_than_cobs=round(h7, 3), passed=bool(h7 >= 0.60))
    # H8: mixture rules
    mm, mc = {}, {}
    for pol, arms in RULES.items():
        mv, cvv = {}, {}
        for seed, w in d.groupby("seed"):
            pooled = np.concatenate([w[(w.severity == s) & (w.arm == a)].sort_values("rep").impact.values for s, a in zip(SEV, arms)])
            mv[seed], cvv[seed] = pooled.mean(), cvar(pooled)
        mm[pol], mc[pol] = pd.Series(mv), pd.Series(cvv)
    M, C = pd.DataFrame(mm), pd.DataFrame(mc)
    best = M.min(axis=1)
    for pol in ["R-obs", "R-ver"]:
        ok = (M[pol] <= 1.02 * best) & (C[pol] < C["A"])
        out[f"H8_{pol}"] = dict(criterion_share=round(float(ok.mean()), 3), passed=bool(ok.mean() >= 0.80),
                                 within2pct_share=round(float((M[pol] <= 1.02 * best).mean()), 3),
                                 lower_cvar_than_A_share=round(float((C[pol] < C["A"]).mean()), 3))
    out["mixture"] = dict(best_share=M.idxmin(axis=1).value_counts(normalize=True).round(3).to_dict(),
                          excess_pct_median={k: round(float(100 * (M[k] / best - 1).median()), 1) for k in M},
                          saving_vs_A_pct_median={k: round(float(100 * ((M["A"] - M[k]) / M["A"]).median()), 1) for k in M},
                          saving_vs_A_lakh_median={k: round(float((M["A"] - M[k]).median()) / 1e5, 2) for k in M},
                          cvar_reduction_vs_A_pct_median={k: round(float(100 * ((C["A"] - C[k]) / C["A"]).median()), 1) for k in M})
    # value of verification (severe), descriptive
    v500, v100 = sv["C-obs"] - sv["C-ver500"], sv["C-obs"] - sv["C-ver100"]
    out["verification"] = dict(confirmed_links_top100_median=float(nver["C-ver100"].median()), confirmed_links_top500_median=float(nver["C-ver500"].median()),
                               value_ver500_lakh_median=round(float(v500.median()) / 1e5, 2), value_ver100_lakh_median=round(float(v100.median()) / 1e5, 2),
                               value_per_candidate_ver500_inr_median=round(float((v500 / 500).median())), value_per_candidate_ver100_inr_median=round(float((v100 / 100).median())),
                               value_per_confirmed_link_ver500_inr_median=round(float((v500 / nver["C-ver500"]).median())))
    out["severe_median_lakh"] = {k: round(float(v) / 1e5, 1) for k, v in sv.median().items()}
    out["severe_saving_vs_A_pct_median"] = {k: round(float(100 * ((sv["A"] - sv[k]) / sv["A"]).median()), 1) for k in sv}
    out["severe_cheaper_than_A_share"] = {k: round(float((sv[k] < sv["A"]).mean()), 3) for k in sv}
    out["severe_lower_cvar_than_A_share"] = {k: round(float((svc[k] < svc["A"]).mean()), 3) for k in sv}
    (CF / "summary.json").write_text(json.dumps(out, indent=1))
    M.to_csv(CF / "mixture_mean.csv")
    C.to_csv(CF / "mixture_cvar.csv")
    figure(sv, svc, M, C)
    print(json.dumps(out, indent=1))


def figure(sv, svc, M, C):
    """Combined robustness figure: study 1 (24 worlds) and the confirmation study (24 new worlds)."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
                         "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.2, "xtick.labelsize": 6.2, "ytick.labelsize": 6.6,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True,
                         "grid.color": "#E6E9F0", "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42})
    col = {"A": "#D64545", "B": "#E0A21B", "C": "#2E9E6B", "C-obs": "#2F5D9F", "C-oracle": "#9AA5B1", "C-ver100": "#7E57C2",
           "C-ver500": "#C2185B", "R-obs": "#2F5D9F", "R-ver": "#C2185B"}
    s1 = pd.read_csv(EXPERIMENTS / "multiworld" / "sims.csv.gz")
    s1 = s1[(s1.econ == "joint") & (s1.severity == "Severe")].groupby(["seed", "arm"]).impact.mean().unstack()
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.05), gridspec_kw={"wspace": 0.5, "width_ratios": [1.05, 1.25, 1, 1]})

    def strip(ax, tab, arms, labels, title):
        for k, a in enumerate(arms):
            r = 100 * (tab["A"] - tab[a]) / tab["A"]
            x = np.full(len(r), k) + np.random.default_rng(k).uniform(-0.18, 0.18, len(r))
            ax.scatter(x, r.clip(lower=-150), s=5, color=col[a], alpha=0.85, lw=0)
            ax.plot([k - 0.28, k + 0.28], [r.median()] * 2, color="black", lw=1)
        ax.axhline(0, color="grey", lw=0.6, ls=":")
        ax.set(xticks=range(len(arms)), title=title, ylim=(-155, 95))
        ax.set_xticklabels(labels, rotation=35, ha="right")
    strip(axs[0], s1, ["B", "C", "C-obs", "C-oracle"], ["B", "C (pred.)", "C-obs", "C-oracle"], "(a) Study 1: severe")
    axs[0].set_ylabel("saving vs. A (% of A's cost)")
    strip(axs[1], sv, ["B", "C", "C-obs", "C-ver100", "C-ver500"], ["B", "C (pred.)", "C-obs", "C-ver100", "C-ver500"], "(b) Study 2: severe")
    pols = ["A", "B", "C", "R-obs", "R-ver"]
    best, bestc = M.min(axis=1), C.min(axis=1)
    for k, p in enumerate(pols):
        for ax, data in [(axs[2], 100 * (M[p] / best - 1)), (axs[3], 100 * (C[p] / bestc - 1))]:
            ax.boxplot([data], positions=[k], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col[p], alpha=0.75, lw=0.5), medianprops=dict(color="black", lw=0.8))
    for ax, t in [(axs[2], "(c) Study 2: expected cost"), (axs[3], "(d) Study 2: CVaR$_{95}$")]:
        ax.set(xticks=range(5), title=t, ylabel="% above best policy")
        ax.set_xticklabels(pols, rotation=35, ha="right")
    for f in ("pdf", "png"):
        fig.savefig(FIGURES / f"fig_robust.{f}", bbox_inches="tight", pad_inches=0.02, dpi=220)

if __name__ == "__main__":
    main()
