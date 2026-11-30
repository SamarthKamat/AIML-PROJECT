"""Pre-registered study 3: real-network validation on SupplyGraph (documentation/robustness/PREREGISTRATION_REAL.md).

H9  hidden (shared-plant, non-catalogue) links recovered from training-period production co-movement.
H10 neighbour shortfall signal over the full real graph improves 7-day shortfall prediction beyond own history,
    more than degree-preserving rewired graphs.
H11 observed + predicted links recover at least half of the hidden-link early-warning value.

Writes experiments/real_validation/summary.json. Run: python -m ml.experiments.real_validation
"""
from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.common.config import EXPERIMENTS, PROC, RAW

OUT = EXPERIMENTS / "real_validation"
T = "service_shortfall_7d"
RNG_SEED = 3003
N_BOOT, N_REWIRE = 1000, 200


def platt(p_cal, y_cal, p_te):
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p_cal).reshape(-1, 1), y_cal)
    return m.predict_proba(lg(p_te).reshape(-1, 1))[:, 1]


def load():
    df = pd.read_csv(PROC / "supplygraph_nodes_daily.csv", parse_dates=["date"])
    ed = pd.read_csv(PROC / "supplygraph_edges.csv")
    ed["a"], ed["b"] = ed[["src", "dst"]].min(axis=1), ed[["src", "dst"]].max(axis=1)
    obs = set(map(tuple, ed[ed.relation.isin(["same_group", "same_subgroup"])][["a", "b"]].values))
    hidden = set(map(tuple, ed[ed.relation == "same_plant"][["a", "b"]].values)) - obs
    n = int(df.node_index.max()) + 1
    base = RAW / "supplygraph" / "Raw Dataset" / "Homogenoeus"
    nodes = pd.read_csv(base / "Nodes" / "NodesIndex.csv").drop_duplicates("Node").reset_index(drop=True)
    raw = {}
    for k, f in [("production", "Production .csv"), ("factory_issue", "Factory Issue.csv")]:
        s = pd.read_csv(base / "Temporal Data" / "Unit" / f, index_col=0, parse_dates=True)
        raw[k] = s.loc[:, ~s.columns.str.endswith(".1")].reindex(columns=nodes.Node).fillna(0.0).clip(lower=0)
    return df, obs, hidden, n, raw


def split(df):
    dates = np.sort(df.date.unique())
    d1, d2 = dates[int(0.6 * len(dates))], dates[int(0.8 * len(dates))]
    emb = np.timedelta64(7, "D")
    return df.date < d1 - emb, (df.date >= d1) & (df.date < d2 - emb), df.date >= d2


# ------------------------------------------------------------------------------------------------ H9
def h9(df, obs, hidden, n, raw, rng):
    tr_mask, _, _ = split(df)
    tr_end = df[tr_mask].date.max()
    cand = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in obs]
    y = np.array([p in hidden for p in cand], int)

    def corr_score(s):
        s = s[s.index <= tr_end].values
        c = spearmanr(s).statistic
        c = np.nan_to_num(c, nan=0.0)
        return np.array([c[i, j] for i, j in cand])

    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(obs)
    aa = {(u, v): p for u, v, p in nx.adamic_adar_index(G, cand)}
    scores = {"production_corr": corr_score(raw["production"]), "factory_issue_corr": corr_score(raw["factory_issue"]),
              "adamic_adar_observed": np.array([aa[p] for p in cand])}
    res = {}
    for k, s in scores.items():
        order = np.argsort(-s)
        res[k] = dict(roc_auc=round(float(roc_auc_score(y, s)), 3), precision_at_50=round(float(y[order[:50]].mean()), 3),
                      precision_at_224=round(float(y[order[:224]].mean()), 3))
    # node bootstrap CI for the primary score
    prim = scores["production_corr"]
    ci = []
    ci_i, ci_j = np.array([p[0] for p in cand]), np.array([p[1] for p in cand])
    for _ in range(N_BOOT):
        nb = rng.choice(n, n, replace=True)
        w = np.bincount(nb, minlength=n)
        wt = w[ci_i] * w[ci_j]
        if y[wt > 0].min() == y[wt > 0].max():
            continue
        ci.append(roc_auc_score(y, prim, sample_weight=wt))
    lo, hi = np.percentile(ci, [2.5, 97.5])
    res["production_corr"]["ci95"] = [round(float(lo), 3), round(float(hi), 3)]
    auc = res["production_corr"]["roc_auc"]
    out = dict(n_candidates=len(cand), n_hidden=int(y.sum()), base_rate=round(float(y.mean()), 3), scores=res,
               passed=bool(auc >= 0.65 and lo > 0.5))
    top = [cand[i] for i in np.argsort(-prim)[:224]]
    return out, set(top)


# ------------------------------------------------------------------------------------------------ H10/H11
FEATS = None


def add_lags(df):
    d = df.copy()
    lag = d[["date", "node_index", T, "fill_rate_7d"]].copy()
    lag["date"] = lag["date"] + pd.Timedelta(days=7)
    lag = lag.rename(columns={T: "own_short_lag7"})[["date", "node_index", "own_short_lag7"]]
    return d.merge(lag, on=["date", "node_index"], how="left")


def neighbour_feats(d, edges, n):
    nb = [[] for _ in range(n)]
    for a, b in edges:
        nb[a].append(b)
        nb[b].append(a)
    piv_s = d.pivot(index="date", columns="node_index", values="own_short_lag7").reindex(columns=range(n))
    piv_f = d.pivot(index="date", columns="node_index", values="fill_rate_7d").reindex(columns=range(n))
    ms, mf = {}, {}
    for i in range(n):
        ms[i] = piv_s[nb[i]].mean(axis=1) if nb[i] else pd.Series(np.nan, index=piv_s.index)
        mf[i] = piv_f[nb[i]].mean(axis=1) if nb[i] else pd.Series(np.nan, index=piv_f.index)
    S = pd.DataFrame(ms).stack(future_stack=True).rename("nb_short_lag7")
    F = pd.DataFrame(mf).stack(future_stack=True).rename("nb_fill_7d")
    nbf = pd.concat([S, F], axis=1).reset_index().rename(columns={"level_1": "node_index"})
    return d[["date", "node_index"]].merge(nbf, on=["date", "node_index"], how="left")[["nb_short_lag7", "nb_fill_7d"]].values


def fit_eval(X, y, masks):
    tr, va, te = masks
    med = np.nanmedian(X[tr], axis=0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    m = LogisticRegression(max_iter=3000).fit(Z[tr], y[tr])
    return platt(m.predict_proba(Z[va])[:, 1], y[va], m.predict_proba(Z[te])[:, 1])


def h10_h11(df, obs, hidden, predicted, n, rng):
    d = add_lags(df).sort_values(["date", "node_index"]).reset_index(drop=True)
    feats = [c for c in d.columns if c.endswith("d") and ("_sum_" in c or "fill_rate" in c or "prod_to" in c)] + ["dow"]
    feats = [c for c in feats if not c.startswith("future")] + ["own_short_lag7"]
    masks = split(d)
    y = d[T].values
    yte = y[masks[2]]
    Xb = d[feats].values.astype(float)
    p_base = fit_eval(Xb, y, masks)
    base_auc = average_precision_score(yte, p_base)
    full = obs | hidden

    def gain(edges):
        p = fit_eval(np.hstack([Xb, neighbour_feats(d, edges, n)]), y, masks)
        return average_precision_score(yte, p) - base_auc, p

    g_full, p_full = gain(full)
    g_obs, _ = gain(obs)
    g_pred, _ = gain(obs | predicted)
    # moving-block bootstrap over test dates
    te_dates = d[masks[2]].date.values
    ud = np.sort(np.unique(te_dates))
    blocks = [ud[i:i + 7] for i in range(0, len(ud), 7)]
    idx_by_date = {dt: np.where(te_dates == dt)[0] for dt in ud}
    bs = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(blocks), len(blocks))
        ii = np.concatenate([idx_by_date[dt] for b in pick for dt in blocks[b]])
        if yte[ii].min() == yte[ii].max():
            continue
        bs.append(average_precision_score(yte[ii], p_full[ii]) - average_precision_score(yte[ii], p_base[ii]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # degree-preserving rewiring of the full graph
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(full)
    rw = []
    for k in range(N_REWIRE):
        H = G.copy()
        nx.double_edge_swap(H, nswap=5 * H.number_of_edges(), max_tries=10 ** 6, seed=RNG_SEED + k)
        rw.append(gain({tuple(sorted(e)) for e in H.edges()})[0])
    rw = np.array(rw)
    p_perm = float((1 + (rw >= g_full).sum()) / (1 + len(rw)))
    h10 = dict(base_pr_auc=round(float(base_auc), 4), full_pr_auc=round(float(base_auc + g_full), 4), gain=round(float(g_full), 4),
               ci95=[round(float(lo), 4), round(float(hi), 4)], rewired_gain_median=round(float(np.median(rw)), 4),
               rewired_gain_p95=round(float(np.percentile(rw, 95)), 4), permutation_p=round(p_perm, 3),
               passed=bool(g_full > 0 and lo > 0 and g_full > np.percentile(rw, 95)), test_rows=int(masks[2].sum()),
               test_prevalence=round(float(yte.mean()), 3))
    h11 = dict(gain_observed=round(float(g_obs), 4), gain_observed_plus_predicted=round(float(g_pred), 4), gain_full=round(float(g_full), 4),
               share_of_gap_recovered=round(float((g_pred - g_obs) / (g_full - g_obs)), 3) if g_full != g_obs else None,
               predicted_links_true=int(len(predicted & hidden)), predicted_links=len(predicted),
               passed=bool(g_full > g_obs and (g_pred - g_obs) >= 0.5 * (g_full - g_obs)))
    return h10, h11


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    df, obs, hidden, n, raw = load()
    r9, predicted = h9(df, obs, hidden, n, raw, rng)
    r10, r11 = h10_h11(df, obs, hidden, predicted, n, rng)
    out = dict(data="real (SupplyGraph, FMCG)", n_products=n, observed_pairs=len(obs), hidden_pairs=len(hidden), H9=r9, H10=r10, H11=r11)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
