"""Mechanism-oriented analyses K01-K06 on the plasma latent variables (complexes.py).

K01 bootstrap CIs for centrality changes of DGC nodes (STRING-constrained network, high vs low sarcopenia / NT-proBNP)
K02 formal tissue->plasma bridge: module selected on the 15 paired hearts only, tested in the remaining HF patients;
    null obtained by permuting the tissue score within the 15 and repeating selection + test
K03 bootstrap mediation NT-proBNP -> {uPAR/TGF-b1 dissociation, BM-ligand and ECM factors} -> muscle, with reverse models
K04 graph von Neumann entropy and quantum Jensen-Shannon divergence of the DGC neighbourhood (pre-declared primary: QJSD,
    sarcopenia split; NT-proBNP split as secondary)
K05 Bayesian non-negative tissue weights for plasma DGC fragments (PyMC, half-normal priors), patient-level leakage
    signals versus muscle phenotypes
K06 gradient boosting + SHAP interaction values for handgrip (reported only if cross-validated R2 > 0)
"""
import networkx as nx
import statsmodels.api as sm
import torch
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from complexes import COVS, DGC_PLASMA, TISSUE, _string_neighbourhood, complex_factors, plasma
from gpu import DEVICE, T

LEAK_CARDIAC = ["TNNI3", "TNNT2", "MYL3", "MYL4"]
PLAUR_CX = "CORUM:IGF2R-PLAUR-PLAU complex"
TGFB_CX = "CORUM:IGF2R-PLG-PLAU-PLAUR-LTGFbeta1 complex"


def latent_table():
    """Per-patient latent variables: complex factors, dissociation indices and equal-variance tissue release signals."""
    E, Z, meta = plasma()
    cdf, F, loads = complex_factors()
    L = pd.DataFrame(index=Z.columns)
    L["F_BM_ligands"] = F["CUSTOM:BM_ligands"]
    L["F_Fibrosis_ECM"] = F["CUSTOM:Fibrosis_ECM"]
    L["eps_PLAUR"] = Z.loc["PLAUR"] - loads[PLAUR_CX]["PLAUR"] * F[PLAUR_CX]
    L["eps_TGFB1"] = Z.loc["TGFB1"] - loads[TGFB_CX]["TGFB1"] * F[TGFB_CX]
    tissue = dict(TISSUE, cardiac=LEAK_CARDIAC)
    for t, genes in tissue.items():
        g = [x for x in genes if x in Z.index and x not in DGC_PLASMA]
        s = Z.loc[g].mean(axis=0)
        L[f"T_{t}"] = (s - s.mean()) / s.std()
    return L, meta


def _adj_ols(y, x, covs):
    d = pd.concat([y.rename("y"), x.rename("x"), covs], axis=1).dropna()
    f = sm.OLS(stats.zscore(d.y), sm.add_constant(pd.DataFrame({"x": stats.zscore(d.x)}, index=d.index).join(d[covs.columns]))).fit(cov_type="HC3")
    return f.params["x"], f.pvalues["x"], f.tvalues["x"], len(d)


# ----------------------------------------------------------------------------- K01
def _centrality(Zsub, nodes, edges, seeds):
    R = np.corrcoef(Zsub)
    G = nx.Graph()
    for a, b in zip(edges.a, edges.b):
        w = abs(R[nodes.index(a), nodes.index(b)])
        G.add_edge(a, b, weight=w, distance=1 - w + 1e-6)
    bt = nx.betweenness_centrality(G, weight="distance")
    return np.array([[G.degree(s, weight="weight"), bt.get(s, 0.0)] for s in seeds])


def k01_centrality_ci(n_boot=2000):
    E, Z, meta = plasma()
    hf = meta.index[meta.is_HF == 1]
    seeds = [g for g in DGC_PLASMA if g in Z.index]
    nodes, edges = _string_neighbourhood(seeds, set(Z.index))
    rows = []
    for split in ["sarcopenia", "NTproBNP_log"]:
        v = meta.loc[hf, split].dropna()
        hi, lo = v.index[v > v.median()], v.index[v <= v.median()]
        obs = _centrality(Z.loc[nodes, hi].values, nodes, edges, seeds) - _centrality(Z.loc[nodes, lo].values, nodes, edges, seeds)
        bs = np.empty((n_boot,) + obs.shape)
        for b in tqdm(range(n_boot), desc=f"K01 {split} bootstrap"):
            h = RNG.choice(hi, len(hi)); l_ = RNG.choice(lo, len(lo))
            bs[b] = _centrality(Z.loc[nodes, h].values, nodes, edges, seeds) - _centrality(Z.loc[nodes, l_].values, nodes, edges, seeds)
        for i, s in enumerate(seeds):
            for j, m in enumerate(["strength", "betweenness"]):
                lo_ci, hi_ci = np.nanpercentile(bs[:, i, j], [2.5, 97.5])
                rows.append({"split": split, "node": s, "metric": m, "delta_high_minus_low": obs[i, j], "ci_low": lo_ci, "ci_high": hi_ci,
                             "excludes_0": bool(lo_ci > 0 or hi_ci < 0)})
    df = pd.DataFrame(rows)
    save(df, "K01_centrality_bootstrap", index=False)
    ex = df[df.excludes_0]
    return result("K01", f"Centrality change of DGC nodes (high minus low), {n_boot} stratified bootstraps",
                  f"{len(ex)}/{len(df)} node-metric changes with 95% CI excluding 0: "
                  + "; ".join(f"{r.split}/{r.node}/{r.metric} {r.delta_high_minus_low:+.2f} [{r.ci_low:+.2f},{r.ci_high:+.2f}]" for r in ex.itertuples()),
                  np.nan, "HF strata")


# ----------------------------------------------------------------------------- K02
def k02_bridge(n_perm=10000):
    from plasma_net import olink_wgcna
    X, hmeta = heart()
    E, Z, meta = plasma()
    me = olink_wgcna()["ME"]
    lab = [p for p in X.columns if p.startswith("LVAD") and p in me.index]
    unl = [p for p in meta.index if meta.loc[p, "is_HF"] == 1 and p not in lab]
    tissue = set_score(X, DGC)[lab]
    covs = meta.loc[unl, COVS]
    rows = []
    for trait in ["NTproBNP_log", "handgrip"]:
        t_by_me = {m: _adj_ols(meta.loc[unl, trait], me.loc[unl, m], covs)[2] for m in me.columns}
        M = me.loc[lab].values
        Mc = (M - M.mean(0)) / M.std(0)

        def pick(y):
            yc = (y - y.mean()) / y.std()
            return me.columns[int(np.argmax(np.abs(Mc.T @ yc)))]

        sel = pick(tissue.values)
        obs = abs(t_by_me[sel])
        null = np.array([abs(t_by_me[pick(RNG.permutation(tissue.values))]) for _ in tqdm(range(n_perm), desc=f"K02 {trait}")])
        p = (np.sum(null >= obs) + 1) / (n_perm + 1)
        b, pp, tt, n = _adj_ols(meta.loc[unl, trait], me.loc[unl, sel], covs)
        rows.append({"trait": trait, "selected_module": sel, "rho_in_15": stats.spearmanr(me.loc[lab, sel], tissue)[0],
                     "beta_in_unlabelled": b, "p_naive": pp, "p_bridge_perm": p, "n_test": n})
    df = pd.DataFrame(rows)
    save(df, "K02_bridge_formal", index=False)
    return result("K02", "Formal tissue->plasma bridge (selection on 15 paired hearts, test in independent HF patients, permutation of the selection)",
                  "; ".join(f"{r.trait}: tissue DGC score selects {r.selected_module} (rho={r.rho_in_15:+.2f}); in n={r.n_test} b={r.beta_in_unlabelled:+.2f}, "
                            f"bridge p={r.p_bridge_perm:.3g} (naive p={r.p_naive:.2g})" for r in df.itertuples()),
                  float(df.p_bridge_perm.min()), "15 + 51")


# ----------------------------------------------------------------------------- K03
def _boot_med(x, m, y, C, n_boot=10000):
    n = len(x)
    XA = np.column_stack([np.ones(n), x, C])
    XB = np.column_stack([np.ones(n), x, C, m])
    idx = torch.as_tensor(np.vstack([np.arange(n)] + [RNG.choice(n, n) for _ in range(n_boot)]), device=DEVICE)

    def ols(Xm, yv):
        Xb, yb = T(Xm)[idx], T(yv)[idx].unsqueeze(2)
        XtX = (Xb.transpose(1, 2) @ Xb).cpu() + 1e-6 * torch.eye(Xm.shape[1])
        return torch.linalg.solve(XtX, (Xb.transpose(1, 2) @ yb).cpu()).squeeze(2).numpy()

    a = ols(XA, m)[:, 1]
    bb = ols(XB, y)
    ind = a * bb[:, -1]
    tot = ols(XA, y)[:, 1]
    ci = np.percentile(ind[1:], [2.5, 97.5])
    p = max(2 * min(np.mean(ind[1:] <= 0), np.mean(ind[1:] >= 0)), 1 / n_boot)
    return {"a": a[0], "b": bb[0, -1], "direct": bb[0, 1], "total": tot[0], "indirect": ind[0], "ci_low": ci[0], "ci_high": ci[1],
            "p_boot": p, "prop_mediated": ind[0] / tot[0] if tot[0] != 0 else np.nan}


def k03_mediation():
    L, meta = latent_table()
    hf = meta.index[meta.is_HF == 1]
    rows = []
    for M in ["eps_PLAUR", "eps_TGFB1", "F_BM_ligands", "F_Fibrosis_ECM"]:
        for Y in ["handgrip", "sarcopenia"]:
            for direction in ["forward", "reverse"]:
                xv, yv = ("NTproBNP_log", Y) if direction == "forward" else (Y, "NTproBNP_log")
                d = pd.concat([meta.loc[hf, [xv]].rename(columns={xv: "x"}) if xv in meta else None,
                               meta.loc[hf, [yv]].rename(columns={yv: "y"}), L.loc[hf, [M]].rename(columns={M: "m"}),
                               meta.loc[hf, COVS]], axis=1).dropna()
                std = lambda s: (s - s.mean()) / s.std()
                r = _boot_med(std(d.x).values, std(d.m).values, std(d.y).values, d[COVS].values)
                r.update({"mediator": M, "outcome": Y, "direction": direction, "model": f"{xv} -> {M} -> {yv}", "n": len(d)})
                rows.append(r)
    df = pd.DataFrame(rows)
    df["fdr"] = df.groupby("direction").p_boot.transform(bh)
    save(df, "K03_mediation", index=False)
    fw = df[df.direction == "forward"].sort_values("p_boot")
    return result("K03", "Bootstrap mediation within HF (10,000 GPU resamples; age, BMI, eGFR adjusted; forward and reverse)",
                  "; ".join(f"{r.model}: IE={r.indirect:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}] q={r.fdr:.2g}, prop={r.prop_mediated:.2f}" for r in fw.head(4).itertuples())
                  + " | reverse best: " + "; ".join(f"{r.model}: IE={r.indirect:+.3f} q={r.fdr:.2g}" for r in df[df.direction == 'reverse'].sort_values('p_boot').head(2).itertuples()),
                  float(fw.p_boot.min()), "HF")


# ----------------------------------------------------------------------------- K04
def _vn_entropy(rho):
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-12]
    return float(-(ev * np.log2(ev)).sum())


def _density(Zsub, nodes, edges):
    R = np.corrcoef(Zsub)
    W = np.zeros((len(nodes), len(nodes)))
    for a, b in zip(edges.a, edges.b):
        i, j = nodes.index(a), nodes.index(b)
        W[i, j] = W[j, i] = abs(R[i, j])
    Lp = np.diag(W.sum(1)) - W
    return Lp / np.trace(Lp)


def k04_graph_entropy(n_perm=10000):
    E, Z, meta = plasma()
    hf = meta.index[meta.is_HF == 1]
    seeds = [g for g in DGC_PLASMA if g in Z.index]
    nodes, edges = _string_neighbourhood(seeds, set(Z.index))
    rows = []
    for split in ["sarcopenia", "NTproBNP_log"]:
        v = meta.loc[hf, split].dropna()
        pts = list(v.index)
        lab = (v > v.median()).values
        Zs = Z.loc[nodes, pts].values

        def stats_(l):
            r1, r0 = _density(Zs[:, l], nodes, edges), _density(Zs[:, ~l], nodes, edges)
            s1, s0 = _vn_entropy(r1), _vn_entropy(r0)
            return s1 - s0, _vn_entropy((r1 + r0) / 2) - (s1 + s0) / 2

        obs = stats_(lab)
        null = np.array([stats_(RNG.permutation(lab)) for _ in tqdm(range(n_perm), desc=f"K04 {split}")])
        rows.append({"split": split, "dS_high_minus_low": obs[0], "p_dS": (np.sum(np.abs(null[:, 0]) >= abs(obs[0])) + 1) / (n_perm + 1),
                     "QJSD": obs[1], "p_QJSD": (np.sum(null[:, 1] >= obs[1]) + 1) / (n_perm + 1), "role": "primary" if split == "sarcopenia" else "secondary"})
    df = pd.DataFrame(rows)
    save(df, "K04_graph_entropy", index=False)
    return result("K04", "Graph von Neumann entropy / quantum JSD of the STRING DGC neighbourhood (10,000 label permutations)",
                  "; ".join(f"{r.split} ({r.role}): QJSD={r.QJSD:.4f} p={r.p_QJSD:.3g}; dS={r.dS_high_minus_low:+.3f} bits p={r.p_dS:.3g}" for r in df.itertuples()),
                  float(df[df.role == 'primary'].p_QJSD.iloc[0]), "HF strata")


# ----------------------------------------------------------------------------- K05
def k05_bayes_tissue():
    import pymc as pm
    L, meta = latent_table()
    E, Z, _ = plasma()
    hf = meta.index[meta.is_HF == 1]
    tcols = [c for c in L.columns if c.startswith("T_")]
    A = L.loc[hf, tcols].values
    rows = []
    for d in DGC_PLASMA:
        y = Z.loc[d, hf].values
        with pm.Model():
            beta = pm.HalfNormal("beta", sigma=1.0, shape=len(tcols))
            a = pm.Normal("a", 0, 2)
            sigma = pm.HalfNormal("sigma", 1.0)
            pm.Normal("y", a + pm.math.dot(A, beta), sigma, observed=y)
            tr = pm.sample(2000, tune=1500, chains=4, target_accept=0.95, progressbar=False, random_seed=42)
        post = tr.posterior["beta"].values.reshape(-1, len(tcols))
        share = post / post.sum(1, keepdims=True)
        rhat = float(pm.stats.rhat(tr).beta.max()) if hasattr(pm, "stats") else np.nan
        for j, t in enumerate(tcols):
            rows.append({"fragment": d, "tissue": t[2:], "beta_mean": post[:, j].mean(), "beta_cri_low": np.percentile(post[:, j], 2.5),
                         "beta_cri_high": np.percentile(post[:, j], 97.5), "share_mean": share[:, j].mean(),
                         "share_cri_low": np.percentile(share[:, j], 2.5), "share_cri_high": np.percentile(share[:, j], 97.5), "rhat_max": rhat})
    df = pd.DataFrame(rows)
    save(df, "K05_bayes_tissue_weights", index=False)
    # patient-level leakage signals versus muscle phenotypes (within HF)
    ph = []
    for t in ["T_skeletal_muscle", "T_cardiac"]:
        for y in ["sarcopenia", "handgrip", "psoas_density", "NTproBNP_log"]:
            b, p, _, n = _adj_ols(meta.loc[hf, y], L.loc[hf, t], meta.loc[hf, COVS])
            ph.append({"signal": t, "trait": y, "beta": b, "p": p, "n": n})
    ph = pd.DataFrame(ph)
    ph["fdr"] = bh(ph.p)
    save(ph, "K05_leakage_signal_vs_phenotype", index=False)
    top = df[df.share_mean > 0.15].sort_values(["fragment", "share_mean"], ascending=[True, False])
    return result("K05", "Bayesian non-negative tissue weights (PyMC NUTS, 4 chains) and leakage signals vs phenotypes",
                  "posterior shares (95% CrI): " + "; ".join(f"{r.fragment}/{r.tissue} {r.share_mean:.2f} [{r.share_cri_low:.2f},{r.share_cri_high:.2f}]" for r in top.itertuples())
                  + f"; max R-hat={df.rhat_max.max():.3f}; leakage signals vs phenotype FDR<0.05: "
                  + (", ".join(f"{r.signal}~{r.trait} b={r.beta:+.2f} q={r.fdr:.2g}" for r in ph[ph.fdr < 0.05].itertuples()) or "none"),
                  np.nan, "70 HF")


# ----------------------------------------------------------------------------- K06
def k06_shap(n_rep=20, n_perm=200):
    import shap
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import KFold, cross_val_predict
    L, meta = latent_table()
    hf = meta.index[meta.is_HF == 1]
    feats = ["F_BM_ligands", "F_Fibrosis_ECM", "eps_PLAUR", "eps_TGFB1", "T_skeletal_muscle", "T_cardiac"] + COVS
    d = pd.concat([L.loc[hf], meta.loc[hf, COVS + ["handgrip"]]], axis=1)[feats + ["handgrip"]].dropna()
    Xf, y = d[feats].values, d.handgrip.values
    model = lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)

    def cv_r2(yv, seed):
        pred = cross_val_predict(model(), Xf, yv, cv=KFold(5, shuffle=True, random_state=seed))
        return 1 - ((yv - pred) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()

    r2 = np.mean([cv_r2(y, s) for s in tqdm(range(n_rep), desc="K06 CV")])
    null = np.array([cv_r2(RNG.permutation(y), i) for i in tqdm(range(n_perm), desc="K06 permutations")])
    p = (np.sum(null >= r2) + 1) / (n_perm + 1)
    note = ""
    if r2 > 0:
        m = model().fit(Xf, y)
        inter = shap.TreeExplainer(m).shap_interaction_values(Xf)
        Im = np.abs(inter).mean(0)
        np.fill_diagonal(Im, 0)
        pairs = sorted(((Im[i, j], feats[i], feats[j]) for i in range(len(feats)) for j in range(i + 1, len(feats))), reverse=True)[:5]
        save(pd.DataFrame(Im, index=feats, columns=feats), "K06_shap_interactions")
        note = "; top interactions: " + ", ".join(f"{a}x{b} {v:.3f}" for v, a, b in pairs)
    else:
        note = "; SHAP not interpreted (model does not predict better than the mean)"
    return result("K06", "Gradient boosting on latent variables for handgrip, SHAP interactions (gated on CV R2 > 0)",
                  f"repeated 5-fold CV R2={r2:.3f} (perm p={p:.3g}, n={len(d)})" + note, p, "HF")


ALL = [k01_centrality_ci, k02_bridge, k03_mediation, k04_graph_entropy, k05_bayes_tissue, k06_shap]
