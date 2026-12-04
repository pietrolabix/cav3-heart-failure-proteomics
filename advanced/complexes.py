"""Latent complex and tissue-of-origin variables from plasma Olink data (C01-C04).

Plasma measures co-release/turnover, not assembly: complexes are treated as co-released protein groups, and assembly
questions are only asked in the myocardial MS data (validation, C04c).

C01 complex latent factors: CORUM (via OmniPath), ComplexPortal and curated DGC-related sets mapped to Olink; one-factor model
    on z-scored NPX; coherence (mean pairwise r) tested against 10,000 random protein sets matched on NPX mean and variance (GPU)
C02 subunit dissociation indices: residuals from the complex factor; associations with NT-proBNP, sarcopenia, handgrip and
    psoas density within HF (age, BMI, eGFR adjusted, HC3 robust SE) and a heteroskedasticity check against the factor level
C03 tissue-of-origin decomposition: equal-variance tissue release signals (cardiac, skeletal muscle, liver, adipose, kidney,
    endothelium, myeloid) and NNLS of each DGC fragment on them, with bootstrap CIs
C04 differential coherence and STRING-constrained centrality within HF (high vs low NT-proBNP, sarcopenia) with label
    permutations, plus validation of plasma complex factors and dissociation indices against myocardial MS (n=15)
"""
import gzip
from functools import lru_cache
import os

import networkx as nx
import statsmodels.api as sm
import torch
from scipy.optimize import nnls
from sklearn.decomposition import FactorAnalysis
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from fixes import _plasma_table
from gpu import DEVICE, T, corr_rows

EXT = os.path.join(ROOT, "external")
TRAITS = ["NTproBNP_log", "sarcopenia", "handgrip", "psoas_density"]
COVS = ["age2", "BMI2", "eGFR"]
N_NULL = 10_000

# Tissue-enriched plasma-leakage markers (Olink-measured); curated from muscle/heart/liver/adipose biology.
TISSUE = {
    "cardiac": ["NPPB", "NPPA", "TNNI3", "TNNT2", "MYL3", "MYL4", "MYBPC3", "NPPC"],
    "skeletal_muscle": ["MYH1", "MYH4", "MYL1", "CA3", "MYOM2", "MYOM1", "TNNT1", "TNNT3", "ACTN3", "MYLPF", "CKM"],
    "liver": ["APOF", "SERPINC1", "F9", "ASGR1", "CPB2", "HPX", "AHSG", "FGA", "APOA2", "CYP2E1"],
    "adipose": ["ADIPOQ", "LEP", "FABP4", "PLIN1", "CIDEA", "LPL"],
    "kidney": ["UMOD", "PODXL", "SLC34A1", "CDH16", "NPHS1", "NPHS2"],
    "endothelium": ["PECAM1", "CDH5", "VWF", "TEK", "ESAM", "EMCN"],
    "myeloid": ["CD14", "CD163", "LYZ", "S100A8", "S100A9", "CSF1R"],
}
DGC_PLASMA = ["DMD", "DAG1", "SGCG", "DTNB", "NOS1"]


# ----------------------------------------------------------------------------- inputs
@lru_cache()
def plasma():
    E, meta = _plasma_table()
    Z = E.sub(E.mean(axis=1), axis=0).div(E.std(axis=1, ddof=1), axis=0)  # z-scored NPX, assays x samples
    return E, Z, meta


@lru_cache()
def uniprot_to_gene():
    o = pd.read_csv(os.path.join(os.path.expanduser("~"), "exerkines", "pre_quant.csv"), sep=";", usecols=["UniProt", "Assay"]).drop_duplicates()
    m = {}
    for u, a in zip(o.UniProt.astype(str), o.Assay.astype(str)):
        for x in u.split("_"):
            m[x.strip()] = a
    return m


@lru_cache()
def complex_sets(min_members=3):
    E, Z, meta = plasma()
    assays = set(Z.index)
    sets = {}
    src = {}
    p = os.path.join(EXT, "complexes", "omnipath_CORUM.tsv")
    if os.path.exists(p):
        c = pd.read_csv(p, sep="\t")
        col = "components_genesymbols" if "components_genesymbols" in c.columns else None
        for _, r in c.iterrows():
            genes = str(r[col]).split("_") if col else [uniprot_to_gene().get(x) for x in str(r["components"]).split("_")]
            mem = sorted({g for g in genes if g in assays})
            if len(mem) >= min_members:
                k = f"CORUM:{str(r['name'])[:60]}"
                sets[k] = mem; src[k] = "CORUM"
    p = os.path.join(EXT, "complexes", "complexportal_9606.tsv")
    if os.path.exists(p):
        c = pd.read_csv(p, sep="\t")
        idcol = [x for x in c.columns if x.startswith("Identifiers (and stoichiometry)")][0]
        u2g = uniprot_to_gene()
        for _, r in c.iterrows():
            ids = [x.split("(")[0].split("-")[0] for x in str(r[idcol]).split("|")]
            mem = sorted({u2g.get(x) for x in ids if u2g.get(x) in assays})
            if len(mem) >= min_members:
                k = f"ComplexPortal:{str(r['Recommended name'])[:60]}"
                sets[k] = mem; src[k] = "ComplexPortal"
    for k, v in GENE_SETS.items():
        mem = sorted({g for g in v if g in assays})
        if len(mem) >= min_members:
            sets[f"CUSTOM:{k}"] = mem; src[f"CUSTOM:{k}"] = "custom"
    # collapse complexes with identical Olink member sets
    seen, uniq = {}, {}
    for k, v in sets.items():
        key = tuple(v)
        if key in seen:
            continue
        seen[key] = k
        uniq[k] = v
    return uniq, src


# ----------------------------------------------------------------------------- C01
@lru_cache()
def complex_factors():
    E, Z, meta = plasma()
    sets, src = complex_sets()
    genes = list(Z.index)
    gi = {g: i for i, g in enumerate(genes)}
    R = corr_rows(Z.values)  # assays x assays on GPU
    mu, var = E.mean(axis=1), E.var(axis=1)
    bins = (pd.qcut(mu.rank(method="first"), 5, labels=False) * 5 + pd.qcut(var.rank(method="first"), 5, labels=False)).values
    pool = {b: np.where(bins == b)[0] for b in np.unique(bins)}
    rows, scores, loads = [], {}, {}
    for name, mem in tqdm(sets.items(), desc=f"C01 complexes ({len(sets)}) vs {N_NULL:,} matched random sets"):
        idx = np.array([gi[g] for g in mem])
        k = len(idx)
        sub = R[torch.as_tensor(idx, device=DEVICE)][:, torch.as_tensor(idx, device=DEVICE)]
        obs = ((sub.sum() - k) / (k * (k - 1))).item()
        rnd = np.stack([RNG.choice(pool[bins[i]], N_NULL) for i in idx], axis=1)  # matched draw per member
        rt = torch.as_tensor(rnd, device=DEVICE)
        S = R[rt.unsqueeze(2), rt.unsqueeze(1)]
        null = ((S.sum((1, 2)) - k) / (k * (k - 1))).cpu().numpy()
        p = (np.sum(null >= obs) + 1) / (N_NULL + 1)
        fa = FactorAnalysis(n_components=1, random_state=0).fit(Z.loc[mem].T.values)
        lam = fa.components_[0]
        F = fa.transform(Z.loc[mem].T.values)[:, 0]
        if lam.sum() < 0:
            lam, F = -lam, -F
        scores[name] = F
        loads[name] = pd.Series(lam, index=mem)
        rows.append({"complex": name, "source": src[name], "n_olink": k, "members": ",".join(mem), "mean_r": obs,
                     "null_mean": null.mean(), "p_coherence": p, "var_explained": float((lam ** 2).sum() / k),
                     "has_DGC": any(g in DGC_PLASMA for g in mem)})
    df = pd.DataFrame(rows)
    df["fdr"] = bh(df.p_coherence)
    Fdf = pd.DataFrame(scores, index=Z.columns)
    return df.sort_values("p_coherence"), Fdf, loads


def c01_complex_factors():
    df, F, loads = complex_factors()
    E, Z, meta = plasma()
    save(df, "C01_complex_coherence", index=False)
    save(F, "C01_complex_factor_scores")
    hf = meta.index[meta.is_HF == 1]
    coh = df[df.fdr < 0.05]
    assoc = []
    for name in tqdm(coh.complex, desc="C01 factor ~ clinical (HF)"):
        r, p = stats.pointbiserialr(meta.is_HF, F[name])
        row = {"complex": name, "r_HF_vs_ctrl": r, "p_HF_vs_ctrl": p}
        for t in TRAITS:
            d = pd.DataFrame({"F": F.loc[hf, name], "y": meta.loc[hf, t]}).join(meta.loc[hf, COVS]).dropna()
            f = sm.OLS(stats.zscore(d.y), sm.add_constant(pd.DataFrame({"F": stats.zscore(d.F)}, index=d.index).join(d[COVS]))).fit(cov_type="HC3")
            row[f"beta_{t}"], row[f"p_{t}"] = f.params["F"], f.pvalues["F"]
        assoc.append(row)
    a = pd.DataFrame(assoc)
    for c in [c for c in a.columns if c.startswith("p_")]:
        a["fdr_" + c[2:]] = bh(a[c])
    save(a, "C01_complex_factor_clinical", index=False)
    dgc = df[df.has_DGC]
    top = a.sort_values("p_NTproBNP_log").head(3)
    return result("C01", f"Complex latent factors from plasma ({len(df)} complexes mapped to Olink, {N_NULL:,} matched nulls each)",
                  f"{len(coh)} complexes coherent beyond matched random sets (FDR<0.05); DGC-containing: "
                  + "; ".join(f"{r.complex.split(':', 1)[1][:35]} [{r.members}] r={r.mean_r:.2f} (null {r.null_mean:.2f}, q={r.fdr:.2g})" for r in dgc.head(4).itertuples())
                  + "; top factor~NT-proBNP: " + "; ".join(f"{r.complex.split(':', 1)[1][:30]} b={r.beta_NTproBNP_log:+.2f} q={r.fdr_NTproBNP_log:.2g}" for r in top.itertuples()),
                  float(coh.p_coherence.min()) if len(coh) else np.nan, "86")


# ----------------------------------------------------------------------------- C02
def c02_dissociation():
    df, F, loads = complex_factors()
    E, Z, meta = plasma()
    hf = meta.index[meta.is_HF == 1]
    focus = df[(df.fdr < 0.05) | df.has_DGC].complex.tolist()
    rows = []
    for name in tqdm(focus, desc="C02 dissociation indices"):
        lam = loads[name]
        for g in lam.index:
            eps = Z.loc[g] - lam[g] * F[name]
            # heteroskedasticity: does residual variance grow with the factor level?
            bp = sm.OLS((eps[hf] - eps[hf].mean()) ** 2, sm.add_constant(F.loc[hf, name])).fit()
            for t in TRAITS:
                d = pd.DataFrame({"eps": eps[hf], "F": F.loc[hf, name], "y": meta.loc[hf, t]}).join(meta.loc[hf, COVS]).dropna()
                Xd = sm.add_constant(pd.DataFrame({"eps": stats.zscore(d.eps), "F": stats.zscore(d.F)}, index=d.index).join(d[COVS]))
                f = sm.OLS(stats.zscore(d.y), Xd).fit(cov_type="HC3")
                rows.append({"complex": name, "subunit": g, "is_DGC": g in DGC_PLASMA, "trait": t, "beta_eps": f.params["eps"],
                             "p_HC3": f.pvalues["eps"], "n": len(d), "hetero_slope": bp.params.iloc[1], "p_hetero": bp.pvalues.iloc[1]})
    r = pd.DataFrame(rows)
    r["fdr"] = r.groupby("trait").p_HC3.transform(bh)
    save(r, "C02_dissociation_indices", index=False)
    dg = r[r.is_DGC].sort_values("p_HC3")
    sig = r[r.fdr < 0.05]
    return result("C02", "Subunit dissociation indices (residual from complex factor), HC3 robust SE, within HF",
                  f"{len(sig)} subunit-trait associations FDR<0.05 out of {len(r)}; heteroskedastic residuals (p<0.05): "
                  f"{int((r.drop_duplicates(['complex', 'subunit']).p_hetero < 0.05).sum())}; DGC subunits best: "
                  + "; ".join(f"{x.subunit} in {x.complex.split(':', 1)[1][:25]} ~ {x.trait} b={x.beta_eps:+.2f} q={x.fdr:.2g}" for x in dg.head(4).itertuples()),
                  float(r.p_HC3.min()), "70 HF")


# ----------------------------------------------------------------------------- C03
def c03_tissue_origin(n_boot=5000):
    E, Z, meta = plasma()
    sig = {}
    used = {}
    for t, genes in TISSUE.items():
        g = [x for x in genes if x in Z.index and x not in DGC_PLASMA]
        if len(g) >= 2:
            s = Z.loc[g].mean(axis=0)
            sig[t] = (s - s.mean()) / s.std()  # equal-variance basis vectors
            used[t] = g
    S = pd.DataFrame(sig)
    save(pd.DataFrame({k: [",".join(v)] for k, v in used.items()}).T.rename(columns={0: "markers"}), "C03_tissue_markers")
    rows = []
    for pop, idx in [("all", Z.columns), ("HF", meta.index[meta.is_HF == 1])]:
        A = S.loc[idx].values
        A_pos = A - A.min(axis=0)  # shift to non-negative signals so NNLS weights are interpretable as contributions
        for d in DGC_PLASMA + ["CUSTOM_DGC_factor"]:
            if d == "CUSTOM_DGC_factor":
                y = complex_factors()[1].get("CUSTOM:DGC_core")
                if y is None:
                    continue
                y = y.loc[idx].values
            else:
                y = Z.loc[d, idx].values
            y = y - y.min()
            Ad = np.column_stack([A_pos, np.ones(len(y))])
            w, _ = nnls(Ad, y)
            boots = np.empty((n_boot, A.shape[1]))
            for b in range(n_boot):
                i = RNG.choice(len(y), len(y))
                boots[b] = nnls(Ad[i], y[i])[0][:-1]
            share = w[:-1] / w[:-1].sum() if w[:-1].sum() > 0 else w[:-1]
            for j, t in enumerate(S.columns):
                rows.append({"population": pop, "fragment": d, "tissue": t, "weight": w[j], "share": share[j],
                             "ci_low": np.percentile(boots[:, j], 2.5), "ci_high": np.percentile(boots[:, j], 97.5),
                             "frac_boot_nonzero": float(np.mean(boots[:, j] > 1e-9)),
                             "spearman": stats.spearmanr(S.loc[idx, t], Z.loc[d, idx] if d in Z.index else y)[0]})
    df = pd.DataFrame(rows)
    save(df, "C03_tissue_origin_nnls", index=False)
    h = df[(df.population == "HF") & (df.fragment.isin(DGC_PLASMA))]
    piv = h.pivot(index="fragment", columns="tissue", values="share").round(2)
    return result("C03", "Tissue-of-origin NNLS of plasma DGC fragments on equal-variance tissue release signals (bootstrap CIs)",
                  "HF shares: " + "; ".join(f"{f}: " + ", ".join(f"{t} {v:.2f}" for t, v in r.sort_values(ascending=False).head(3).items())
                                            for f, r in piv.iterrows()), np.nan, "86 / 70 HF")


# ----------------------------------------------------------------------------- C04
def _string_neighbourhood(seeds, assays, min_score=700):
    info = pd.read_csv(os.path.join(EXT, "string", "9606.protein.info.v12.0.txt.gz"), sep="\t")
    idmap = dict(zip(info.iloc[:, 0], info.iloc[:, 1]))
    links = pd.read_csv(os.path.join(EXT, "string", "9606.protein.physical.links.v12.0.txt.gz"), sep=" ")
    links = links[links.combined_score >= min_score]
    links["a"] = links.protein1.map(idmap); links["b"] = links.protein2.map(idmap)
    links = links[links.a.isin(assays) & links.b.isin(assays)]
    nb = set(seeds) | set(links[links.a.isin(seeds)].b) | set(links[links.b.isin(seeds)].a)
    edges = links[links.a.isin(nb) & links.b.isin(nb)][["a", "b", "combined_score"]].drop_duplicates()
    edges = edges[edges.a < edges.b]
    return sorted(nb), edges


def c04_coherence_centrality(n_perm=10000):
    E, Z, meta = plasma()
    hf = meta.index[meta.is_HF == 1]
    seeds = [g for g in DGC_PLASMA if g in Z.index]
    nodes, edges = _string_neighbourhood(seeds, set(Z.index))
    save(edges, "C04_string_edges_DGC_neighbourhood", index=False)
    res = []
    for split in ["NTproBNP_log", "sarcopenia"]:
        v = meta.loc[hf, split].dropna()
        hi = (v > v.median()).astype(int)
        pts = list(v.index)
        Zs = T(Z.loc[nodes, pts].values)
        ei = torch.as_tensor([[nodes.index(a), nodes.index(b)] for a, b in zip(edges.a, edges.b)], device=DEVICE)
        dgc_mask = torch.as_tensor([(a in seeds) or (b in seeds) for a, b in zip(edges.a, edges.b)], device=DEVICE)

        def stat(labels):
            out = []
            for L in labels:
                L = torch.as_tensor(L, device=DEVICE).bool()
                r1 = torch.corrcoef(Zs[:, L]); r0 = torch.corrcoef(Zs[:, ~L])
                z1 = torch.atanh(r1[ei[:, 0], ei[:, 1]].clamp(-0.999, 0.999)); z0 = torch.atanh(r0[ei[:, 0], ei[:, 1]].clamp(-0.999, 0.999))
                out.append(torch.stack([(z1 - z0).abs()[dgc_mask].mean(), (z1 - z0)[dgc_mask].mean()]))
            return torch.stack(out).cpu().numpy()

        obs = stat([hi.values])[0]
        null = np.concatenate([stat([RNG.permutation(hi.values) for _ in range(500)]) for _ in tqdm(range(n_perm // 500), desc=f"C04 {split} label permutations")])
        p_abs = (np.sum(null[:, 0] >= obs[0]) + 1) / (n_perm + 1)
        p_dir = (np.sum(np.abs(null[:, 1]) >= abs(obs[1])) + 1) / (n_perm + 1)
        # STRING-constrained co-expression network per stratum: weighted degree and betweenness of DGC nodes
        cen = {}
        for lab_, grp in [("high", hi[hi == 1].index), ("low", hi[hi == 0].index)]:
            R = Z.loc[nodes, grp].T.corr()
            G = nx.Graph()
            for a, b in zip(edges.a, edges.b):
                w = abs(R.loc[a, b])
                G.add_edge(a, b, weight=w, distance=1 - w + 1e-6)
            bt = nx.betweenness_centrality(G, weight="distance")
            cen[lab_] = {s: (G.degree(s, weight="weight") if s in G else np.nan, bt.get(s, np.nan)) for s in seeds}
        for s in seeds:
            res.append({"split": split, "node": s, "strength_high": cen["high"][s][0], "strength_low": cen["low"][s][0],
                        "betweenness_high": cen["high"][s][1], "betweenness_low": cen["low"][s][1],
                        "mean_abs_dz_DGC_edges": obs[0], "p_abs_dz": p_abs, "mean_dz_DGC_edges": obs[1], "p_dir_dz": p_dir,
                        "n_high": int(hi.sum()), "n_low": int((hi == 0).sum())})
    df = pd.DataFrame(res)
    save(df, "C04_differential_coherence_centrality", index=False)
    # tissue validation (n=15): plasma complex factors and dissociation indices vs myocardial MS
    X, hmeta = heart()
    ref = X.loc[["TNNT2", "TNNI3", "MYL2", "MYL3", "MYBPC3"]].median()
    cdf, F, loads = complex_factors()
    pairs = [p for p in X.columns if p.startswith("LVAD") and p in Z.columns]
    val = []
    for name in cdf[(cdf.fdr < 0.05) | cdf.has_DGC].complex:
        mem_t = [g for g in loads[name].index if g in X.index]
        if len(mem_t) >= 2:
            tis = set_score(X.loc[:, pairs], mem_t) if len(mem_t) > 1 else X.loc[mem_t[0], pairs]
            r, p = stats.spearmanr(F.loc[pairs, name], tis[pairs])
            val.append({"complex": name, "kind": "factor_vs_tissue_complex_score", "subunit": "", "rho": r, "p": p, "n": len(pairs)})
        for g in loads[name].index:
            if g in X.index:
                eps = Z.loc[g] - loads[name][g] * F[name]
                r, p = stats.spearmanr(eps[pairs], (X.loc[g] - ref)[pairs])
                val.append({"complex": name, "kind": "dissociation_vs_tissue_perCM", "subunit": g, "rho": r, "p": p, "n": len(pairs)})
    v = pd.DataFrame(val)
    if len(v):
        v["fdr"] = v.groupby("kind").p.transform(bh)
    save(v, "C04_tissue_validation", index=False)
    vd = v[v.subunit.isin(DGC_PLASMA)] if len(v) else v
    return result("C04", "Differential coherence/centrality of the STRING DGC neighbourhood within HF + tissue validation (n=15)",
                  f"{len(nodes)} nodes, {len(edges)} STRING physical edges (score>=700); "
                  + "; ".join(f"{s}: mean|dz| on DGC edges={g.mean_abs_dz_DGC_edges.iloc[0]:.2f} (p={g.p_abs_dz.iloc[0]:.3g}), mean dz={g.mean_dz_DGC_edges.iloc[0]:+.2f} (p={g.p_dir_dz.iloc[0]:.3g})"
                              for s, g in df.groupby("split"))
                  + f"; tissue validation: {int((v.fdr < 0.05).sum()) if len(v) else 0} of {len(v)} FDR<0.05; DGC dissociation vs tissue: "
                  + ", ".join(f"{x.subunit} rho={x.rho:+.2f} (p={x.p:.2g})" for x in vd.sort_values('p').head(4).itertuples()),
                  float(df.p_abs_dz.min()), "70 HF / 15 paired")


ALL = [c01_complex_factors, c02_dissociation, c03_tissue_origin, c04_coherence_centrality]
