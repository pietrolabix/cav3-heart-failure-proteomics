"""Network / co-expression methods M01-M07 (WGCNA family, differential co-expression, GGM, propagation)."""
from functools import lru_cache

import networkx as nx
import seaborn as sns
from scipy.stats import hypergeom
from sklearn.covariance import GraphicalLassoCV
from sklearn.metrics import adjusted_rand_score

from common import *  # noqa: F401,F403
import torch
from tqdm.auto import tqdm
from gpu import DEVICE, T, corr_rows, rwr


# ----------------------------------------------------------------------------- shared WGCNA runs
@lru_cache()
def heart_wgcna():
    X, meta = heart()
    return wgcna(X, method="dynamic", min_size=20)


def dgc_modules(res, top=2):
    lab = res["labels"]
    counts = lab.reindex([g for g in DGC if g in lab.index]).value_counts()
    counts = counts[counts.index != 0]
    return [f"M{int(m)}" for m in counts.index[:top]]


@lru_cache()
def secretome_wgcna():
    S = D.secretome()
    S = S[S.var(axis=1) > 1e-6]
    return S, wgcna(S, method="dynamic", min_size=20)


@lru_cache()
def lipid_matrix():
    """Myocardial lipidome, log2, species present in >=80% of samples, min/2 imputation; species x samples."""
    L = D.lipids("miesienSerc")
    L = L.where(L > 0)
    L = L[L.notna().mean(axis=1) >= 0.8]
    L = L.apply(lambda r: r.fillna(r.min() / 2), axis=1)
    return np.log2(L)


# ----------------------------------------------------------------------------- M01
def m01_wgcna():
    X, meta = heart()
    res = heart_wgcna()
    lab = res["labels"]
    save(res["fit"], "M01_soft_threshold_fit", index=False)
    ann = pd.DataFrame({"module": lab.map(lambda m: f"M{m}" if m else "grey")})
    for m in res["kME"].columns:
        ann[f"kME_{m}"] = res["kME"][m]
    save(ann, "M01_protein_modules_kME")
    save(res["ME"], "M01_module_eigengenes")
    tr = traits(meta)
    mt = module_trait(res["ME"], tr)
    save(mt, "M01_module_trait", index=False)
    sizes = lab.value_counts().rename(lambda m: f"M{m}").to_dict()
    heatmap_module_trait(mt, sizes, "M01_module_trait_heatmap", f"Myocardial WGCNA (signed, beta={res['beta']})")
    # DGC placement and enrichment
    rows = []
    for g in [x for x in DGC if x in lab.index]:
        m = lab[g]
        rows.append({"gene": g, "module": f"M{m}" if m else "grey",
                     "kME_own": res["kME"].loc[g, f"M{m}"] if m else np.nan,
                     "best_module": res["kME"].loc[g].idxmax(), "kME_best": res["kME"].loc[g].max()})
    place = pd.DataFrame(rows).set_index("gene")
    save(place, "M01_DGC_placement")
    N, K = len(lab), len(place)
    enr = []
    for m, size in lab.value_counts().items():
        if m == 0:
            continue
        k = int((place.module == f"M{m}").sum())
        enr.append({"module": f"M{m}", "size": size, "DGC_in_module": k, "p_hyper": hypergeom.sf(k - 1, N, K, size)})
    enr = pd.DataFrame(enr).sort_values("p_hyper")
    enr["fdr"] = bh(enr.p_hyper)
    save(enr, "M01_DGC_module_enrichment", index=False)
    hubs = {}
    for m in dgc_modules(res):
        members = lab.index[lab == int(m[1:])]
        hubs[m] = res["kME"].loc[members, m].sort_values(ascending=False).head(15)
        save(hubs[m].to_frame("kME"), f"M01_hubs_{m}")
    fixed = wgcna(X, beta=res["beta"], method="fixed", cut_height=0.98, min_size=20)
    ari = adjusted_rand_score(lab, fixed["labels"])
    top = enr.iloc[0]
    tm = mt[mt.module == top.module].set_index("trait")
    txt = ", ".join(f"{t} r={tm.loc[t, 'r']:+.2f} (p={tm.loc[t, 'p']:.2g})" for t in ["is_HF", "log_mass", "NTproBNP_log"] if t in tm.index)
    return result("M01", "WGCNA (signed TOM, dynamic tree cut) on myocardial proteome",
                  f"beta={res['beta']}, {lab.max()} modules; DGC concentrated in {top.module} ({int(top.DGC_in_module)}/{K} DGC, "
                  f"size {int(top['size'])}, p={top.p_hyper:.1e}); {top.module}: {txt}; hubs: {', '.join(hubs[top.module].index[:6])}; "
                  f"ARI dynamic vs fixed-height cut={ari:.2f}", top.p_hyper, "26 (17 HF + 9 donors)")


# ----------------------------------------------------------------------------- M02
def m02_preservation(n_perm=200):
    X, meta = heart()
    HF = X.loc[:, meta.is_HF == 1]
    DN = X.loc[:, meta.is_HF == 0]
    ref = wgcna(HF, method="dynamic", min_size=20)
    lab = ref["labels"]
    rHF, rDN = corr_rows(HF.values).cpu().numpy(), corr_rows(DN.values).cpu().numpy()
    genes = np.arange(len(lab))

    def stats_for(idx):
        sub_hf, sub_dn = rHF[np.ix_(idx, idx)], rDN[np.ix_(idx, idx)]
        iu = np.triu_indices(len(idx), 1)
        density = sub_dn[iu].mean()
        corcor = np.corrcoef(sub_hf[iu], sub_dn[iu])[0, 1]
        e_hf = PCA(1).fit_transform(stats.zscore(HF.values[idx], axis=1).T).ravel()
        e_dn = PCA(1).fit_transform(stats.zscore(DN.values[idx], axis=1).T).ravel()
        k_hf = np.array([np.corrcoef(HF.values[i], e_hf)[0, 1] for i in idx])
        k_dn = np.array([np.corrcoef(DN.values[i], e_dn)[0, 1] for i in idx])
        corkme = abs(np.corrcoef(k_hf, k_dn)[0, 1])
        return density, corcor, corkme

    rows = []
    for m in tqdm(sorted(set(lab) - {0}), desc="M02 preservation"):
        idx = np.where(lab.values == m)[0]
        if len(idx) > 400:
            idx = RNG.choice(idx, 400, replace=False)
        obs = stats_for(idx)
        null = np.array([stats_for(RNG.choice(genes, len(idx), replace=False)) for _ in range(n_perm)])
        z = (np.array(obs) - null.mean(0)) / null.std(0)
        dgc_n = int(sum(lab.get(g, -1) == m for g in DGC))
        rows.append({"module_HF": f"M{m}", "size": int((lab == m).sum()), "DGC_members": dgc_n, "density_donor": obs[0],
                     "cor_cor": obs[1], "cor_kME": obs[2], "Z_density": z[0], "Z_cor_cor": z[1], "Z_cor_kME": z[2],
                     "Zsummary": (z[0] + np.median(z[1:])) / 2})
    df = pd.DataFrame(rows).sort_values("Zsummary")
    save(df, "M02_module_preservation_HF_to_donor", index=False)
    d = df.sort_values("DGC_members", ascending=False).iloc[0]
    n_pres = int((df.Zsummary > 10).sum()); n_none = int((df.Zsummary < 2).sum())
    return result("M02", "Module preservation (HF-derived modules tested in donors, Zsummary)",
                  f"{len(df)} HF modules: {n_pres} strongly preserved (Z>10), {n_none} not preserved (Z<2); "
                  f"DGC-richest HF module {d.module_HF} ({d.DGC_members} DGC): Zsummary={d.Zsummary:.1f}",
                  np.nan, "17 HF -> 9 donors")


# ----------------------------------------------------------------------------- M03
def m03_diffcoex(n_top=3000, beta=6, n_perm=500):
    X, meta = heart()
    keep = list(dict.fromkeys(list(X.var(axis=1).sort_values(ascending=False).index[:n_top]) + [g for g in DGC if g in X.index]))
    Xs = X.loc[keep]
    hf, dn = (meta.is_HF == 1).values, (meta.is_HF == 0).values
    g1, g2 = corr_rows(Xs.values[:, hf]), corr_rows(Xs.values[:, dn])
    adj_t = torch.sqrt(0.5 * torch.abs(torch.sign(g1) * g1 ** 2 - torch.sign(g2) * g2 ** 2)) ** beta
    adj_t.fill_diagonal_(0)
    k_t = adj_t.sum(1)
    tom_t = (adj_t @ adj_t + adj_t) / (torch.minimum(k_t.unsqueeze(0), k_t.unsqueeze(1)) + 1 - adj_t)
    tom_t.fill_diagonal_(1)
    tom = tom_t.cpu().numpy().astype(np.float64)
    r1, r2 = g1.cpu().numpy(), g2.cpu().numpy()
    dist = np.clip(1 - tom, 0, 1)
    np.fill_diagonal(dist, 0)
    from dynamicTreeCut import cutreeHybrid
    link = linkage(squareform((dist + dist.T) / 2, checks=False), "average")
    lab = np.asarray(cutreeHybrid(link, dist, minClusterSize=20, deepSplit=2, pamStage=False, verbose=0)["labels"]).astype(int)
    labs = pd.Series(lab, index=keep)
    mods = []
    for m in sorted(set(lab) - {0}):
        idx = np.where(lab == m)[0]
        iu = np.triu_indices(len(idx), 1)
        mods.append({"diff_module": f"D{m}", "size": len(idx), "mean_r_HF": r1[np.ix_(idx, idx)][iu].mean(),
                     "mean_r_donor": r2[np.ix_(idx, idx)][iu].mean(),
                     "DGC_members": ",".join(g for g in DGC if labs.get(g, 0) == m)})
    mods = pd.DataFrame(mods)
    save(mods, "M03_diffcoex_modules", index=False)
    # DGC-centred differential connectivity vs random genes and vs label permutation
    z = lambda r: np.arctanh(np.clip(r, -0.999, 0.999))
    dz = np.abs(z(r1) - z(r2))
    dg = [keep.index(g) for g in DGC if g in keep]
    obs = dz[dg].mean()
    rnd = np.array([dz[RNG.choice(len(keep), len(dg), replace=False)].mean() for _ in range(2000)])
    p_rand = (np.sum(rnd >= obs) + 1) / 2001
    lab01 = meta.is_HF.values
    null = []
    V = T(Xs.values)
    dg_t = torch.as_tensor(dg, device=DEVICE)

    def _corr_sub(M):
        M = M - M.mean(1, keepdim=True)
        M = M / M.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return M[dg_t] @ M.T

    for _ in tqdm(range(n_perm), desc="M03 label permutations"):
        lp = torch.as_tensor(RNG.permutation(lab01), device=DEVICE)
        a = _corr_sub(V[:, lp == 1]).clamp(-0.999, 0.999)
        b = _corr_sub(V[:, lp == 0]).clamp(-0.999, 0.999)
        null.append((torch.atanh(a) - torch.atanh(b)).abs().mean().item())
    p_lab = (np.sum(np.array(null) >= obs) + 1) / (n_perm + 1)
    per_gene = pd.DataFrame({"mean_abs_dz": dz[dg].mean(1)}, index=[keep[i] for i in dg]).sort_values("mean_abs_dz", ascending=False)
    save(per_gene, "M03_DGC_differential_connectivity")
    dmods = mods[mods.DGC_members != ""]
    return result("M03", "DiffCoEx differential co-expression network (HF vs donor)",
                  f"{len(mods)} differential modules; DGC in: {'; '.join(f'{r.diff_module}[{r.DGC_members}] rHF={r.mean_r_HF:+.2f}/rDN={r.mean_r_donor:+.2f}' for r in dmods.itertuples()) or 'none'}; "
                  f"DGC rewiring vs random genes p={p_rand:.3g}, vs label permutation p={p_lab:.3g}; most rewired: {', '.join(per_gene.index[:4])}",
                  p_lab, f"{n_top}+DGC proteins")


# ----------------------------------------------------------------------------- M04
def m04_ggm():
    X, meta = heart()
    res = heart_wgcna()
    nodes = [g for g in DGC if g in X.index]
    for m in dgc_modules(res, top=3):
        members = res["labels"].index[res["labels"] == int(m[1:])]
        nodes += list(res["kME"].loc[members, m].sort_values(ascending=False).index[:8])
    nodes += [g for g in GENE_SETS["Mito_OXPHOS"] if g in X.index][:8]
    nodes = list(dict.fromkeys(nodes))
    Z = stats.zscore(X.loc[nodes].T.values, axis=0)
    gl = GraphicalLassoCV(cv=5, max_iter=500).fit(Z)
    P = gl.precision_
    pc = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
    np.fill_diagonal(pc, 0)
    G = nx.Graph()
    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if abs(pc[i, j]) > 0.02:
                G.add_edge(nodes[i], nodes[j], weight=abs(pc[i, j]))
                edges.append({"a": nodes[i], "b": nodes[j], "partial_r": pc[i, j]})
    edges = pd.DataFrame(edges).sort_values("partial_r", key=np.abs, ascending=False)
    save(edges, "M04_ggm_edges", index=False)
    bet = nx.betweenness_centrality(G) if len(G) else {}
    cen = pd.DataFrame({"degree": dict(G.degree()), "betweenness": bet}).sort_values("betweenness", ascending=False)
    cen["is_DGC"] = cen.index.isin(DGC)
    save(cen, "M04_ggm_centrality")
    plt.figure(figsize=(9, 8))
    pos = nx.spring_layout(G, seed=1, weight="weight")
    nx.draw_networkx(G, pos, node_size=[300 if n in DGC else 120 for n in G], font_size=7,
                     node_color=["#d7301f" if n in DGC else ("#2b8cbe" if n in GENE_SETS["Mito_OXPHOS"] else "#bdbdbd") for n in G],
                     edge_color=["#1a9850" if edges.set_index(["a", "b"]).partial_r.get((u, v), edges.set_index(["b", "a"]).partial_r.get((u, v), 0)) > 0 else "#d73027" for u, v in G.edges()],
                     width=[3 * G[u][v]["weight"] for u, v in G.edges()])
    plt.title("Graphical lasso partial-correlation network (red = DGC, blue = OXPHOS)")
    plt.axis("off")
    savefig("M04_ggm_network")
    dgc_nb = {g: sorted(G.neighbors(g), key=lambda n: -G[g][n]["weight"])[:4] for g in ["UTRN", "DMD", "DAG1", "CAV3", "SGCA"] if g in G}
    top_dgc = cen[cen.is_DGC].head(3)
    return result("M04", "Gaussian graphical model (graphical lasso partial correlations)",
                  f"{len(nodes)} nodes, {len(edges)} edges (alpha={gl.alpha_:.3f}); most central DGC: "
                  f"{', '.join(f'{g} (btw {r.betweenness:.2f})' for g, r in top_dgc.iterrows())}; direct partners: "
                  + "; ".join(f"{g}->{','.join(v)}" for g, v in dgc_nb.items()), np.nan, "26")


# ----------------------------------------------------------------------------- M05
def m05_rwr(restart=0.3):
    import gseapy as gp
    X, meta = heart()
    res = heart_wgcna()
    W = res["tom"].copy()
    np.fill_diagonal(W, 0)
    W = W / W.sum(axis=0, keepdims=True)
    genes = list(X.index)
    seeds = [genes.index(g) for g in DGC if g in genes]
    p0 = np.zeros(len(genes)); p0[seeds] = 1 / len(seeds)
    p = rwr(W, p0, restart=restart)
    score = pd.Series(p, index=genes).drop([genes[i] for i in seeds])
    rnk = np.log10(score + 1e-12).sort_values(ascending=False)
    save(score.sort_values(ascending=False).head(200).to_frame("rwr_score"), "M05_rwr_top200")
    sets = kegg_sets(min_size=10, universe=rnk.index)
    pr = gp.prerank(rnk=rnk, gene_sets=sets, permutation_num=1000, min_size=10, max_size=500, seed=42, threads=4,
                    outdir=None, verbose=False).res2d
    pr = pr.sort_values("NES", ascending=False)
    save(pr, "M05_rwr_prerank", index=False)
    t = pd.Series(stats.ttest_ind(X.loc[:, meta.is_HF == 1], X.loc[:, meta.is_HF == 0], axis=1, equal_var=False).statistic, index=X.index)
    r_t = stats.spearmanr(score, t.reindex(score.index).abs())[0]
    pos = pr[pr.NES > 0].head(5)
    return result("M05", "Network propagation (random walk with restart from DGC seeds on TOM)",
                  f"proteins closest to DGC: {', '.join(score.sort_values(ascending=False).index[:8])}; pathways near DGC: "
                  + "; ".join(f"{r.Term.replace('KEGG_', '')} NES={float(r.NES):.2f} FDR={float(r['FDR q-val']):.2g}" for _, r in pos.iterrows())
                  + f"; rho(proximity, |t HF vs donor|)={r_t:+.2f}", float(pos["FDR q-val"].astype(float).min()), "TOM network")


# ----------------------------------------------------------------------------- M06
def m06_cross_tissue():
    X, meta = heart()
    hres = heart_wgcna()
    S, sres = secretome_wgcna()
    common = [c for c in X.columns if c in S.columns]
    hme, sme = hres["ME"].loc[common], sres["ME"].loc[common]
    hf = [c for c in common if c.startswith("LVAD")]
    rows = []
    for a in hme.columns:
        for b in sme.columns:
            r, p = stats.pearsonr(hme[a], sme[b])
            r_hf, p_hf = stats.pearsonr(hme.loc[hf, a], sme.loc[hf, b])
            rows.append({"heart_module": a, "secretome_module": b, "r": r, "p": p, "r_within_HF": r_hf, "p_within_HF": p_hf})
    df = pd.DataFrame(rows)
    df["fdr"] = bh(df.p)
    df["fdr_within_HF"] = bh(df.p_within_HF)
    df = df.sort_values("p")
    save(df, "M06_cross_tissue_ME_correlations", index=False)
    smeta = D.ms_coding().loc[S.columns]
    smeta["log_mass"] = np.log(smeta.heart_mass_g)
    mt = module_trait(sres["ME"], smeta[["is_HF", "VA", "EAT_big", "EAT_denser"]])
    save(mt, "M06_secretome_module_trait", index=False)
    dgm = dgc_modules(hres, top=2)
    d = df[df.heart_module.isin(dgm)].head(3)
    R = df.pivot(index="heart_module", columns="secretome_module", values="r")
    plt.figure(figsize=(0.35 * R.shape[1] + 3, 0.3 * R.shape[0] + 2))
    sns.heatmap(R, cmap="vlag", vmin=-1, vmax=1)
    plt.title("Heart vs EAT-secretome module eigengenes")
    savefig("M06_cross_tissue_heatmap")
    dh = df[df.heart_module.isin(dgm)].sort_values("p_within_HF").head(2)
    return result("M06", "Cross-tissue WGCNA: myocardial vs EAT-secretome module eigengenes",
                  f"secretome: beta={sres['beta']}, {sres['labels'].max()} modules; {int((df.fdr < 0.05).sum())} heart-secretome ME pairs FDR<0.05 "
                  f"of {len(df)} ({int((df.fdr_within_HF < 0.05).sum())} within HF); DGC modules {dgm}: "
                  + "; ".join(f"{r.heart_module}~{r.secretome_module} r={r.r:+.2f} (FDR {r.fdr:.2g})" for r in d.itertuples())
                  + "; within HF: " + "; ".join(f"{r.heart_module}~{r.secretome_module} r={r.r_within_HF:+.2f} (p={r.p_within_HF:.2g})" for r in dh.itertuples()),
                  float(d.p.min()) if len(d) else np.nan, f"{len(common)} paired")


# ----------------------------------------------------------------------------- M07
def m07_lipid_wgcna():
    L = lipid_matrix()
    lres = wgcna(L, method="dynamic", min_size=10)
    lab = lres["labels"]
    cls = pd.Series(L.index.str.extract(r"^([A-Za-z\-]+)")[0].values, index=L.index)
    comp = pd.crosstab(lab.map(lambda m: f"L{m}" if m else "grey"), cls)
    save(comp, "M07_lipid_module_composition")
    grp = pd.Series(np.where(L.columns.str.startswith("LVAD"), "LVAD", np.where(L.columns.str.startswith("CZD"), "donor", "explant")), index=L.columns)
    me = lres["ME"].rename(columns=lambda c: "L" + c[1:])
    rows = []
    for m in me.columns:
        a, b, e = me.loc[grp == "LVAD", m], me.loc[grp == "donor", m], me.loc[grp == "explant", m]
        rows.append({"lipid_module": m, "size": int((lab == int(m[1:])).sum()), "top_classes": ", ".join(comp.loc[m].sort_values(ascending=False).head(3).index),
                     "LVAD_minus_donor": a.mean() - b.mean(), "p_kruskal": stats.kruskal(a, b, e).pvalue})
    grp_df = pd.DataFrame(rows).sort_values("p_kruskal")
    grp_df["fdr"] = bh(grp_df.p_kruskal)
    save(grp_df, "M07_lipid_modules_by_group", index=False)
    hres = heart_wgcna()
    common = [c for c in hres["ME"].index if c in me.index]
    hf = [c for c in common if c.startswith("LVAD")]
    cr = []
    for a in hres["ME"].columns:
        for b in me.columns:
            r, p = stats.pearsonr(hres["ME"].loc[common, a], me.loc[common, b])
            r_hf, p_hf = stats.pearsonr(hres["ME"].loc[hf, a], me.loc[hf, b])
            cr.append({"heart_module": a, "lipid_module": b, "r": r, "p": p, "r_within_HF": r_hf, "p_within_HF": p_hf})
    cr = pd.DataFrame(cr)
    cr["fdr"] = bh(cr.p)
    cr["fdr_within_HF"] = bh(cr.p_within_HF)
    cr = cr.sort_values("p")
    save(cr, "M07_heart_vs_lipid_ME", index=False)
    cl_mod = lab[[i for i in L.index if i.startswith("CL ")]].value_counts().idxmax()
    dgm = dgc_modules(hres, top=2)
    d = cr[cr.heart_module.isin(dgm)].head(2)
    return result("M07", "Lipid WGCNA (myocardial lipidome) and lipid-protein module network",
                  f"{len(L)} lipids, {len(L.columns)} myocardia, beta={lres['beta']}, {lab.max()} lipid modules; cardiolipins mostly in L{cl_mod}; "
                  f"top group-shifted module {grp_df.iloc[0].lipid_module} ({grp_df.iloc[0].top_classes}, FDR {grp_df.iloc[0].fdr:.2g}); "
                  f"{int((cr.fdr < 0.05).sum())} heart-lipid ME pairs FDR<0.05 ({int((cr.fdr_within_HF < 0.05).sum())} within HF); DGC modules: "
                  + "; ".join(f"{r.heart_module}~{r.lipid_module} r={r.r:+.2f} (p={r.p:.2g}; within HF r={r.r_within_HF:+.2f}, p={r.p_within_HF:.2g})" for r in d.itertuples()),
                  float(grp_df.iloc[0].p_kruskal), f"{len(L.columns)} lipidomes / {len(common)} paired")


ALL = [m01_wgcna, m02_preservation, m03_diffcoex, m04_ggm, m05_rwr, m06_cross_tissue, m07_lipid_wgcna]
