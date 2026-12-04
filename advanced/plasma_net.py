"""Plasma-anchored network analyses P01-P06: Olink WGCNA (n=86) around circulating DGC fragments, module stability,
plasma pathway-block PLS, transfer of plasma modules to the myocardial proteome, consensus WGCNA of the myocardium,
and the plasma-tissue bridge."""
from functools import lru_cache

import statsmodels.api as sm
import torch
from scipy.stats import hypergeom
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from gpu import DEVICE, T, corr_rows, pls1_cv, q2_from_pred, signed_tom_gpu
from deep import composition

SKELETAL = ["MYH1", "MYH4", "MYL1", "TTN", "FABP3", "MYOM1", "MYOM2", "CA3", "NRAP", "LDB3"]
CARDIAC = ["TNNT2", "TNNI3", "MYL3", "NPPB"]
OLINK_DGC_CORE = [g for g in DGC if g in ("DMD", "DAG1", "SGCG", "DTNB", "NOS1")]


@lru_cache()
def olink_frame():
    O = D.olink()
    O = O[[i.startswith(("LVAD", "K")) for i in O.index]]
    O = O.loc[:, O.var() > 1e-6]
    clin = D.clinical().reindex(O.index)
    meta = pd.DataFrame({"is_HF": [float(i.startswith("LVAD")) for i in O.index]}, index=O.index)
    meta["NTproBNP_log"] = np.log10(clin["NTproBNP"])
    for c, n in [("Sarcopenia index", "sarcopenia"), ("HGT", "handgrip"), ("PMD", "psoas_density"), ("PMI", "psoas_index"),
                 ("6MWT", "6MWT"), ("Frailty index", "frailty"), ("age", "age"), ("BMI", "BMI"), ("EAT volume", "EAT_volume")]:
        meta[n] = clin[c]
    return O.T, meta  # assays x samples


@lru_cache()
def olink_wgcna():
    E, meta = olink_frame()
    return wgcna(E, method="dynamic", min_size=20, deep_split=3)


def _dgc_mods(res, genes):
    lab = res["labels"]
    return {g: (f"M{lab[g]}" if lab.get(g, 0) else "grey") for g in genes if g in lab.index}


# ----------------------------------------------------------------------------- P01
def p01_olink_wgcna():
    E, meta = olink_frame()
    res = olink_wgcna()
    lab = res["labels"]
    save(res["fit"], "P01_olink_soft_threshold", index=False)
    ann = pd.DataFrame({"module": lab.map(lambda m: f"M{m}" if m else "grey")}).join(res["kME"].add_prefix("kME_"))
    save(ann, "P01_olink_modules_kME")
    save(res["ME"], "P01_olink_eigengenes")
    hf = meta.index[meta.is_HF == 1]
    rows = []
    for m in tqdm(res["ME"].columns, desc="P01 module-trait"):
        me = res["ME"][m]
        r, p = stats.pointbiserialr(meta.is_HF, me)
        row = {"module": m, "size": int((lab == int(m[1:])).sum()), "r_HF_vs_ctrl": r, "p_HF_vs_ctrl": p}
        for t in ["NTproBNP_log", "sarcopenia", "handgrip", "psoas_density", "psoas_index", "6MWT", "frailty", "EAT_volume"]:
            d = pd.DataFrame({"me": me[hf], "y": meta.loc[hf, t], "age": meta.loc[hf, "age"], "BMI": meta.loc[hf, "BMI"]}).dropna()
            f = sm.OLS(stats.zscore(d.y), sm.add_constant(pd.DataFrame({"me": stats.zscore(d.me), "age": d.age, "BMI": d.BMI}))).fit()
            row[f"beta_{t}"], row[f"p_{t}"], row[f"n_{t}"] = f.params["me"], f.pvalues["me"], len(d)
        members = set(lab.index[lab == int(m[1:])])
        row["DGC_members"] = ",".join(g for g in OLINK_DGC_CORE if g in members)
        row["skeletal_markers"] = ",".join(g for g in SKELETAL if g in members)
        row["cardiac_markers"] = ",".join(g for g in CARDIAC if g in members)
        row["hubs"] = ",".join(res["kME"].loc[list(members), m].sort_values(ascending=False).index[:8])
        rows.append(row)
    df = pd.DataFrame(rows)
    pcols = [c for c in df.columns if c.startswith("p_")]
    for c in pcols:
        df["fdr_" + c[2:]] = bh(df[c])
    save(df, "P01_olink_module_trait", index=False)
    place = pd.DataFrame({g: {"module": f"M{lab[g]}" if lab[g] else "grey",
                              "kME_own": res["kME"].loc[g, f"M{lab[g]}"] if lab[g] else np.nan,
                              "best_module": res["kME"].loc[g].idxmax(), "kME_best": res["kME"].loc[g].max()}
                          for g in OLINK_DGC_CORE}).T
    save(place, "P01_olink_DGC_placement")
    # skeletal-muscle enrichment of modules
    N = len(lab)
    sk = [g for g in SKELETAL if g in lab.index]
    enr = []
    for m, size in lab.value_counts().items():
        if m == 0:
            continue
        k = sum(lab[g] == m for g in sk)
        enr.append({"module": f"M{m}", "size": size, "skeletal_in": k, "p": hypergeom.sf(k - 1, N, len(sk), size)})
    enr = pd.DataFrame(enr).sort_values("p")
    save(enr, "P01_olink_skeletal_enrichment", index=False)
    dm = sorted({v for v in place.module if v != "grey"})
    d = df.set_index("module").loc[dm]
    txt = "; ".join(f"{m} (n={int(r['size'])}; DGC: {r.DGC_members}; skel: {r.skeletal_markers or '-'}): HF r={r.r_HF_vs_ctrl:+.2f} "
                    f"(FDR {r.fdr_HF_vs_ctrl:.2g}), NT-proBNP b={r.beta_NTproBNP_log:+.2f} (FDR {r.fdr_NTproBNP_log:.2g}), "
                    f"sarcopenia b={r.beta_sarcopenia:+.2f} (FDR {r.fdr_sarcopenia:.2g}), handgrip b={r.beta_handgrip:+.2f} (FDR {r.fdr_handgrip:.2g})"
                    for m, r in d.iterrows())
    return result("P01", "Olink WGCNA (n=86) around circulating DGC fragments",
                  f"beta={res['beta']}, {lab.max()} modules; placement: " + ", ".join(f"{g}->{r.module}" for g, r in place.iterrows())
                  + f"; {txt}; skeletal-muscle-enriched module {enr.iloc[0].module} (p={enr.iloc[0].p:.1e})",
                  float(d.p_HF_vs_ctrl.min()), "70 HF + 16 ctrl")


# ----------------------------------------------------------------------------- P02
def p02_olink_stability(n_sub=50, frac=0.8):
    from dynamicTreeCut import cutreeHybrid
    E, meta = olink_frame()
    res = olink_wgcna()
    lab = res["labels"].values
    hf_i, ct_i = np.where(meta.is_HF == 1)[0], np.where(meta.is_HF == 0)[0]
    mods = sorted(set(lab) - {0})
    jac = {m: [] for m in mods}
    dg = [list(res["labels"].index).index(g) for g in OLINK_DGC_CORE]
    co = np.zeros((len(dg), len(dg)))
    for _ in tqdm(range(n_sub), desc="P02 Olink subsample WGCNA (GPU TOM)"):
        s = np.concatenate([RNG.choice(hf_i, int(frac * len(hf_i)), replace=False), RNG.choice(ct_i, int(frac * len(ct_i)), replace=False)])
        _, tom = signed_tom_gpu(E.values[:, s], res["beta"])
        dist = np.clip(1 - tom, 0, 1); np.fill_diagonal(dist, 0)
        link = linkage(squareform((dist + dist.T) / 2, checks=False), "average")
        lb = np.asarray(cutreeHybrid(link, dist, minClusterSize=20, deepSplit=3, pamStage=False, verbose=0)["labels"]).astype(int)
        for m in mods:
            ref = set(np.where(lab == m)[0])
            best = 0
            for k in set(lb[list(ref)]) - {0}:
                sk = set(np.where(lb == k)[0])
                best = max(best, len(ref & sk) / len(ref | sk))
            jac[m].append(best)
        f = lb[dg]
        co += (f[:, None] == f[None, :]) & (f[:, None] > 0)
    st = pd.DataFrame({"module": [f"M{m}" for m in mods], "median_jaccard": [np.median(jac[m]) for m in mods],
                       "q25": [np.percentile(jac[m], 25) for m in mods]})
    save(st, "P02_olink_module_stability", index=False)
    save(pd.DataFrame(co / n_sub, index=OLINK_DGC_CORE, columns=OLINK_DGC_CORE), "P02_olink_DGC_coassignment")
    place = _dgc_mods(res, OLINK_DGC_CORE)
    dm = sorted({v for v in place.values() if v != "grey"})
    s2 = st.set_index("module")
    return result("P02", f"Olink module stability ({n_sub} x 80% subsamples, GPU TOM)",
                  f"median Jaccard across modules {st.median_jaccard.median():.2f}; DGC-fragment modules: "
                  + ", ".join(f"{m} {s2.loc[m, 'median_jaccard']:.2f}" for m in dm), np.nan, "86")


# ----------------------------------------------------------------------------- P03
def p03_plasma_pathway_pls(n_perm=1000, max_comp=2):
    E, meta = olink_frame()
    hf = meta.index[meta.is_HF == 1]
    Eh = E[hf]
    sets = kegg_sets(min_size=5, universe=Eh.index)
    names = list(sets)
    pc1 = pd.DataFrame({k: PCA(1).fit_transform(stats.zscore(Eh.loc[v].T.values, axis=0)).ravel() for k, v in sets.items()})
    meff = li_ji_meff(np.nan_to_num(pc1.corr().values))
    dgc_frag = zrows(Eh.loc[["DMD", "DTNB", "NOS1"]]).mean()
    targets = {"NTproBNP_log": meta.loc[hf, "NTproBNP_log"], "sarcopenia": meta.loc[hf, "sarcopenia"],
               "handgrip": meta.loc[hf, "handgrip"], "psoas_density": meta.loc[hf, "psoas_density"],
               "DGC_fragment_score": dgc_frag}
    out = []
    for tname, y in targets.items():
        y = y.dropna()
        Yb = np.vstack([y.values] + [RNG.permutation(y.values) for _ in range(n_perm)])
        from sklearn.model_selection import KFold
        folds = list(KFold(10, shuffle=True, random_state=0).split(y.values))
        Q = np.zeros((n_perm + 1, len(names)))
        for j, k in enumerate(tqdm(names, desc=f"P03 {tname}")):
            genes = [g for g in sets[k] if not (tname == "DGC_fragment_score" and g in ("DMD", "DTNB", "NOS1"))]
            if len(genes) < 3:
                Q[:, j] = np.nan
                continue
            pred = pls1_cv(Eh.loc[genes, y.index].T.values, Yb, folds, max_comp=max_comp)
            Q[:, j] = np.nanmax(q2_from_pred(pred, Yb), axis=1)
        obs, null = Q[0], Q[1:]
        p_each = (np.sum(null >= obs, axis=0) + 1) / (n_perm + 1)
        p_fwer = (np.sum(np.nanmax(null, axis=1)[:, None] >= obs, axis=0) + 1) / (n_perm + 1)
        out.append(pd.DataFrame({"target": tname, "pathway": names, "n_proteins": [len(sets[k]) for k in names], "Q2": obs,
                                 "p_perm": p_each, "p_meff_bonf": np.minimum(p_each * meff, 1), "p_FWER_maxQ2": p_fwer,
                                 "n": len(y)}).sort_values("Q2", ascending=False))
    out = pd.concat(out)
    save(out, "P03_plasma_pathway_pls", index=False)
    best = out.sort_values(["p_FWER_maxQ2", "Q2"], ascending=[True, False]).groupby("target").head(2)
    return result("P03", "Plasma pathway-block PLS within HF (10-fold CV Q2, 1000-perm max-Q2 FWER, Li & Ji)",
                  f"{len(names)} blocks, Meff={meff:.0f}; " + "; ".join(
                      f"{r.target}<-{r.pathway.replace('KEGG_', '').replace('CUSTOM_', '')} Q2={r.Q2:.2f} (FWER {r.p_FWER_maxQ2:.2g}, n={r.n})"
                      for r in best.itertuples()), float(best.p_FWER_maxQ2.min()), "70 HF")


# ----------------------------------------------------------------------------- P04
def p04_transfer_to_tissue(n_rand=1000):
    X, meta = heart()
    C = composition(X)
    res = olink_wgcna()
    lab = res["labels"]
    common = [g for g in lab.index if g in X.index]
    Xc = X.loc[common]
    Rt = corr_rows(Xc.values)
    idx = {g: i for i, g in enumerate(common)}
    allidx = np.arange(len(common))

    def density(ids):
        ids_t = torch.as_tensor(ids, device=DEVICE)
        sub = Rt[ids_t][:, ids_t]
        n = len(ids)
        return ((sub.sum() - n) / (n * (n - 1))).item()

    def null_density(size):
        out = []
        for _ in range(n_rand // 100):
            b = torch.as_tensor(np.stack([RNG.choice(len(common), size, replace=False) for _ in range(100)]), device=DEVICE)
            sub = Rt[b.unsqueeze(2), b.unsqueeze(1)]
            out.append(((sub.sum((1, 2)) - size) / (size * (size - 1))).cpu().numpy())
        return np.concatenate(out)

    dgc_t = set_score(X, DGC)
    rows = []
    hfm = meta.is_HF.astype(float)
    for m in tqdm(sorted(set(lab) - {0}), desc="P04 plasma modules -> tissue"):
        genes = [g for g in lab.index[lab == m] if g in idx]
        if len(genes) < 10:
            continue
        ids = [idx[g] for g in genes]
        d_obs = density(ids)
        nd = null_density(len(ids))
        z = (d_obs - nd.mean()) / nd.std()
        score = PCA(1).fit_transform(stats.zscore(Xc.loc[genes].T.values, axis=0)).ravel()
        score = pd.Series(score if np.corrcoef(score, Xc.loc[genes].mean())[0, 1] > 0 else -score, index=X.columns)
        f0 = sm.OLS(score.values, sm.add_constant(hfm.values)).fit()
        f1 = sm.OLS(score.values, sm.add_constant(np.column_stack([hfm, meta.log_mass, C.cardiomyocyte, C.fibroblast, C.adipocyte]))).fit()
        hf = meta.index[meta.is_HF == 1]
        r, p = stats.spearmanr(score[hf], dgc_t[hf])
        rows.append({"plasma_module": f"M{m}", "n_in_tissue": len(genes), "tissue_density": d_obs, "Z_density": z,
                     "p_density": (np.sum(nd >= d_obs) + 1) / (len(nd) + 1), "tissue_HF_beta": f0.params[1], "p_HF": f0.pvalues[1],
                     "p_HF_adj": f1.pvalues[1], "rho_with_tissue_DGC_HF": r, "p_rho_DGC": p})
    df = pd.DataFrame(rows)
    for c in ["p_density", "p_HF", "p_HF_adj", "p_rho_DGC"]:
        df["fdr_" + c[2:]] = bh(df[c])
    df = df.sort_values("p_HF_adj")
    save(df, "P04_plasma_modules_in_tissue", index=False)
    place = _dgc_mods(res, OLINK_DGC_CORE)
    dm = sorted({v for v in place.values() if v != "grey"})
    d = df.set_index("plasma_module").reindex(dm).dropna(how="all")
    return result("P04", "Plasma (Olink) modules transferred to the myocardial proteome (2,098 shared proteins)",
                  f"{len(df)} modules tested; {int((df.fdr_density < 0.05).sum())} coherent in tissue (Z density, FDR<0.05); "
                  f"{int((df.fdr_HF_adj < 0.05).sum())} differ HF vs donor after mass+composition adjustment; "
                  f"{int((df.fdr_rho_DGC < 0.05).sum())} track tissue DGC score within HF (FDR<0.05); DGC-fragment modules: "
                  + "; ".join(f"{m}: Z={r.Z_density:.1f}, HF adj p={r.p_HF_adj:.2g}, rho(DGC)={r.rho_with_tissue_DGC_HF:+.2f} (p={r.p_rho_DGC:.2g})" for m, r in d.iterrows()),
                  float(df.p_HF_adj.min()), "26 hearts")


# ----------------------------------------------------------------------------- P05
def p05_consensus_wgcna(n_sub=50, frac=0.8):
    from dynamicTreeCut import cutreeHybrid
    X, meta = heart()
    base = wgcna(X, method="dynamic", min_size=20)
    beta = base["beta"]
    hf_i, dn_i = np.where(meta.is_HF == 1)[0], np.where(meta.is_HF == 0)[0]
    G = len(X)
    cons = torch.zeros((G, G), device=DEVICE)
    for _ in tqdm(range(n_sub), desc="P05 consensus TOM (GPU)"):
        s = np.concatenate([RNG.choice(hf_i, int(frac * len(hf_i)), replace=False), RNG.choice(dn_i, int(frac * len(dn_i)), replace=False)])
        _, tom = signed_tom_gpu(X.values[:, s], beta)
        cons += T(tom)
    cons = (cons / n_sub).cpu().numpy().astype(np.float64)
    dist = np.clip(1 - cons, 0, 1); np.fill_diagonal(dist, 0)
    link = linkage(squareform((dist + dist.T) / 2, checks=False), "average")
    lb = np.asarray(cutreeHybrid(link, dist, minClusterSize=20, deepSplit=2, pamStage=False, verbose=0)["labels"]).astype(int)
    labels = pd.Series(lb, index=X.index)
    me = module_eigengenes(X, labels.values)
    save(labels.map(lambda m: f"C{m}" if m else "grey").to_frame("consensus_module"), "P05_consensus_modules")
    # stability of consensus modules: re-derive consensus on two disjoint sets of subsamples
    halves = []
    for h in range(2):
        acc = torch.zeros((G, G), device=DEVICE)
        for _ in tqdm(range(n_sub // 2), desc=f"P05 half {h + 1}"):
            s = np.concatenate([RNG.choice(hf_i, int(frac * len(hf_i)), replace=False), RNG.choice(dn_i, int(frac * len(dn_i)), replace=False)])
            acc += T(signed_tom_gpu(X.values[:, s], beta)[1])
        dd = np.clip(1 - (acc / (n_sub // 2)).cpu().numpy().astype(np.float64), 0, 1); np.fill_diagonal(dd, 0)
        ll = linkage(squareform((dd + dd.T) / 2, checks=False), "average")
        halves.append(np.asarray(cutreeHybrid(ll, dd, minClusterSize=20, deepSplit=2, pamStage=False, verbose=0)["labels"]).astype(int))
    from sklearn.metrics import adjusted_rand_score
    ari_halves = adjusted_rand_score(halves[0], halves[1])
    ari_single = adjusted_rand_score(base["labels"].values, lb)
    dg = {g: f"C{labels[g]}" if labels[g] else "grey" for g in DGC if g in labels.index}
    counts = pd.Series([v for v in dg.values() if v != "grey"]).value_counts()
    top = counts.index[0]
    mi = int(top[1:])
    C = composition(X)
    f1 = sm.OLS(me[f"M{mi}"].values, sm.add_constant(np.column_stack([meta.is_HF, meta.log_mass, C.cardiomyocyte]))).fit()
    members = labels.index[labels == mi]
    kme = X.loc[members].T.corrwith(me[f"M{mi}"]).sort_values(ascending=False)
    save(kme.to_frame("kME"), f"P05_consensus_{top}_kME")
    return result("P05", f"Consensus WGCNA of the myocardium ({n_sub} x 80% subsamples, mean GPU TOM)",
                  f"{lb.max()} consensus modules; reproducibility between independent halves ARI={ari_halves:.2f} "
                  f"(single-tree vs consensus ARI={ari_single:.2f}); DGC placement: {dg}; DGC-richest {top} "
                  f"({counts.iloc[0]} DGC, n={len(members)}): HF beta adj p={f1.pvalues[1]:.2g}; hubs {', '.join(kme.index[:6])}",
                  float(f1.pvalues[1]), "26")


# ----------------------------------------------------------------------------- P06
def p06_bridge():
    X, meta = heart()
    E, om = olink_frame()
    res = olink_wgcna()
    pts = [p for p in X.columns if p in E.columns and p.startswith("LVAD")]
    tissue = {"DGC_core": set_score(X, DGC)[pts], "UTRN": X.loc["UTRN", pts], "SNTB1": X.loc["SNTB1", pts], "CAV3": X.loc["CAV3", pts]}
    rows = []
    for m in res["ME"].columns:
        for tn, tv in tissue.items():
            r, p = stats.spearmanr(res["ME"].loc[pts, m], tv)
            rows.append({"plasma_module": m, "tissue": tn, "rho": r, "p": p})
    df = pd.DataFrame(rows)
    df["fdr"] = bh(df.p)
    df = df.sort_values("p")
    save(df, "P06_plasma_tissue_bridge", index=False)
    b = df.iloc[0]
    return result("P06", "Plasma module eigengenes vs myocardial DGC (exploratory bridge)",
                  f"best {b.plasma_module} ~ {b.tissue} rho={b.rho:+.2f} (p={b.p:.2g}, FDR {b.fdr:.2g}); "
                  f"{int((df.fdr < 0.05).sum())} pairs FDR<0.05 of {len(df)}", float(b.p), f"{len(pts)} paired")


ALL = [p01_olink_wgcna, p02_olink_stability, p03_plasma_pathway_pls, p04_transfer_to_tissue, p05_consensus_wgcna, p06_bridge]
