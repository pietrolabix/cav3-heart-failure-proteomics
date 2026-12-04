"""Deepening analyses D01-D06 for the manuscript: cell composition, confounder adjustment, module and edge
stability (GPU bootstraps), DGC-mitochondria-cardiolipin coupling, circulating DGC fragments."""
import statsmodels.api as sm
import torch
from sklearn.covariance import GraphicalLasso
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from gpu import DEVICE, T, signed_tom_gpu
from network import dgc_modules, heart_wgcna, lipid_matrix

MARKERS = {
    "cardiomyocyte": ["MYH7", "MYL2", "MYL3", "TNNT2", "TNNI3", "MYBPC3", "TTN", "RYR2", "ATP2A2", "PLN"],
    "fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "POSTN", "FBLN1", "PDGFRA"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "CD36", "AQP1", "FABP4"],
    "adipocyte": ["PLIN1", "ADIPOQ", "LIPE", "PLIN4"],
    "immune": ["PTPRC", "CD163", "S100A8", "S100A9", "MRC1"],
    "smooth_muscle": ["MYH11", "CNN1", "TAGLN", "DES"],
}


def composition(X):
    return pd.DataFrame({k: set_score(X, v) for k, v in MARKERS.items()})


def _ols(y, cols):
    m = sm.OLS(np.asarray(y, float), sm.add_constant(pd.DataFrame(cols).astype(float))).fit()
    return m


# ----------------------------------------------------------------------------- D01
def d01_composition():
    X, meta = heart()
    C = composition(X)
    save(C, "D01_cell_composition_scores")
    rows = []
    for k in C.columns:
        a, b = C.loc[meta.is_HF == 1, k], C.loc[meta.is_HF == 0, k]
        rows.append({"cell_type": k, "HF_minus_donor": a.mean() - b.mean(), "p_mwu": stats.mannwhitneyu(a, b).pvalue,
                     "rho_logmass": stats.spearmanr(C[k], meta.log_mass)[0]})
    comp = pd.DataFrame(rows).set_index("cell_type")
    comp["fdr"] = bh(comp.p_mwu)
    save(comp, "D01_composition_HF_vs_donor")
    res = heart_wgcna()
    dgm = dgc_modules(res, top=2)
    targets = {f"{m}_ME": res["ME"][m] for m in dgm}
    for g in ["UTRN", "SNTB1", "SNTB2", "SSPN", "SGCA", "SGCB", "SGCD", "CAV3", "DMD", "DAG1"]:
        targets[g] = X.loc[g]
    adj = []
    for name, y in targets.items():
        for label, cov in [("raw", {}), ("mass", {"log_mass": meta.log_mass}),
                           ("mass+CM", {"log_mass": meta.log_mass, "cardiomyocyte": C.cardiomyocyte}),
                           ("mass+CM+fibro+adipo", {"log_mass": meta.log_mass, "cardiomyocyte": C.cardiomyocyte,
                                                    "fibroblast": C.fibroblast, "adipocyte": C.adipocyte})]:
            m = _ols(y, {"is_HF": meta.is_HF, **cov})
            adj.append({"target": name, "model": label, "HF_beta": m.params["is_HF"], "p": m.pvalues["is_HF"]})
    adj = pd.DataFrame(adj)
    save(adj, "D01_adjusted_HF_effects", index=False)
    wide = adj.pivot(index="target", columns="model", values="p")
    robust = wide.index[(wide < 0.05).all(axis=1)].tolist()
    return result("D01", "Cell-composition scores and composition/biopsy-mass-adjusted HF effects",
                  "composition HF-donor: " + ", ".join(f"{k} {r.HF_minus_donor:+.2f} (FDR {r.fdr:.2g})" for k, r in comp.iterrows())
                  + f"; HF effect robust to mass + cardiomyocyte + fibroblast + adipocyte adjustment: {', '.join(robust)}",
                  np.nan, "17 vs 9")


# ----------------------------------------------------------------------------- D02
def d02_adjusted_module_trait():
    X, meta = heart()
    C = composition(X)
    res = heart_wgcna()
    rows = []
    for m in res["ME"].columns:
        y = res["ME"][m]
        f0 = _ols(y, {"is_HF": meta.is_HF})
        f1 = _ols(y, {"is_HF": meta.is_HF, "log_mass": meta.log_mass, "cardiomyocyte": C.cardiomyocyte})
        hf = meta.is_HF == 1
        r_bnp = stats.spearmanr(y[hf], meta.NTproBNP_log[hf], nan_policy="omit")
        rows.append({"module": m, "size": int((res["labels"] == int(m[1:])).sum()), "HF_beta": f0.params["is_HF"], "p": f0.pvalues["is_HF"],
                     "HF_beta_adj": f1.params["is_HF"], "p_adj": f1.pvalues["is_HF"],
                     "rho_NTproBNP_HF": r_bnp[0], "p_NTproBNP_HF": r_bnp[1],
                     "DGC_members": ",".join(g for g in DGC if res["labels"].get(g, 0) == int(m[1:]))})
    df = pd.DataFrame(rows)
    df["fdr"] = bh(df.p); df["fdr_adj"] = bh(df.p_adj); df["fdr_NTproBNP"] = bh(df.p_NTproBNP_HF)
    df = df.sort_values("p_adj")
    save(df, "D02_adjusted_module_trait", index=False)
    dgm = dgc_modules(res, top=1)[0]
    d = df.set_index("module").loc[dgm]
    return result("D02", "Module-trait associations adjusted for biopsy mass and cardiomyocyte content",
                  f"{int((df.fdr < 0.05).sum())} modules HF-associated (FDR<0.05), {int((df.fdr_adj < 0.05).sum())} after adjustment; "
                  f"{dgm}: beta {d.HF_beta:+.2f} -> {d.HF_beta_adj:+.2f} (adj FDR {d.fdr_adj:.2g}), NT-proBNP rho={d.rho_NTproBNP_HF:+.2f} (p={d.p_NTproBNP_HF:.2g})",
                  float(d.p_adj), "26")


# ----------------------------------------------------------------------------- D03
def d03_module_stability(n_boot=50, frac=0.8):
    from dynamicTreeCut import cutreeHybrid
    X, meta = heart()
    res = heart_wgcna()
    dgm = dgc_modules(res, top=1)[0]
    lab = res["labels"]
    m4 = lab.index[lab == int(dgm[1:])]
    hubs = res["kME"].loc[m4, dgm].sort_values(ascending=False).index[:20]
    focus = list(dict.fromkeys([g for g in DGC if lab.get(g, 0) == int(dgm[1:])] + list(hubs)))
    genes = list(X.index)
    fi = [genes.index(g) for g in focus]
    m4i = np.array([genes.index(g) for g in m4])
    hf_idx, dn_idx = np.where(meta.is_HF == 1)[0], np.where(meta.is_HF == 0)[0]
    co = np.zeros((len(focus), len(focus)))
    jac = []
    for _ in tqdm(range(n_boot), desc="D03 WGCNA bootstraps (GPU TOM)"):
        b = np.concatenate([RNG.choice(hf_idx, int(frac * len(hf_idx)), replace=False),
                            RNG.choice(dn_idx, int(frac * len(dn_idx)), replace=False)])
        E = X.values[:, b]
        _, tom = signed_tom_gpu(E, res["beta"])
        dist = np.clip(1 - tom, 0, 1)
        np.fill_diagonal(dist, 0)
        link = linkage(squareform((dist + dist.T) / 2, checks=False), "average")
        lb = np.asarray(cutreeHybrid(link, dist, minClusterSize=20, deepSplit=2, pamStage=False, verbose=0)["labels"]).astype(int)
        f = lb[fi]
        co += (f[:, None] == f[None, :]) & (f[:, None] > 0)
        best = 0
        for m in set(lb[m4i]) - {0}:
            s = set(np.where(lb == m)[0]); best = max(best, len(s & set(m4i)) / len(s | set(m4i)))
        jac.append(best)
    co /= n_boot
    cdf = pd.DataFrame(co, index=focus, columns=focus)
    save(cdf, "D03_coassignment_frequency")
    dg = [g for g in focus if g in DGC]
    iu = np.triu_indices(len(dg), 1)
    dgc_co = cdf.loc[dg, dg].values[iu].mean()
    return result("D03", f"Bootstrap stability of the DGC module {dgm} ({n_boot} GPU-TOM 80% subsamples without replacement)",
                  f"median best-match Jaccard with {dgm}={np.median(jac):.2f} (IQR {np.percentile(jac, 25):.2f}-{np.percentile(jac, 75):.2f}); "
                  f"mean pairwise co-assignment of its DGC members ({', '.join(dg)})={dgc_co:.2f}", np.nan, "26")


# ----------------------------------------------------------------------------- D04
def d04_mito_cardiolipin(n_boot=10000):
    X, meta = heart()
    C = composition(X)
    res = heart_wgcna()
    dgm = dgc_modules(res, top=1)[0]
    hf = meta.index[meta.is_HF == 1]
    me = res["ME"][dgm]
    ox = set_score(X, GENE_SETS["Mito_OXPHOS"])
    L = D.lipids("miesienSerc").clip(lower=0)
    nm = pd.Series(L.index, index=L.index)
    cl = nm[nm.str.match(r"^CL ")].index
    tl = nm[nm == "CL 18:2_18:2_18:2_18:2"].index
    lip = pd.DataFrame({"TLCL_fraction": L.loc[tl].sum() / L.loc[cl].sum(), "log2_total_CL": np.log2(L.loc[cl].sum())})
    pairs = {"DGC_ME~OXPHOS": (me, ox), "DGC_ME~TLCL_fraction": (me, lip.TLCL_fraction), "OXPHOS~TLCL_fraction": (ox, lip.TLCL_fraction),
             "DGC_ME~log2_total_CL": (me, lip.log2_total_CL), "UTRN~OXPHOS": (X.loc["UTRN"], ox), "CAV3~OXPHOS": (X.loc["CAV3"], ox)}
    rows = []
    for name, (a, b) in tqdm(pairs.items(), desc="D04 coupling"):
        pts = [p for p in hf if p in a.index and p in b.index and not np.isnan(b.get(p, np.nan))]
        av, bv = a[pts].values, b[pts].values
        r, p = stats.spearmanr(av, bv)
        # partial correlation controlling cardiomyocyte content (rank residuals)
        cm = C.loc[pts, "cardiomyocyte"].values
        ra, rb, rc = (stats.rankdata(v) for v in (av, bv, cm))
        res_a = ra - np.polyval(np.polyfit(rc, ra, 1), rc)
        res_b = rb - np.polyval(np.polyfit(rc, rb, 1), rc)
        rp, pp = stats.pearsonr(res_a, res_b)
        idx = torch.as_tensor(np.vstack([RNG.choice(len(pts), len(pts)) for _ in range(n_boot)]), device=DEVICE)
        A_, B_ = T(ra)[idx], T(rb)[idx]
        A_ = A_ - A_.mean(1, keepdim=True); B_ = B_ - B_.mean(1, keepdim=True)
        rb_ = ((A_ * B_).sum(1) / (A_.norm(dim=1) * B_.norm(dim=1)).clamp_min(1e-9)).cpu().numpy()
        rows.append({"pair": name, "n": len(pts), "rho": r, "p": p, "boot_ci_low": np.nanpercentile(rb_, 2.5),
                     "boot_ci_high": np.nanpercentile(rb_, 97.5), "partial_rho_CM": rp, "p_partial": pp})
    df = pd.DataFrame(rows).set_index("pair")
    save(df, "D04_mito_cardiolipin_coupling")
    return result("D04", "DGC-mitochondria-cardiolipin coupling within HF (bootstrap CIs, cardiomyocyte-adjusted)",
                  "; ".join(f"{i}: rho={r.rho:+.2f} [{r.boot_ci_low:+.2f},{r.boot_ci_high:+.2f}] p={r.p:.2g}, partial={r.partial_rho_CM:+.2f} (p={r.p_partial:.2g})"
                            for i, r in df.iterrows()), float(df.p.min()), f"{len(hf)} HF")


# ----------------------------------------------------------------------------- D05
def d05_ggm_stability(n_boot=200):
    X, meta = heart()
    edges = pd.read_csv(os.path.join(OUT, "M04_ggm_edges.csv"))
    nodes = sorted(set(edges.a) | set(edges.b))
    Z = stats.zscore(X.loc[nodes].T.values, axis=0)
    alpha = 0.215
    cnt = np.zeros((len(nodes), len(nodes)))
    sign = np.zeros_like(cnt)
    ok = 0
    for _ in tqdm(range(n_boot), desc="D05 glasso bootstraps"):
        b = RNG.choice(len(Z), len(Z))
        Zb = stats.zscore(Z[b], axis=0)
        Zb = np.nan_to_num(Zb)
        try:
            P = GraphicalLasso(alpha=alpha, max_iter=300).fit(Zb).precision_
        except Exception:
            continue
        pc = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
        np.fill_diagonal(pc, 0)
        cnt += np.abs(pc) > 0.02
        sign += np.sign(pc) * (np.abs(pc) > 0.02)
        ok += 1
    freq = pd.DataFrame(cnt / ok, index=nodes, columns=nodes)
    rows = []
    for e in edges.itertuples():
        rows.append({"a": e.a, "b": e.b, "partial_r": e.partial_r, "boot_freq": freq.loc[e.a, e.b],
                     "type": "DGC-DGC" if e.a in DGC and e.b in DGC else ("DGC-OXPHOS" if (e.a in DGC and e.b in GENE_SETS["Mito_OXPHOS"]) or (e.b in DGC and e.a in GENE_SETS["Mito_OXPHOS"]) else "other")})
    df = pd.DataFrame(rows).sort_values("boot_freq", ascending=False)
    save(df, "D05_ggm_edge_stability", index=False)
    s = df.groupby("type").boot_freq.median()
    stable = df[(df.boot_freq >= 0.8) & (df.type != "other")]
    return result("D05", f"Graphical-lasso edge stability ({ok} bootstraps)",
                  "median edge frequency: " + ", ".join(f"{k} {v:.2f}" for k, v in s.items())
                  + f"; stable (>=80%) DGC edges: " + ", ".join(f"{r.a}-{r.b}" for r in stable.itertuples()), np.nan, "26")


# ----------------------------------------------------------------------------- D06
def d06_plasma_axis():
    O = D.olink()
    clin = D.clinical()
    hf = [i for i in O.index if i.startswith("LVAD")]
    ct = [i for i in O.index if i.startswith("K")]
    rows = []
    for g in tqdm(OLINK_DGC, desc="D06 plasma DGC"):
        if g not in O.columns:
            continue
        a, b = O.loc[hf, g].dropna(), O.loc[ct, g].dropna()
        row = {"protein": g, "NPX_HF": a.mean(), "NPX_ctrl": b.mean(), "diff": a.mean() - b.mean(),
               "p_mwu": stats.mannwhitneyu(a, b).pvalue}
        for t in ["NTproBNP", "Sarcopenia index", "HGT", "PMD"]:
            d = pd.DataFrame({"x": O.loc[hf, g], "y": clin.reindex(hf)[t], "age": clin.reindex(hf)["age"],
                              "BMI": clin.reindex(hf)["BMI"]}).dropna()
            if t == "NTproBNP":
                d["y"] = np.log10(d.y)
            m = sm.OLS(stats.zscore(d.y), sm.add_constant(pd.DataFrame({"x": stats.zscore(d.x), "age": d.age, "BMI": d.BMI}))).fit()
            row[f"beta_{t}_adj"] = m.params["x"]; row[f"p_{t}_adj"] = m.pvalues["x"]; row[f"n_{t}"] = len(d)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("protein")
    df["fdr_group"] = bh(df.p_mwu)
    for t in ["NTproBNP", "Sarcopenia index", "HGT", "PMD"]:
        df[f"fdr_{t}_adj"] = bh(df[f"p_{t}_adj"])
    save(df, "D06_plasma_dgc_adjusted")
    sig = df[df.fdr_group < 0.05]
    return result("D06", "Circulating DGC fragments: HF vs controls and age/BMI-adjusted clinical associations",
                  "HF vs control FDR<0.05: " + ", ".join(f"{g} {r['diff']:+.2f}" for g, r in sig.iterrows())
                  + "; adjusted: " + "; ".join(f"{g}: NT-proBNP b={r.beta_NTproBNP_adj:+.2f} (FDR {r.fdr_NTproBNP_adj:.2g}), sarcopenia b={r['beta_Sarcopenia index_adj']:+.2f} (FDR {r['fdr_Sarcopenia index_adj']:.2g}), HGT b={r.beta_HGT_adj:+.2f} (FDR {r.fdr_HGT_adj:.2g})"
                                           for g, r in df.loc[["DAG1", "DMD", "NOS1", "DTNB"]].iterrows()),
                  float(df.p_mwu.min()), f"{len(hf)} HF vs {len(ct)} controls")


ALL = [d01_composition, d02_adjusted_module_trait, d03_module_stability, d04_mito_cardiolipin, d05_ggm_stability, d06_plasma_axis]


# ----------------------------------------------------------------------------- D07
BLOOD = ["APOA1", "APOB", "FGA", "FGB", "FGG", "HP", "SERPINA1", "A2M", "C3", "IGHG1", "IGKC"]


def d07_blood_content():
    """Adjust tissue DGC effects for blood/plasma-protein content of the biopsy and re-test within-HF couplings."""
    X, meta = heart()
    C = composition(X)
    blood = set_score(X, BLOOD)
    rows = []
    for g in tqdm(["UTRN", "SNTB1", "SNTB2", "SSPN", "SGCA", "SGCB", "SGCD", "CAV3", "DMD", "DAG1"], desc="D07 blood-adjusted"):
        Z = pd.DataFrame({"is_HF": meta.is_HF, "log_mass": meta.log_mass, "cardiomyocyte": C.cardiomyocyte,
                          "fibroblast": C.fibroblast, "adipocyte": C.adipocyte, "blood": blood}).astype(float)
        f = sm.OLS(X.loc[g].values, sm.add_constant(Z)).fit()
        rows.append({"gene": g, "HF_beta": f.params["is_HF"], "p": f.pvalues["is_HF"]})
    df = pd.DataFrame(rows).set_index("gene")
    save(df, "D07_blood_adjusted_HF_effects")
    hf = meta.index[meta.is_HF == 1]
    r_dgc_blood = stats.spearmanr(set_score(X, DGC)[hf], blood[hf])
    return result("D07", "Blood/plasma-protein content of biopsies as a confounder",
                  f"blood score HF-donor {blood[meta.is_HF == 1].mean() - blood[meta.is_HF == 0].mean():+.2f}; within HF DGC score ~ blood "
                  f"rho={r_dgc_blood[0]:+.2f} (p={r_dgc_blood[1]:.2g}); HF effects adjusted for mass+composition+blood: "
                  + ", ".join(f"{g} {r.HF_beta:+.2f} (p={r.p:.2g})" for g, r in df.iterrows()), float(df.p.min()), "17 vs 9")


ALL.append(d07_blood_content)
