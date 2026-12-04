"""Second round of fixes G01-G04 and the prediction-powered inference pilot G05.

G01 empirical-Bayes moderated t on the whole cardiomyocyte-referenced proteome (sarcomeric reference only), then the DGC family
G02 H2 plasma family restricted to the five pre-specified DGC proteins (module M3 moved to exploratory)
G03 within-HF graphical lasso stability with 80% subsampling without replacement (instead of bootstrap)
G04 sensitivity of H1a to the choice of cardiomyocyte reference proteins
G05 PPI pilot: tissue SGCE and CAV3 predicted from Olink module eigengenes, transferred to all HF patients with Olink
"""
import statsmodels.api as sm
import torch
from sklearn.covariance import GraphicalLasso, GraphicalLassoCV
from sklearn.linear_model import Ridge, RidgeCV
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from fixes import _plasma_table, ebayes
from gpu import DEVICE, T

SARCOMERE = ["TNNT2", "TNNI3", "MYL2", "MYL3", "MYBPC3"]
CM_WITH_CA = ["MYH7", "MYL2", "MYL3", "TNNT2", "TNNI3", "MYBPC3", "TTN", "RYR2", "ATP2A2", "PLN"]


def _per_cm(X, ref_genes):
    return X - X.loc[[g for g in ref_genes if g in X.index]].median(axis=0)


# ----------------------------------------------------------------------------- G01
def g01_limma_whole_proteome():
    X, meta = heart()
    Xn = _per_cm(X, SARCOMERE).drop(index=[g for g in SARCOMERE if g in X.index])
    r, d0 = ebayes(Xn.values, sm.add_constant(meta.is_HF.astype(float)).values)
    r.index = Xn.index
    r["fdr_proteome"] = bh(r.p)
    dg = r.loc[[g for g in DGC if g in r.index]].copy()
    dg["fdr_DGC_core"] = bh(dg.p)
    save(r.sort_values("p"), "G01_limma_perCM_proteome")
    save(dg.sort_values("p"), "G01_limma_perCM_DGC")
    sig = dg[dg.fdr_DGC_core < 0.05]
    return result("G01", "H1a: moderated t on the whole per-cardiomyocyte proteome (sarcomeric reference), BH within DGC core",
                  f"prior d0={d0:.1f} estimated from {len(r)} proteins; {len(sig)}/15 DGC q<0.05: "
                  + ", ".join(f"{g} {x.beta:+.2f} (q={x.fdr_DGC_core:.3f}; proteome q={x.fdr_proteome:.3f})" for g, x in sig.iterrows()),
                  float(dg.p.min()), "17 vs 9")


# ----------------------------------------------------------------------------- G02
def g02_plasma_family():
    E, meta = _plasma_table()
    prots = ["DAG1", "DMD", "DTNB", "NOS1", "SGCG"]
    hf = meta.index[meta.is_HF == 1]
    rows = []
    for g in prots:
        x = E.loc[g]
        d = pd.DataFrame({"x": x, "HF": meta.is_HF, "age": meta.age2, "BMI": meta.BMI2}).dropna()
        f = sm.OLS(d.x, sm.add_constant(d[["HF", "age", "BMI"]].astype(float))).fit()
        rows.append({"protein": g, "test": "HF_vs_ctrl", "beta": f.params["HF"], "p": f.pvalues["HF"], "n": len(d)})
        for t in ["NTproBNP_log", "sarcopenia", "handgrip", "psoas_density"]:
            d = pd.DataFrame({"x": x[hf], "y": meta.loc[hf, t], "age": meta.loc[hf, "age2"], "BMI": meta.loc[hf, "BMI2"],
                              "eGFR": meta.loc[hf, "eGFR"]}).dropna()
            f = sm.OLS(stats.zscore(d.y), sm.add_constant(pd.DataFrame({"x": stats.zscore(d.x), "age": d.age, "BMI": d.BMI, "eGFR": d.eGFR}))).fit()
            rows.append({"protein": g, "test": t, "beta": f.params["x"], "p": f.pvalues["x"], "n": len(d)})
    df = pd.DataFrame(rows)
    df["fdr_family"] = df.groupby("test").p.transform(bh)
    save(df, "G02_plasma_H2_family", index=False)
    sig = df[df.fdr_family < 0.05]
    return result("G02", "H2 restricted to the five pre-specified plasma DGC proteins (BH within each outcome)",
                  ", ".join(f"{r.protein}/{r.test} b={r.beta:+.2f} q={r.fdr_family:.2g} (n={r.n})" for r in sig.itertuples()),
                  float(df.p.min()), "70 HF + 16 ctrl")


# ----------------------------------------------------------------------------- G03
def g03_ggm_subsampling(n_sub=500, frac=0.8):
    X, meta = heart()
    hf = meta.index[meta.is_HF == 1]
    nodes = [g for g in DGC if g in X.index] + [g for g in GENE_SETS["Mito_OXPHOS"] if g in X.index][:8] + ["HSPG2", "LAMA2", "LAMB2", "AGRN"]
    nodes = [g for g in dict.fromkeys(nodes) if g in X.index]
    Z = stats.zscore(X.loc[nodes, hf].T.values, axis=0)
    alpha = GraphicalLassoCV(cv=4, max_iter=500).fit(Z).alpha_
    cnt = np.zeros((len(nodes), len(nodes)))
    ok = 0
    m = int(frac * len(Z))
    for _ in tqdm(range(n_sub), desc="G03 within-HF glasso, 80% subsamples"):
        s = RNG.choice(len(Z), m, replace=False)
        try:
            P = GraphicalLasso(alpha=alpha, max_iter=300).fit(stats.zscore(Z[s], axis=0)).precision_
        except Exception:
            continue
        pc = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
        cnt += np.abs(pc) > 0.02
        ok += 1
    freq = cnt / ok
    rows = [{"a": nodes[i], "b": nodes[j], "sub_freq": freq[i, j]} for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if freq[i, j] > 0]
    df = pd.DataFrame(rows).sort_values("sub_freq", ascending=False)
    save(df, "G03_within_HF_ggm_subsampling", index=False)
    st = df[df.sub_freq >= 0.8]
    mito = GENE_SETS["Mito_OXPHOS"]
    dd = st[st.a.isin(DGC) & st.b.isin(DGC)]
    dm = st[(st.a.isin(DGC) & st.b.isin(mito)) | (st.b.isin(DGC) & st.a.isin(mito))]
    return result("G03", f"Within-HF graphical lasso, {ok} subsamples of 80% without replacement",
                  f"stable (>=80%) DGC-DGC: {', '.join(f'{r.a}-{r.b}' for r in dd.itertuples()) or 'none'}; "
                  f"DGC-OXPHOS: {', '.join(f'{r.a}-{r.b}' for r in dm.itertuples()) or 'none'}", np.nan, f"{len(hf)} HF")


# ----------------------------------------------------------------------------- G04
def g04_reference_sensitivity():
    X, meta = heart()
    refs = {"sarcomere (primary)": SARCOMERE, "10 CM markers incl. ATP2A2/PLN (v4)": CM_WITH_CA,
            "TTN+MYBPC3+TNNT2": ["TTN", "MYBPC3", "TNNT2"], "no normalisation": []}
    rows = []
    for name, ref in refs.items():
        Xn = _per_cm(X, ref) if ref else X
        Xn = Xn.drop(index=[g for g in ref if g in Xn.index])
        r, _ = ebayes(Xn.values, sm.add_constant(meta.is_HF.astype(float)).values)
        r.index = Xn.index
        dg = r.loc[[g for g in DGC if g in r.index]].copy()
        dg["q"] = bh(dg.p)
        rows.append({"reference": name, **{g: f"{dg.loc[g, 'beta']:+.2f}{'*' if dg.loc[g, 'q'] < 0.05 else ''}" for g in dg.index},
                     "n_sig": int((dg.q < 0.05).sum())})
    df = pd.DataFrame(rows).set_index("reference")
    save(df, "G04_reference_sensitivity")
    return result("G04", "Sensitivity of H1a to the cardiomyocyte reference set",
                  "; ".join(f"{i}: {r.n_sig}/15 sig (UTRN {r.UTRN}, SNTB1 {r.SNTB1}, CAV3 {r.CAV3})" for i, r in df.iterrows()), np.nan, "17 vs 9")


# ----------------------------------------------------------------------------- G05 PPI pilot
def _resid(y, Z):
    Z1 = np.column_stack([np.ones(len(y)), Z])
    return y - Z1 @ np.linalg.lstsq(Z1, y, rcond=None)[0]


def g05_ppi_pilot(n_boot=20000):
    """Prediction-powered inference (Angelopoulos et al. 2023) for the association of a tissue protein with clinical traits.

    Labelled set: HF patients with MS and Olink (n=15). Unlabelled set: HF patients with Olink only.
    Predictor f: ridge regression of the tissue protein on Olink module eigengenes (deepSplit 3), pre-specified.
    Target: standardised slope of clinical trait on the tissue protein, adjusted for age, BMI and eGFR (Frisch-Waugh).
    PPI estimate = slope_unlabelled(f) + [slope_labelled(true) - slope_labelled(f_crossfit)]; bootstrap CI
    resampling labelled and unlabelled sets independently.
    """
    from plasma_net import olink_wgcna
    X, meta_h = heart()
    E, pm = _plasma_table()
    me = olink_wgcna()["ME"]
    hf_pl = [p for p in pm.index if pm.loc[p, "is_HF"] == 1]
    lab = [p for p in X.columns if p.startswith("LVAD") and p in me.index]
    unl = [p for p in hf_pl if p not in lab]
    ref = X.loc[SARCOMERE].median()
    rows = []
    for prot in ["SGCE", "CAV3"]:
        for scale in ["raw", "per_CM"]:
            ytis = (X.loc[prot] - (ref if scale == "per_CM" else 0))[lab].values.astype(float)
            A_l, A_u = me.loc[lab].values, me.loc[unl].values
            mu, sd = A_l.mean(0), A_l.std(0) + 1e-9
            alpha = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit((A_l - mu) / sd, ytis).alpha_
            # cross-fitted predictions on the labelled set (leave-one-out), full-fit predictions for the unlabelled set
            f_l = np.zeros(len(lab))
            for i in range(len(lab)):
                tr = np.arange(len(lab)) != i
                m_, s_ = A_l[tr].mean(0), A_l[tr].std(0) + 1e-9
                f_l[i] = Ridge(alpha=alpha).fit((A_l[tr] - m_) / s_, ytis[tr]).predict(((A_l[i] - m_) / s_)[None])[0]
            f_u = Ridge(alpha=alpha).fit((A_l - mu) / sd, ytis).predict((A_u - mu) / sd)
            q2 = 1 - ((ytis - f_l) ** 2).sum() / ((ytis - ytis.mean()) ** 2).sum()
            for t in ["NTproBNP_log", "sarcopenia", "handgrip", "psoas_density"]:
                cov_cols = ["age2", "BMI2", "eGFR"]
                L = pd.DataFrame({"y": pm.loc[lab, t].values, "z": ytis, "f": f_l}, index=lab).join(pm.loc[lab, cov_cols]).dropna()
                U = pd.DataFrame({"y": pm.loc[unl, t].values, "f": f_u}, index=unl).join(pm.loc[unl, cov_cols]).dropna()
                if len(L) < 8 or len(U) < 10:
                    continue

                def slope(y, x, Z):
                    ry, rx = _resid(y, Z), _resid(x, Z)
                    return (rx @ ry) / (rx @ rx) * (np.std(rx) / np.std(ry))

                Zl, Zu = L[cov_cols].values, U[cov_cols].values
                th_lab = slope(L.y.values, L.z.values, Zl)
                th_ppi = slope(U.y.values, U.f.values, Zu) + (th_lab - slope(L.y.values, L.f.values, Zl))
                bl = np.array([RNG.choice(len(L), len(L)) for _ in range(n_boot)])
                bu = np.array([RNG.choice(len(U), len(U)) for _ in range(n_boot)])
                bs_lab, bs_ppi = np.empty(n_boot), np.empty(n_boot)
                Ly, Lz, Lf, Uy, Uf = L.y.values, L.z.values, L.f.values, U.y.values, U.f.values
                for b in tqdm(range(n_boot), desc=f"G05 {prot}/{scale}/{t}", leave=False):
                    i, j = bl[b], bu[b]
                    try:
                        sl = slope(Ly[i], Lz[i], Zl[i])
                        bs_lab[b] = sl
                        bs_ppi[b] = slope(Uy[j], Uf[j], Zu[j]) + (sl - slope(Ly[i], Lf[i], Zl[i]))
                    except Exception:
                        bs_lab[b] = bs_ppi[b] = np.nan
                ci_l = np.nanpercentile(bs_lab, [2.5, 97.5]); ci_p = np.nanpercentile(bs_ppi, [2.5, 97.5])
                p_l = 2 * min(np.nanmean(bs_lab <= 0), np.nanmean(bs_lab >= 0))
                p_p = 2 * min(np.nanmean(bs_ppi <= 0), np.nanmean(bs_ppi >= 0))
                rows.append({"protein": prot, "scale": scale, "trait": t, "Q2_crossfit": q2, "n_labelled": len(L), "n_unlabelled": len(U),
                             "beta_labelled_only": th_lab, "ci_lab_low": ci_l[0], "ci_lab_high": ci_l[1], "p_lab": max(p_l, 1 / n_boot),
                             "beta_PPI": th_ppi, "ci_ppi_low": ci_p[0], "ci_ppi_high": ci_p[1], "p_PPI": max(p_p, 1 / n_boot),
                             "CI_width_ratio": (ci_p[1] - ci_p[0]) / (ci_l[1] - ci_l[0])})
    df = pd.DataFrame(rows)
    df["fdr_PPI"] = df.groupby(["protein", "scale"]).p_PPI.transform(bh)
    save(df, "G05_PPI_pilot", index=False)
    best = df.sort_values("p_PPI").head(4)
    return result("G05", "Prediction-powered inference pilot (tissue SGCE/CAV3 from plasma module eigengenes)",
                  f"labelled n={df.n_labelled.max()}, unlabelled n={df.n_unlabelled.max()}; median CI width PPI/labelled-only="
                  f"{df.CI_width_ratio.median():.2f}; top: " + "; ".join(
                      f"{r.protein}({r.scale})~{r.trait}: PPI b={r.beta_PPI:+.2f} [{r.ci_ppi_low:+.2f},{r.ci_ppi_high:+.2f}] q={r.fdr_PPI:.2g} "
                      f"vs labelled-only {r.beta_labelled_only:+.2f} [{r.ci_lab_low:+.2f},{r.ci_lab_high:+.2f}] (Q2={r.Q2_crossfit:.2f})"
                      for r in best.itertuples()), float(df.p_PPI.min()), "HF")


ALL = [g01_limma_whole_proteome, g02_plasma_family, g03_ggm_subsampling, g04_reference_sensitivity, g05_ppi_pilot]
