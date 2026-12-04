"""Methodological fixes F01-F08: limma-style empirical-Bayes tests, exact and Freedman-Lane permutation tests of the
pre-specified DGC set, renal-function-adjusted plasma models, removal of the global Olink axis, within-HF networks,
cardiomyocyte-referenced normalisation, an imputation-tail check and bootstrap confidence intervals (all GPU)."""
import itertools

import statsmodels.api as sm
import torch
from scipy.special import digamma, polygamma
from sklearn.covariance import GraphicalLassoCV, GraphicalLasso
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from deep import BLOOD, MARKERS, composition
from gpu import DEVICE, DT, T


# ----------------------------------------------------------------------------- empirical Bayes (Smyth 2004)
def _trigamma_inv(x):
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = polygamma(1, y)
        dif = tri * (1 - tri / x) / polygamma(2, y)
        y = y + dif
        if np.max(np.abs(dif / y)) < 1e-8:
            break
    return y


def ebayes(Y, design, coef=1):
    """Moderated t for column `coef` of `design` (n x p) for every row of Y (genes x n)."""
    Xd = np.asarray(design, float)
    n, p = Xd.shape
    XtXi = np.linalg.inv(Xd.T @ Xd)
    B = Y @ Xd @ XtXi
    res = Y - B @ Xd.T
    d = n - p
    s2 = (res ** 2).sum(1) / d
    z = np.log(s2)
    e = z - digamma(d / 2) + np.log(d / 2)
    v = np.var(e, ddof=1) - polygamma(1, d / 2)
    d0 = 2 * _trigamma_inv(v) if v > 0 else np.inf
    s02 = np.exp(e.mean() + digamma(d0 / 2) - np.log(d0 / 2)) if np.isfinite(d0) else np.exp(e.mean())
    s2post = (d0 * s02 + d * s2) / (d0 + d) if np.isfinite(d0) else np.full_like(s2, s02)
    se = np.sqrt(s2post * XtXi[coef, coef])
    t = B[:, coef] / se
    df = d + (d0 if np.isfinite(d0) else 1e6)
    pv = 2 * stats.t.sf(np.abs(t), df)
    return pd.DataFrame({"beta": B[:, coef], "t_mod": t, "p": pv}), d0


def _covs(X, meta):
    C = composition(X)
    return pd.DataFrame({"log_mass": meta.log_mass, "cardiomyocyte": C.cardiomyocyte, "fibroblast": C.fibroblast,
                         "adipocyte": C.adipocyte, "blood": set_score(X, BLOOD)})


# ----------------------------------------------------------------------------- F01
def f01_limma():
    X, meta = heart()
    cov = _covs(X, meta)
    designs = {"unadjusted": ["is_HF"], "mass+composition": ["is_HF", "log_mass", "cardiomyocyte", "fibroblast", "adipocyte"],
               "mass+composition+blood": ["is_HF", "log_mass", "cardiomyocyte", "fibroblast", "adipocyte", "blood"]}
    full = pd.concat([meta[["is_HF"]].astype(float), cov], axis=1)
    out, notes = [], []
    dg = [g for g in DGC if g in X.index]
    for name, cols in tqdm(designs.items(), desc="F01 limma designs"):
        Dm = sm.add_constant(full[cols]).values
        r, d0 = ebayes(X.values, Dm, coef=1)
        r.index = X.index
        r["fdr_proteome"] = bh(r.p)
        sub = r.loc[dg].copy()
        sub["fdr_DGC_core"] = bh(sub.p)
        sub["design"] = name
        out.append(sub)
        notes.append(f"{name} (d0={d0:.1f}, {int((r.fdr_proteome < 0.05).sum())} proteome-wide hits): "
                     + ", ".join(f"{g} q={x.fdr_DGC_core:.3f}" for g, x in sub.sort_values("p").iterrows() if x.fdr_DGC_core < 0.1))
    df = pd.concat(out)
    save(df, "F01_limma_DGC")
    return result("F01", "limma-style empirical-Bayes moderated t (DGC-core family BH)", "; ".join(notes),
                  float(df[df.design == "mass+composition+blood"].p.min()), "17 vs 9")


# ----------------------------------------------------------------------------- F02
def f02_set_permutation(n_fl=1_000_000, chunk=50_000):
    """Primary set-level test: mean row-z DGC-core score, exact sample-label permutation (all C(26,9) splits) and
    Freedman-Lane permutation for the covariate-adjusted model."""
    X, meta = heart()
    s = set_score(X, DGC).values
    y = meta.is_HF.values.astype(int)
    n, k = len(y), int((y == 0).sum())
    obs = s[y == 1].mean() - s[y == 0].mean()
    st = T(s)
    tot = st.sum()
    combos = itertools.combinations(range(n), k)
    exceed = total = 0
    pbar = tqdm(total=int(np.round(np.exp(sum(np.log(range(n - k + 1, n + 1))) - sum(np.log(range(1, k + 1)))))), desc="F02 exact enumeration")
    while True:
        block = list(itertools.islice(combos, 200_000))
        if not block:
            break
        idx = torch.as_tensor(np.array(block), device=DEVICE)
        dn = st[idx].sum(1)
        diff = (tot - dn) / (n - k) - dn / k
        exceed += int((diff.abs() >= abs(obs) - 1e-9).sum().item())
        total += len(block)
        pbar.update(len(block))
    pbar.close()
    p_exact = exceed / total
    # Freedman-Lane with covariates
    cov = _covs(X, meta)
    Z = sm.add_constant(cov).values
    Xf = np.column_stack([Z, y])
    fitted_r = Z @ np.linalg.lstsq(Z, s, rcond=None)[0]
    res_r = s - fitted_r
    XtXi = np.linalg.inv(Xf.T @ Xf)

    def tstat(Yb):
        Yb = T(Yb)
        Xt, Xi = T(Xf), T(XtXi)
        B = Yb @ Xt @ Xi
        r = Yb - B @ Xt.T
        s2 = (r ** 2).sum(1) / (n - Xf.shape[1])
        return (B[:, -1] / torch.sqrt(s2 * Xi[-1, -1])).cpu().numpy()

    t_obs = tstat(s[None])[0]
    ex = 0
    for _ in tqdm(range(n_fl // chunk), desc=f"F02 Freedman-Lane {n_fl:,} perms"):
        P = np.stack([RNG.permutation(n) for _ in range(chunk)])
        ex += int((np.abs(tstat(fitted_r[None] + res_r[P])) >= abs(t_obs)).sum())
    p_fl = (ex + 1) / (n_fl + 1)
    save(pd.DataFrame([{"score_diff": obs, "p_exact_all_splits": p_exact, "n_splits": total, "t_adjusted": t_obs,
                        "p_freedman_lane": p_fl, "n_perm_fl": n_fl}]), "F02_DGC_set_permutation", index=False)
    return result("F02", "Pre-specified self-contained DGC-core set test (exact enumeration; Freedman-Lane adjusted)",
                  f"score diff {obs:+.2f}; exact p over all {total:,} label splits = {p_exact:.2e}; adjusted for mass+composition+blood "
                  f"t={t_obs:+.2f}, Freedman-Lane p={p_fl:.2e} ({n_fl:,} perms)", p_fl, "17 vs 9")


# ----------------------------------------------------------------------------- F03
def _plasma_table():
    from plasma_net import olink_frame
    E, meta = olink_frame()
    k = pd.read_excel(os.path.join(D.DOWNLOADS, "lvad_serum2_scalony_POPRAWIONY.xlsx"), sheet_name="probki")
    k["patient"] = k.probka.map(D._norm_id)
    k = k.set_index("patient")
    meta = meta.join(k[["wiek", "plec", "kreatynina", "BMI_kontroli", "ARNI", "MRA"]])
    meta["age2"] = meta.wiek
    meta["BMI2"] = meta.BMI.fillna(meta.BMI_kontroli)
    scr = meta.kreatynina
    meta["eGFR"] = 142 * np.minimum(scr / 0.9, 1) ** -0.302 * np.maximum(scr / 0.9, 1) ** -1.2 * 0.9938 ** meta.age2
    return E, meta


def f03_plasma_adjusted():
    E, meta = _plasma_table()
    from plasma_net import olink_wgcna
    me3 = olink_wgcna()["ME"]["M3"]
    feats = {g: E.loc[g] for g in ["DAG1", "DMD", "DTNB", "NOS1", "SGCG"]}
    feats["M3_eigengene"] = me3
    # global-axis-removed versions (first PC of all assays regressed out)
    pc1 = PCA(1).fit_transform(stats.zscore(E.T.values, axis=0)).ravel()
    rows = []
    for name, v in tqdm(feats.items(), desc="F03 plasma models"):
        for variant in ["raw", "PC1_removed"]:
            x = v.values.astype(float)
            if variant == "PC1_removed":
                x = x - np.polyval(np.polyfit(pc1, x, 1), pc1)
            x = pd.Series(x, index=E.columns)
            d = pd.DataFrame({"x": x, "HF": meta.is_HF, "age": meta.age2, "BMI": meta.BMI2}).dropna()
            f = sm.OLS(d.x, sm.add_constant(d[["HF", "age", "BMI"]].astype(float))).fit()
            rows.append({"feature": name, "variant": variant, "test": "HF_vs_ctrl (age,BMI)", "beta": f.params["HF"], "p": f.pvalues["HF"], "n": len(d)})
            hf = meta.index[meta.is_HF == 1]
            for t in ["NTproBNP_log", "sarcopenia", "handgrip", "psoas_density"]:
                d = pd.DataFrame({"x": x[hf], "y": meta.loc[hf, t], "age": meta.loc[hf, "age2"], "BMI": meta.loc[hf, "BMI2"],
                                  "eGFR": meta.loc[hf, "eGFR"]}).dropna()
                f = sm.OLS(stats.zscore(d.y), sm.add_constant(pd.DataFrame({"x": stats.zscore(d.x), "age": d.age, "BMI": d.BMI, "eGFR": d.eGFR}))).fit()
                rows.append({"feature": name, "variant": variant, "test": f"{t} (age,BMI,eGFR)", "beta": f.params["x"], "p": f.pvalues["x"], "n": len(d)})
    df = pd.DataFrame(rows)
    df["fdr_family"] = df.groupby(["variant", "test"]).p.transform(bh)
    save(df, "F03_plasma_adjusted", index=False)
    raw = df[df.variant == "raw"]
    sig = raw[raw.fdr_family < 0.05]
    pc = df[df.variant == "PC1_removed"].set_index(["feature", "test"])
    keep = [f"{r.feature}/{r.test.split(' ')[0]}" for r in sig.itertuples() if pc.loc[(r.feature, r.test), "fdr_family"] < 0.05]
    return result("F03", "Plasma DGC fragments with age/BMI (and eGFR within HF) adjustment; global Olink axis removed as sensitivity",
                  "FDR<0.05: " + ", ".join(f"{r.feature}/{r.test.split(' ')[0]} b={r.beta:+.2f} q={r.fdr_family:.3g}" for r in sig.itertuples())
                  + f"; still significant after removing global PC1: {', '.join(keep)}", float(raw.p.min()), "70 HF + 16 ctrl")


# ----------------------------------------------------------------------------- F04
def f04_within_hf_ggm(n_boot=300):
    X, meta = heart()
    hf = meta.index[meta.is_HF == 1]
    nodes = [g for g in DGC if g in X.index] + [g for g in GENE_SETS["Mito_OXPHOS"] if g in X.index][:8] + ["HSPG2", "LAMA2", "LAMB2", "AGRN"]
    nodes = [g for g in dict.fromkeys(nodes) if g in X.index]
    Z = stats.zscore(X.loc[nodes, hf].T.values, axis=0)
    gl = GraphicalLassoCV(cv=4, max_iter=500).fit(Z)
    cnt = np.zeros((len(nodes), len(nodes)))
    ok = 0
    for _ in tqdm(range(n_boot), desc="F04 within-HF glasso bootstraps"):
        b = RNG.choice(len(Z), len(Z))
        try:
            P = GraphicalLasso(alpha=gl.alpha_, max_iter=300).fit(np.nan_to_num(stats.zscore(Z[b], axis=0))).precision_
        except Exception:
            continue
        pc = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
        cnt += np.abs(pc) > 0.02
        ok += 1
    P = gl.precision_
    pc = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
    rows = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if abs(pc[i, j]) > 0.02:
                rows.append({"a": nodes[i], "b": nodes[j], "partial_r": pc[i, j], "boot_freq": cnt[i, j] / ok})
    df = pd.DataFrame(rows).sort_values("boot_freq", ascending=False)
    save(df, "F04_within_HF_ggm", index=False)
    st = df[df.boot_freq >= 0.8]
    dm = st[(st.a.isin(DGC) & st.b.isin(GENE_SETS["Mito_OXPHOS"])) | (st.b.isin(DGC) & st.a.isin(GENE_SETS["Mito_OXPHOS"]))]
    dd = st[st.a.isin(DGC) & st.b.isin(DGC)]
    return result("F04", f"Graphical lasso within HF only ({ok} bootstraps)",
                  f"{len(df)} edges; stable (>=80%) DGC-DGC: {', '.join(f'{r.a}-{r.b}' for r in dd.itertuples()) or 'none'}; "
                  f"stable DGC-OXPHOS: {', '.join(f'{r.a}-{r.b}' for r in dm.itertuples()) or 'none'}", np.nan, f"{len(hf)} HF")


# ----------------------------------------------------------------------------- F05
def f05_cm_normalised():
    X, meta = heart()
    ref = X.loc[[g for g in MARKERS["cardiomyocyte"] if g in X.index]].median(axis=0)
    Xn = X - ref
    r, d0 = ebayes(Xn.loc[[g for g in DGC if g in X.index]].values, sm.add_constant(meta.is_HF.astype(float)).values)
    r.index = [g for g in DGC if g in X.index]
    r["fdr_DGC_core"] = bh(r.p)
    save(r, "F05_cardiomyocyte_referenced")
    return result("F05", "DGC expressed relative to cardiomyocyte reference proteins (per-cardiomyocyte normalisation)",
                  ", ".join(f"{g} {x.beta:+.2f} q={x.fdr_DGC_core:.3f}" for g, x in r.sort_values("p").iterrows() if x.fdr_DGC_core < 0.1),
                  float(r.p.min()), "17 vs 9")


# ----------------------------------------------------------------------------- F06
def f06_imputation_tail(q=0.02):
    X, meta = heart()
    tail = X.lt(X.quantile(q, axis=0), axis=1)
    rows = []
    for g in [g for g in DGC if g in X.index]:
        flag = tail.loc[g]
        a, b = X.loc[g][(meta.is_HF == 1) & ~flag], X.loc[g][(meta.is_HF == 0) & ~flag]
        rows.append({"gene": g, "n_tail_HF": int(flag[meta.is_HF == 1].sum()), "n_tail_donor": int(flag[meta.is_HF == 0].sum()),
                     "p_without_tail": stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 2 and len(b) > 2 else np.nan})
    df = pd.DataFrame(rows).set_index("gene")
    save(df, "F06_imputation_tail")
    flagged = df[(df.n_tail_HF + df.n_tail_donor) > 0]
    return result("F06", f"Imputation-tail check (values in each sample's bottom {int(q * 100)}%)",
                  f"DGC proteins with tail values: {', '.join(f'{g} ({r.n_tail_HF}/{r.n_tail_donor})' for g, r in flagged.iterrows()) or 'none'}; "
                  f"UTRN p without tail values={df.loc['UTRN', 'p_without_tail']:.2g}", np.nan, "26")


# ----------------------------------------------------------------------------- F07
def f07_bootstrap_ci(n_boot=100_000):
    X, meta = heart()
    hf_i, dn_i = np.where(meta.is_HF == 1)[0], np.where(meta.is_HF == 0)[0]
    genes = ["UTRN", "SNTB1", "SNTB2", "SSPN", "CAV3", "SGCA", "SGCB", "SGCD", "DMD", "DAG1"]
    V = T(X.loc[genes].values)
    rows = []
    bh_ = torch.as_tensor(RNG.choice(hf_i, (n_boot, len(hf_i))), device=DEVICE)
    bd_ = torch.as_tensor(RNG.choice(dn_i, (n_boot, len(dn_i))), device=DEVICE)
    for j, g in enumerate(tqdm(genes, desc="F07 bootstrap CIs")):
        v = V[j]
        a, b = v[bh_], v[bd_]
        diff = (a.mean(1) - b.mean(1)).cpu().numpy()
        sp = torch.sqrt(((len(hf_i) - 1) * a.var(1) + (len(dn_i) - 1) * b.var(1)) / (len(hf_i) + len(dn_i) - 2))
        g_ = ((a.mean(1) - b.mean(1)) / sp).cpu().numpy()
        rows.append({"gene": g, "log2FC": X.loc[g, meta.is_HF == 1].mean() - X.loc[g, meta.is_HF == 0].mean(),
                     "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
                     "d_ci_low": np.nanpercentile(g_, 2.5), "d_ci_high": np.nanpercentile(g_, 97.5)})
    df = pd.DataFrame(rows).set_index("gene")
    save(df, "F07_bootstrap_CI")
    return result("F07", f"Bootstrap 95% CIs ({n_boot:,} stratified resamples, GPU)",
                  ", ".join(f"{g} {r.log2FC:+.2f} [{r.ci_low:+.2f},{r.ci_high:+.2f}]" for g, r in df.iterrows()), np.nan, "17 vs 9")


ALL = [f01_limma, f02_set_permutation, f03_plasma_adjusted, f04_within_hf_ggm, f05_cm_normalised, f06_imputation_tail, f07_bootstrap_ci]
