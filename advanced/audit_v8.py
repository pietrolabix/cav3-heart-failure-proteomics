"""SAP amendment 1.4: post hoc audit (CAMERA, composition-adjusted M1), Olink detection limit and external validation
in Li et al. 2020 (PXD018678) (V01-V04)."""
import os

import statsmodels.api as sm
from scipy.special import digamma, polygamma
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from dgc_definitions import ASSOCIATED, CORE_CPX2424, EXTENDED, REFS
from fixes import _plasma_table, _trigamma_inv, ebayes
from fixes2 import SARCOMERE, _per_cm

FAMILIES = {"core": CORE_CPX2424, "extended": EXTENDED, "associated": ASSOCIATED}
H2_PROTS = ["DAG1", "DMD", "DTNB", "NOS1", "SGCG"]
H2_TRAITS = ["NTproBNP_log", "sarcopenia", "handgrip", "psoas_density"]
LI2020 = os.path.join(ROOT, "external", "li2020", "supp", "41467_2020_16584_MOESM19_ESM.xlsx")


def ebayes_na(Y, design, coef=1):
    """Moderated t allowing missing values: per-row OLS on available samples, residual df varying by row (limma-style)."""
    Y = np.asarray(Y, float)
    Xd = np.asarray(design, float)
    rows = []
    for y in Y:
        ok = ~np.isnan(y)
        X_ = Xd[ok]
        XtXi = np.linalg.inv(X_.T @ X_)
        b = XtXi @ X_.T @ y[ok]
        d = ok.sum() - Xd.shape[1]
        rows.append((b[coef], ((y[ok] - X_ @ b) ** 2).sum() / d, d, XtXi[coef, coef]))
    beta, s2, d, v_un = map(np.array, zip(*rows))
    e = np.log(s2) - digamma(d / 2) + np.log(d / 2)
    v = np.var(e, ddof=1) - np.mean(polygamma(1, d / 2))
    d0 = 2 * _trigamma_inv(v) if v > 0 else np.inf
    s02 = np.exp(e.mean() + digamma(d0 / 2) - np.log(d0 / 2)) if np.isfinite(d0) else np.exp(e.mean())
    s2post = (d0 * s02 + d * s2) / (d0 + d) if np.isfinite(d0) else np.full_like(s2, s02)
    t = beta / np.sqrt(s2post * v_un)
    df = d + (d0 if np.isfinite(d0) else 1e6)
    return pd.DataFrame({"beta": beta, "t_mod": t, "p": 2 * stats.t.sf(np.abs(t), df), "df": df})


def camera(X, y, genes):
    """CAMERA (Wu & Smyth 2012): set mean of moderated t vs the rest, variance inflated by inter-protein residual correlation."""
    D_ = np.column_stack([np.ones(len(y)), np.asarray(y, float)])
    t = pd.Series(ebayes_na(X.values, D_).t_mod.values, index=X.index)
    g = [x for x in genes if x in X.index]
    m = len(g)
    Yg = X.loc[g].T.values
    Yg = np.where(np.isnan(Yg), np.nanmean(Yg, axis=0), Yg)
    C = np.corrcoef((Yg - D_ @ np.linalg.lstsq(D_, Yg, rcond=None)[0]).T)
    rho = (np.nansum(C) - m) / (m * (m - 1))
    vif = 1 + (m - 1) * rho
    rest = t.drop(g)
    z = (t[g].mean() - rest.mean()) / np.sqrt(t.var() * (vif / m + 1 / len(rest)))
    return {"n_set": m, "mean_corr": rho, "VIF": vif, "mean_t_set": t[g].mean(), "mean_t_rest": rest.mean(), "z": z,
            "p": 2 * stats.norm.sf(abs(z))}


def perm_set_test(X, y, genes, n_perm=100_000, chunk=5_000):
    """Self-contained set test: mean row-z score difference, label permutations batched on the GPU device."""
    import torch
    from gpu import DEVICE
    s = torch.tensor(set_score(X, genes).values, dtype=torch.float32, device=DEVICE)
    lab = torch.tensor(y.astype(np.float32), device=DEVICE)
    obs = float((s * lab).sum() / lab.sum() - (s * (1 - lab)).sum() / (1 - lab).sum())
    gen = torch.Generator(device="cpu").manual_seed(42)
    ex = 0
    for _ in tqdm(range(n_perm // chunk), desc="V perm set test", leave=False):
        L = lab[torch.argsort(torch.rand(chunk, len(lab), generator=gen), dim=1).to(DEVICE)]
        diff = (L @ s) / L.sum(1) - ((1 - L) @ s) / (1 - L).sum(1)
        ex += int((diff.abs() >= abs(obs) - 1e-7).sum().item())
    return obs, (ex + 1) / (n_perm + 1)


# ----------------------------------------------------------------------------- V01
def v01_camera_discovery():
    X, meta = heart()
    y = meta.is_HF.values
    rows = [{"family": k, **camera(X, y, v)} for k, v in FAMILIES.items()]
    df = pd.DataFrame(rows)
    save(df, "V01_camera_discovery", index=False)
    return result("V01", "Post hoc: CAMERA competitive test, discovery myocardium",
                  "; ".join(f"{r.family}: mean t {r.mean_t_set:+.2f} vs {r.mean_t_rest:+.2f}, corr {r.mean_corr:.2f}, p={r.p:.3g}" for r in df.itertuples()),
                  float(df.p.iloc[0]), "17 vs 9")


# ----------------------------------------------------------------------------- V02
def v02_m1_composition(n_perm=100_000):
    X, meta = heart()
    hf = meta.index[meta.is_HF == 1]
    zX = zrows(X)
    anchor = (zX.loc["CAV3"] + zX.loc["DMD"])[hf]
    m1 = (zX.loc["CAV3"] + zX.loc["DMD"] - set_score(X, ["CCN1", "ANKRD1", "AMOTL2"]))[hf]
    ox = set_score(X, GENE_SETS["Mito_OXPHOS"])[hf]
    cm = set_score(X, SARCOMERE)[hf]
    rk = stats.rankdata

    def resid(v):
        return sm.OLS(rk(v), sm.add_constant(rk(cm))).fit().resid

    rows = []
    for name, v in [("M1 index (pre-registered)", m1), ("DMD+CAV3 score", anchor)]:
        a, b = resid(v), resid(ox)
        r = np.corrcoef(a, b)[0, 1]
        null = np.array([np.corrcoef(RNG.permutation(a), b)[0, 1] for _ in tqdm(range(n_perm), desc="V02", leave=False)])
        rows.append({"score": name, "rho_raw": stats.spearmanr(v, ox)[0], "partial_rho_sarcomere": r,
                     "p_perm": (np.sum(np.abs(null) >= abs(r)) + 1) / (n_perm + 1)})
    rnd = np.array([stats.spearmanr((zX.loc[a] + zX.loc[b])[hf], ox)[0] for a, b in (RNG.choice(X.index, 2, replace=False) for _ in range(5000))])
    df = pd.DataFrame(rows)
    df["frac_random_pairs_ge_raw"] = [np.mean(rnd >= x) for x in df.rho_raw]
    save(df, "V02_M1_composition_adjusted", index=False)
    return result("V02", "Post hoc: M1 adjusted for sarcomeric cardiomyocyte content",
                  "; ".join(f"{r.score}: raw rho {r.rho_raw:+.2f}, partial {r.partial_rho_sarcomere:+.2f} (p={r.p_perm:.2g}), random pairs >= raw: {r.frac_random_pairs_ge_raw:.3f}" for r in df.itertuples()),
                  float(df.p_perm.iloc[0]), f"{len(hf)} HF")


# ----------------------------------------------------------------------------- V03
def olink_lod():
    """NCLOD per assay (max over duplicate OlinkIDs) and per-sample NPX on the same footing as data.olink()."""
    o = pd.read_csv(os.path.join(os.path.expanduser("~"), "exerkines", "pre_quant.csv"), sep=";",
                    usecols=["SampleID", "SampleType", "OlinkID", "Assay", "NPX"], low_memory=False)
    o["NPX"] = pd.to_numeric(o["NPX"].astype(str).str.replace(",", "."), errors="coerce")
    nc = o[o.SampleType == "NEGATIVE_CONTROL"].groupby(["Assay", "OlinkID"]).NPX
    lod = (nc.median() + np.maximum(0.2, 3 * nc.std())).groupby("Assay").max()
    return lod


def v03_olink_lod():
    E, meta = _plasma_table()
    lod = olink_lod()
    hf = meta.index[meta.is_HF == 1]
    frac = pd.DataFrame({"LOD": lod.reindex(H2_PROTS), "frac_below_all": [(E.loc[g] < lod[g]).mean() for g in H2_PROTS],
                         "frac_below_HF": [(E.loc[g, hf] < lod[g]).mean() for g in H2_PROTS],
                         "frac_below_ctrl": [(E.loc[g, meta.index[meta.is_HF == 0]] < lod[g]).mean() for g in H2_PROTS]}, index=H2_PROTS)
    save(frac, "V03_olink_lod_fraction")
    rows = []
    for variant in ["primary", "below_LOD_missing", "below_LOD_set_to_LOD"]:
        for g in H2_PROTS:
            x = E.loc[g].copy()
            if variant == "below_LOD_missing":
                x[x < lod[g]] = np.nan
            elif variant == "below_LOD_set_to_LOD":
                x[x < lod[g]] = lod[g]
            d = pd.DataFrame({"x": x, "HF": meta.is_HF, "age": meta.age2, "BMI": meta.BMI2}).dropna()
            f = sm.OLS(d.x, sm.add_constant(d[["HF", "age", "BMI"]].astype(float))).fit()
            rows.append({"variant": variant, "protein": g, "test": "HF_vs_ctrl", "beta": f.params["HF"], "p": f.pvalues["HF"], "n": len(d)})
            for t in H2_TRAITS:
                d = pd.DataFrame({"x": x[hf], "y": meta.loc[hf, t], "age": meta.loc[hf, "age2"], "BMI": meta.loc[hf, "BMI2"],
                                  "eGFR": meta.loc[hf, "eGFR"]}).dropna()
                if d.x.std() == 0 or len(d) < 10:
                    continue
                f = sm.OLS(stats.zscore(d.y), sm.add_constant(pd.DataFrame({"x": stats.zscore(d.x), "age": d.age, "BMI": d.BMI, "eGFR": d.eGFR}))).fit()
                rows.append({"variant": variant, "protein": g, "test": t, "beta": f.params["x"], "p": f.pvalues["x"], "n": len(d)})
    df = pd.DataFrame(rows)
    df["fdr_family"] = df.groupby(["variant", "test"]).p.transform(bh)
    save(df, "V03_H2_lod_sensitivity", index=False)
    w = df.pivot_table(index=["protein", "test"], columns="variant", values="fdr_family")
    w["detection_robust"] = (w < 0.05).all(axis=1)
    save(w, "V03_H2_detection_robust")
    prim = w[w.primary < 0.05]
    return result("V03", "SAP 1.4 (iii): Olink NCLOD and H2 detection-limit sensitivity",
                  "below LOD: " + ", ".join(f"{g} {frac.loc[g, 'frac_below_all']:.0%}" for g in H2_PROTS)
                  + " | primary q<0.05 robust/total: " + f"{int(prim.detection_robust.sum())}/{len(prim)}; not robust: "
                  + ", ".join(f"{p}/{t}" for (p, t), r in prim.iterrows() if not r.detection_robust),
                  np.nan, "70 HF + 16 ctrl")


# ----------------------------------------------------------------------------- V04
def li2020():
    d = pd.read_excel(LI2020, sheet_name="Proteomics Data", index_col=0).T.apply(pd.to_numeric, errors="coerce")
    if np.nanmax(d.values) > 50:
        d = np.log2(d)
    d = d.loc[d.notna().mean(axis=1) >= 0.7]
    d = d[~d.index.duplicated()]
    grp = pd.Series([c.rstrip("0123456789") for c in d.columns], index=d.columns)
    return d, grp


def v04_external_validation():
    X, grp = li2020()
    y = (grp != "Donor").values.astype(int)
    rows = []
    for k, genes in FAMILIES.items():
        g = [x for x in genes if x in X.index]
        obs, p = perm_set_test(X, y, g)
        rows.append({"analysis": f"V1/V2 set test, {k}", "measured": ",".join(g), "statistic": obs, "p": p, "direction_as_discovery": obs > 0})
        for sub in ["ICM", "DCM"]:
            keep = (grp == sub) | (grp == "Donor")
            o2, p2 = perm_set_test(X.loc[:, keep.values], (grp[keep] != "Donor").values.astype(int), g, n_perm=20_000)
            rows.append({"analysis": f"descriptive set test {k}, {sub} vs donor", "measured": "", "statistic": o2, "p": p2, "direction_as_discovery": o2 > 0})
        c = camera(X, y, g)
        rows.append({"analysis": f"V4 CAMERA {k}", "measured": "", "statistic": c["z"], "p": c["p"], "direction_as_discovery": c["z"] > 0})
    sets = pd.DataFrame(rows)
    save(sets, "V04_external_set_tests", index=False)
    D_ = sm.add_constant(pd.Series(y, index=X.columns).astype(float)).values
    expect = {"CAV3": -1, "SNTB1": +1}
    prot = []
    for ref_name, ref in REFS.items():
        Xn = (_per_cm(X, ref) if ref else X).drop(index=[g for g in ref if g in X.index])
        r = ebayes_na(Xn.values, D_)
        r.index = Xn.index
        for g, sgn in expect.items():
            if g not in r.index:
                prot.append({"reference": ref_name, "protein": g, "testable": False})
                continue
            p1 = stats.t.sf(sgn * r.loc[g, "t_mod"], r.loc[g, "df"])
            prot.append({"reference": ref_name, "protein": g, "testable": True, "beta": r.loc[g, "beta"], "t": r.loc[g, "t_mod"], "p_one_sided": p1})
        for g in [x for x in EXTENDED if x in r.index and x not in expect]:
            prot.append({"reference": ref_name, "protein": g, "testable": True, "beta": r.loc[g, "beta"], "t": r.loc[g, "t_mod"],
                         "p_two_sided_descriptive": r.loc[g, "p"]})
    pr = pd.DataFrame(prot)
    m = pr.testable & pr.p_one_sided.notna()
    pr.loc[m, "q_V3"] = pr[m].groupby("reference").p_one_sided.transform(bh)
    save(pr, "V04_external_protein_level", index=False)
    s1 = sets.iloc[0]
    cav = pr[(pr.protein == "CAV3") & (pr.reference == "sarcomere (primary)")]
    return result("V04", "SAP 1.4 (iv): external validation in Li et al. 2020 (15 donor, 15 ICM, 14 DCM)",
                  "; ".join(f"{r.analysis}: {r.statistic:+.2f}, p={r.p:.2g}" for r in sets.itertuples())
                  + (f" | CAV3 sarcomeric beta {cav.beta.iloc[0]:+.2f}, one-sided p={cav.p_one_sided.iloc[0]:.2g}, q={cav.q_V3.iloc[0]:.2g}" if cav.testable.any() else " | CAV3 not testable")
                  + " | SNTB1 testable: " + str(bool(pr[pr.protein == "SNTB1"].testable.any())),
                  float(s1.p), "29 HF vs 15 donor")


ALL = [v01_camera_discovery, v02_m1_composition, v03_olink_lod, v04_external_validation]
