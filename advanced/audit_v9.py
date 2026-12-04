"""Post hoc analyses for manuscript v9: plasma dystrophin detectability versus HF phenotype (V05) and test B3 restricted by
assay detection limit (V06). Both were defined after the detection-limit results of V03 were known."""
import os

import statsmodels.api as sm
from tqdm.auto import tqdm

from audit_v8 import H2_TRAITS, olink_lod
from common import *  # noqa: F401,F403
from complexes import plasma
from fixes import _plasma_table

B3_GENES = ["DMD", "DAG1", "SGCG", "DTNB"]


# ----------------------------------------------------------------------------- V05
def v05_dmd_detection():
    E, meta = _plasma_table()
    lod = olink_lod()
    det = (E.loc["DMD"] >= lod["DMD"]).astype(int)
    hf = meta.index[meta.is_HF == 1]
    rows = []
    for t in H2_TRAITS:
        d = pd.DataFrame({"y": meta.loc[hf, t], "det": det[hf], "age": meta.loc[hf, "age2"], "BMI": meta.loc[hf, "BMI2"],
                          "eGFR": meta.loc[hf, "eGFR"]}).dropna()
        f = sm.OLS(stats.zscore(d.y), sm.add_constant(d[["det", "age", "BMI", "eGFR"]].astype(float))).fit(cov_type="HC3")
        rows.append({"trait": t, "n": len(d), "n_detected": int(d.det.sum()), "mean_detected": d.y[d.det == 1].mean(),
                     "mean_not_detected": d.y[d.det == 0].mean(), "p_mannwhitney": stats.mannwhitneyu(d.y[d.det == 1], d.y[d.det == 0]).pvalue,
                     "beta_std_adjusted": f.params["det"], "p_adjusted_HC3": f.pvalues["det"]})
    df = pd.DataFrame(rows)
    df["q_adjusted"] = bh(df.p_adjusted_HC3)
    ct = meta.index[meta.is_HF == 0]
    df["detected_HF"] = f"{int(det[hf].sum())}/{len(hf)}"
    df["detected_controls"] = f"{int(det[ct].sum())}/{len(ct)}"
    save(df, "V05_DMD_detection_phenotype", index=False)
    return result("V05", "Post hoc: plasma dystrophin above LOD versus HF phenotype (age, BMI, eGFR adjusted, HC3)",
                  f"detected HF {det[hf].sum()}/{len(hf)}, controls {det[ct].sum()}/{len(ct)} | "
                  + "; ".join(f"{r.trait}: {r.mean_detected:.2f} vs {r.mean_not_detected:.2f}, adj. beta {r.beta_std_adjusted:+.2f} SD, q={r.q_adjusted:.2g}" for r in df.itertuples()),
                  float(df.p_adjusted_HC3.min()), f"{len(hf)} HF")


# ----------------------------------------------------------------------------- V06
def _b3(X, Ep, pmeta, pairs, genes, n_perm=100_000):
    hfp = pmeta.index[pmeta.is_HF == 1]
    res = {}
    for g in genes:
        dd = pd.DataFrame({"y": Ep.loc[g, hfp]}).join(pmeta.loc[hfp, ["age2", "BMI2", "eGFR"]]).dropna()
        res[g] = sm.OLS(dd.y, sm.add_constant(dd[["age2", "BMI2", "eGFR"]])).fit().resid
    pr = [p for p in pairs if all(p in res[g].index for g in genes)]
    A = np.stack([stats.rankdata(res[g][pr]) for g in genes])
    B = np.stack([stats.rankdata(X.loc[g, pr]) for g in genes])
    per = [np.corrcoef(a, b)[0, 1] for a, b in zip(A, B)]
    obs = float(np.mean(per))
    null = np.array([np.mean([np.corrcoef(a[pm], b)[0, 1] for a, b in zip(A, B)])
                     for pm in tqdm((RNG.permutation(len(pr)) for _ in range(n_perm)), total=n_perm, desc="V06", leave=False)])
    return obs, (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1), dict(zip(genes, per)), pr


def v06_b3_lod():
    X, _ = heart()
    _, Z, pmeta = plasma()
    Ep, _ = _plasma_table()
    lod = olink_lod()
    pairs = [p for p in X.columns if p.startswith("LVAD") and p in Z.columns]
    rows = []
    for name, genes in [("pre-specified (4 assays)", B3_GENES), ("assays with <5% below LOD (DAG1, DTNB)", ["DAG1", "DTNB"])]:
        obs, p, per, pr = _b3(X, Ep, pmeta, pairs, genes)
        rows.append({"variant": name, "mean_rho": obs, "p_perm": p, "n_pairs": len(pr),
                     **{f"rho_{g}": per.get(g, np.nan) for g in B3_GENES},
                     **{f"above_LOD_in_pairs_{g}": int((Ep.loc[g, pr] >= lod[g]).sum()) for g in B3_GENES}})
    df = pd.DataFrame(rows)
    save(df, "V06_B3_lod_restricted", index=False)
    return result("V06", "Post hoc: B3 restricted to assays above the detection limit",
                  "; ".join(f"{r.variant}: mean rho {r.mean_rho:+.2f}, p={r.p_perm:.3g} (n={r.n_pairs})" for r in df.itertuples())
                  + f" | DMD above LOD in {df.above_LOD_in_pairs_DMD.iloc[0]}/{df.n_pairs.iloc[0]} pairs, SGCG {df.above_LOD_in_pairs_SGCG.iloc[0]}",
                  float(df.p_perm.iloc[1]), "15 pairs")



# ----------------------------------------------------------------------------- V07
BM_LIGANDS = ["AGRN", "COL4A1", "HSPG2", "LAMB1", "LAMB2", "NID1", "NID2"]


def v07_bm_ligands():
    """Exploratory: basement-membrane ligand factor (C01) adjusted for age and BMI, member effects, and relation to plasma DAG1."""
    from mechanisms import latent_table
    L, _ = latent_table()
    E, meta = _plasma_table()
    lod = olink_lod()
    F = L["F_BM_ligands"].reindex(E.columns)
    rows = []
    for name, x in [("BM ligand factor", F)] + [(g, E.loc[g]) for g in BM_LIGANDS + ["DAG1"]]:
        d = pd.DataFrame({"x": x, "HF": meta.is_HF, "age": meta.age2, "BMI": meta.BMI2}).dropna()
        f = sm.OLS(stats.zscore(d.x), sm.add_constant(d[["HF", "age", "BMI"]].astype(float))).fit(cov_type="HC3")
        rows.append({"feature": name, "HF_beta_SD": f.params["HF"], "p": f.pvalues["HF"], "n": len(d),
                     "frac_below_LOD": float((E.loc[name] < lod[name]).mean()) if name in lod.index else np.nan})
    df = pd.DataFrame(rows)
    df.loc[df.feature.isin(BM_LIGANDS), "q_members"] = bh(df[df.feature.isin(BM_LIGANDS)].p)
    hf = meta.index[meta.is_HF == 1]
    r_all = stats.spearmanr(F, E.loc["DAG1"])
    r_hf = stats.spearmanr(F[hf], E.loc["DAG1", hf])
    df["rho_factor_DAG1_all"], df["p_factor_DAG1_all"] = r_all[0], r_all[1]
    df["rho_factor_DAG1_HF"], df["p_factor_DAG1_HF"] = r_hf[0], r_hf[1]
    save(df, "V07_bm_ligands", index=False)
    f0 = df.iloc[0]
    return result("V07", "Exploratory: basement-membrane ligand factor, age/BMI adjusted",
                  f"factor HF beta {f0.HF_beta_SD:+.2f} SD p={f0.p:.2g}; members: "
                  + ", ".join(f"{r.feature} {r.HF_beta_SD:+.2f} (q={r.q_members:.2g})" for r in df[df.feature.isin(BM_LIGANDS)].itertuples())
                  + f" | factor~DAG1 rho all {r_all[0]:+.2f} (p={r_all[1]:.2g}), HF {r_hf[0]:+.2f} (p={r_hf[1]:.2g})"
                  + f" | max below LOD {df.frac_below_LOD.max():.0%}", float(f0.p), "70 HF + 16 ctrl")


# ----------------------------------------------------------------------------- V08
PXD008934 = os.path.join(ROOT, "external", "pxd008934")


def prosser():
    """PXD008934 LFQ table (CR line endings) and sample groups; returns log2 proteins x samples and group per sample."""
    import io
    raw = open(os.path.join(PXD008934, "Prosser_HumanHearts_MassSpec", "Prosser_HumanHearts_MassSpec.txt"), errors="replace").read()
    d = pd.read_csv(io.StringIO(raw.replace("\r\n", "\n").replace("\r", "\n")), sep="\t", low_memory=False)
    lfq = [c for c in d.columns if c.startswith("LFQ intensity S")]
    d["gene"] = d["Gene names"].astype(str).str.split(";").str[0].str.strip()
    d = d[(d.gene != "nan") & (d.gene != "")]
    X = d.set_index("gene")[lfq].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    X = np.log2(X)
    X = X.loc[X.notna().mean(axis=1) >= 0.7]
    X = X.loc[X.notna().sum(axis=1).sort_values(ascending=False).index]
    X = X[~X.index.duplicated()]
    X.columns = [c.replace("LFQ intensity S", "") for c in X.columns]
    sd = open(os.path.join(PXD008934, "sample_details", "sample_details.txt"), errors="replace").read().replace("\r\n", "\n").replace("\r", "\n")
    grp = {}
    for line in sd.split("\n"):
        f = line.split("\t")
        if len(f) > 1 and f[0].strip().isdigit():
            grp[f[0].strip()] = f[1].strip()
    return X, pd.Series({c: grp.get(c, "unknown") for c in X.columns})


def v08_external_prosser():
    from audit_v8 import FAMILIES, camera, ebayes_na, perm_set_test
    from dgc_definitions import EXTENDED, REFS
    from fixes2 import _per_cm
    X0, grp = prosser()
    rows, prot = [], []
    for contrast, cases in [("HFrEF (ICM+DCM+HCMrEF) vs non-failing", ["ICM", "DCM", "HCMrEF"]), ("ICM+DCM vs non-failing", ["ICM", "DCM"])]:
        keep = grp.isin(cases + ["normal"])
        X = X0.loc[:, keep.values]
        y = grp[keep].isin(cases).values.astype(int)
        for k, genes in FAMILIES.items():
            g = [x for x in genes if x in X.index]
            obs, p = perm_set_test(X, y, g)
            c = camera(X, y, g)
            rows.append({"contrast": contrast, "set": k, "measured": ",".join(g), "n_case": int(y.sum()), "n_ctrl": int((1 - y).sum()),
                         "score_diff": obs, "p_perm": p, "camera_z": c["z"], "camera_p": c["p"]})
        D_ = np.column_stack([np.ones(len(y)), y.astype(float)])
        for ref_name, ref in REFS.items():
            Xn = (_per_cm(X, ref) if ref else X).drop(index=[g for g in ref if g in X.index])
            r = ebayes_na(Xn.values, D_)
            r.index = Xn.index
            for g in [x for x in EXTENDED if x in r.index] + [x for x in ["SNTB1"] if x not in r.index]:
                if g not in r.index:
                    prot.append({"contrast": contrast, "reference": ref_name, "protein": g, "testable": False})
                    continue
                row = {"contrast": contrast, "reference": ref_name, "protein": g, "testable": True, "beta": r.loc[g, "beta"], "t": r.loc[g, "t_mod"],
                       "p_two_sided": r.loc[g, "p"]}
                if g == "CAV3":
                    row["p_one_sided"] = stats.t.sf(-r.loc[g, "t_mod"], r.loc[g, "df"])
                prot.append(row)
    sets, pr = pd.DataFrame(rows), pd.DataFrame(prot)
    save(sets, "V08_prosser_set_tests", index=False)
    save(pr, "V08_prosser_protein_level", index=False)
    cav = pr[(pr.protein == "CAV3") & (pr.reference == "sarcomere (primary)")]
    return result("V08", "SAP 1.5: second external cohort PXD008934",
                  "; ".join(f"{r.contrast} / {r.set}: diff {r.score_diff:+.2f} p={r.p_perm:.2g}, CAMERA p={r.camera_p:.2g}" for r in sets.itertuples())
                  + " | CAV3 sarcomeric: " + "; ".join(f"{r.contrast}: beta {r.beta:+.2f}, one-sided p={r.p_one_sided:.3g}" for r in cav.itertuples())
                  + " | SNTB1 testable: " + str(bool(pr[pr.protein == "SNTB1"].testable.any())),
                  float(sets.p_perm.iloc[0]), "17 HFrEF vs 7 NF")


ALL = [v05_dmd_detection, v06_b3_lod, v07_bm_ligands, v08_external_prosser]
