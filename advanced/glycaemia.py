"""Exploratory: glycaemia, insulin resistance and treated diabetes versus plasma (Olink, Y01) and myocardial (MS, Y02) proteins
within heart failure. Clinical source: sources/12_glikemia_cukrzyca.xlsx (coding 1 = yes, 2 = no)."""
import os

import torch
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from dgc_definitions import EXTENDED
from fixes import _plasma_table
from fixes2 import SARCOMERE, _per_cm
from gpu import DEVICE

TRAITS = ["HbA1c", "glucose_log", "eGDR", "DM_treated", "insulin"]
N_PERM = 10_000


def glycaemia_table():
    b = pd.read_excel(os.path.join(ROOT, "sources", "12_glikemia_cukrzyca.xlsx"), sheet_name="baza calosc w jednym arkuszu")
    b = b.loc[:, ~b.columns.duplicated()]
    b.index = b.Patient.astype(str).str.strip()
    out = pd.DataFrame(index=b.index)
    num = lambda c: pd.to_numeric(b[c], errors="coerce")  # noqa: E731
    out["HbA1c"] = num("HbA1c")
    out["glucose_log"] = np.log(num("Glukoza"))
    out["eGDR"] = num("eGDR")
    po, sc = num("cukrzyca leczona p.o"), num("cukrzyca leczona s.c")
    out["DM_treated"] = np.where(po.isna() & sc.isna(), np.nan, ((po == 1) | (sc == 1)).astype(float))
    out["insulin"] = np.where(sc.isna(), np.nan, (sc == 1).astype(float))
    return out


def _ols_t(Y, X, coef=1):
    """t-statistics of column `coef` of X for every column of Y (complete cases already selected)."""
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ Y
    R = Y - X @ B
    s2 = (R ** 2).sum(0) / (X.shape[0] - X.shape[1])
    return B[coef] / np.sqrt(s2 * XtXi[coef, coef]), B[coef]


def _freedman_lane(Y, X, coef=1, n_perm=N_PERM):
    """Freedman-Lane permutation p for column `coef` of X, all columns of Y at once, permutations batched on the GPU."""
    Z = np.delete(X, coef, axis=1)
    fit = Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
    res = Y - fit
    t_obs, _ = _ols_t(Y, X, coef)
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    XtXi = torch.linalg.inv(Xt.T @ Xt)
    H = XtXi @ Xt.T
    fit_t = torch.tensor(fit, dtype=torch.float32, device=DEVICE)
    res_t = torch.tensor(res, dtype=torch.float32, device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(42)
    ex = torch.zeros(Y.shape[1], device=DEVICE)
    chunk = 1000
    for _ in tqdm(range(n_perm // chunk), desc="Freedman-Lane", leave=False):
        idx = torch.argsort(torch.rand(chunk, X.shape[0], generator=gen), dim=1).to(DEVICE)
        Ys = fit_t.unsqueeze(0) + res_t[idx]
        Bs = torch.einsum("pn,bnm->bpm", H, Ys)
        Rs = Ys - torch.einsum("np,bpm->bnm", Xt, Bs)
        s2 = (Rs ** 2).sum(1) / (X.shape[0] - X.shape[1])
        ts = Bs[:, coef, :] / torch.sqrt(s2 * XtXi[coef, coef])
        ex += (ts.abs() >= torch.tensor(np.abs(t_obs), dtype=torch.float32, device=DEVICE) - 1e-6).sum(0)
    return (ex.cpu().numpy() + 1) / (n_perm + 1)


# ----------------------------------------------------------------------------- Y01
def _rank_normal(v):
    r = stats.rankdata(v)
    return stats.norm.ppf((r - 0.5) / len(r))


def y01_olink_glycaemia():
    """Assays with <=50% of samples below LOD; continuous traits rank-inverse-normal transformed (an earlier run on all assays and
    z-scored traits produced hits only in assays 90-100% below LOD, driven by one patient with HbA1c 12.4%)."""
    from audit_v8 import olink_lod
    E, meta = _plasma_table()
    lod = olink_lod()
    E = E.loc[[p for p in E.index if p in lod.index and (E.loc[p] < lod[p]).mean() <= 0.5]]
    g = glycaemia_table()
    hf = [p for p in meta.index[meta.is_HF == 1] if p in g.index]
    rows = []
    for t in tqdm(TRAITS, desc="Y01 traits"):
        d = pd.DataFrame({"t": g.loc[hf, t], "age": meta.loc[hf, "age2"], "BMI": meta.loc[hf, "BMI2"], "eGFR": meta.loc[hf, "eGFR"]}).dropna()
        Y = stats.zscore(E.loc[:, d.index].T.values, axis=0)
        tt = _rank_normal(d.t) if d.t.nunique() > 2 else stats.zscore(d.t)
        X = np.column_stack([np.ones(len(d)), tt, d.age, d.BMI, d.eGFR])
        tv, beta = _ols_t(Y, X)
        p = 2 * stats.t.sf(np.abs(tv), len(d) - X.shape[1])
        df = pd.DataFrame({"trait": t, "protein": E.index, "beta_std": beta, "t": tv, "p": p, "n": len(d)})
        df["q_proteome"] = bh(df.p)
        hits = df.q_proteome < 0.05
        df["p_perm_FL"] = np.nan
        if hits.any():
            df.loc[hits, "p_perm_FL"] = _freedman_lane(Y[:, hits.values], X)
        dg = df.protein.isin(["DAG1", "DMD", "DTNB", "NOS1", "SGCG"])
        df.loc[dg, "q_DGC"] = bh(df[dg].p)
        rows.append(df)
    out = pd.concat(rows)
    save(out, "Y01_olink_glycaemia", index=False)
    sig = out[out.q_proteome < 0.05].sort_values("p")
    dgc = out[out.q_DGC.notna()]
    return result("Y01", f"Exploratory: plasma proteome ({E.shape[0]} assays above LOD) vs glycaemia and diabetes within HF (age, BMI, eGFR adjusted; rank-normal traits)",
                  "proteome-wide q<0.05 per trait: " + ", ".join(f"{t}: {int((out[(out.trait == t)].q_proteome < 0.05).sum())}" for t in TRAITS)
                  + " | top: " + "; ".join(f"{r.protein}~{r.trait} b={r.beta_std:+.2f} q={r.q_proteome:.2g} pFL={r.p_perm_FL:.2g}" for r in sig.head(12).itertuples())
                  + " | DGC family min q: " + ", ".join(f"{t} {dgc[dgc.trait == t].q_DGC.min():.2f}" for t in TRAITS),
                  float(out.p.min()), f"{len(hf)} HF")


# ----------------------------------------------------------------------------- Y02
def y02_ms_glycaemia():
    X, meta = heart()
    g = glycaemia_table()
    hf = [p for p in meta.index[meta.is_HF == 1] if p in g.index]
    Xs = _per_cm(X, SARCOMERE)
    rk = lambda A: np.apply_along_axis(stats.rankdata, 0, A)  # noqa: E731
    rows = []
    for t in TRAITS:
        tv = g.loc[hf, t]
        ok = tv.notna().values
        ids = [h for h, o in zip(hf, ok) if o]
        tr = stats.rankdata(tv[ok])
        for space, M in [("raw proteome", X), ("sarcomere-referenced", Xs)]:
            R = rk(M.loc[:, ids].T.values)
            rr = np.array([np.corrcoef(tr, R[:, j])[0, 1] for j in range(R.shape[1])])
            n = len(ids)
            tt = rr * np.sqrt((n - 2) / np.clip(1 - rr ** 2, 1e-12, None))
            p = 2 * stats.t.sf(np.abs(tt), n - 2)
            df = pd.DataFrame({"trait": t, "space": space, "protein": M.index, "rho": rr, "p": p, "n": n})
            df["q_proteome"] = bh(df.p)
            dg = df.protein.isin(EXTENDED)
            df.loc[dg, "q_DGC"] = bh(df[dg].p)
            rows.append(df)
    out = pd.concat(rows)
    save(out, "Y02_ms_glycaemia", index=False)
    dgc = out[out.q_DGC.notna() & (out.space == "sarcomere-referenced")].sort_values("p")
    return result("Y02", "Exploratory: myocardial proteome vs glycaemia and diabetes within HF (Spearman)",
                  "proteome-wide q<0.05: " + ", ".join(f"{t}/{s}: {int(((out.trait == t) & (out.space == s) & (out.q_proteome < 0.05)).sum())}"
                                                     for t in TRAITS for s in ["raw proteome", "sarcomere-referenced"])
                  + " | DGC family (sarcomere-ref.) top: " + "; ".join(f"{r.protein}~{r.trait} rho={r.rho:+.2f} p={r.p:.3f} q={r.q_DGC:.2f}" for r in dgc.head(6).itertuples()),
                  float(dgc.p.min()), f"{len(hf)} HF hearts")


ALL = [y01_olink_glycaemia, y02_ms_glycaemia]
