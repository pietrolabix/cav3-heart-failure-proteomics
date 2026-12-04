"""Analyses of SAP R (review-anchored plan): Families T, P, L, E, S, O, D and sensitivity analyses S1-S6.
Run from any directory. Results are written to review_driven/results/."""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "advanced"))
sys.path.insert(0, HERE)
from common import *  # noqa: F401,F403,E402
import statsmodels.api as sm  # noqa: E402
import torch  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from audit_v8 import ebayes_na, li2020, olink_lod  # noqa: E402
from audit_v9 import prosser  # noqa: E402
from fixes import _plasma_table  # noqa: E402
from glycaemia import _freedman_lane, glycaemia_table  # noqa: E402
from gpu import DEVICE  # noqa: E402
import definitions as R  # noqa: E402

RES = os.path.join(HERE, "results")
N_PERM, N_COMP, CHUNK = 100_000, 10_000, 5_000
MODS = {k: v[2] for k, v in R.MODULES.items()}
LINKS = {"L1_DMD": ["DMD"], "L2_CAV3": ["CAV3"], "L3_repair_noCAV3": [g for g in MODS["R5_REPAIR"] if g != "CAV3"],
         "L4_ttubule": MODS["R6_TTUBULE"], "L5_hippo": MODS["R7_HIPPO"], "L6_mrtf_srf": MODS["R8_MRTF_SRF"],
         "L7_proteases": MODS["R10_PROTEOLYSIS"], "L8_proteasome": MODS["R11_PROTEASOME"], "L9_oxphos": None,
         "L10_fibrosis": MODS["R12_FIBROSIS"], "L11_GJA1": ["GJA1"], "L12_ligands": MODS["R4_LIGANDS"],
         "L13_glyco": MODS["R3_GLYCO"], "L14_mechano": MODS["R9_MECHANO"]}


# ----------------------------------------------------------------------------- helpers
def zr(M):
    v = M.values.astype(float)
    return pd.DataFrame((v - np.nanmean(v, 1, keepdims=True)) / np.nanstd(v, 1, ddof=1, keepdims=True), index=M.index, columns=M.columns)


def score(M, genes):
    g = [x for x in genes if x in M.index]
    return zr(M.loc[g]).mean(axis=0).values if g else None


def partial_conjunction(up, down):
    """Benjamini-Heller partial conjunction, at least 2 of n in one direction, Bonferroni form, then two-sided."""
    up, down = np.sort(np.asarray(up, float)), np.sort(np.asarray(down, float))
    n = len(up)
    if n < 2:
        return np.nan, ""
    pu, pd_ = (n - 1) * up[1], (n - 1) * down[1]
    return min(1.0, 2 * min(pu, pd_)), ("up" if pu < pd_ else "down")


def exact_table(n=26, k=9):
    return np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), k)), dtype=np.int16).reshape(-1, k)


EXACT = {}


def perm_oneside(s, y, exact=False, seed=42):
    """One-sided permutation p-values for the score difference (case - control)."""
    s = np.asarray(s, float)
    ok = ~np.isnan(s)
    s, y = s[ok], np.asarray(y)[ok].astype(int)
    obs = s[y == 1].mean() - s[y == 0].mean()
    if exact and len(y) == 26 and (y == 0).sum() == 9:
        if "t" not in EXACT:
            EXACT["t"] = exact_table()
        dn = s[EXACT["t"]].sum(1)
        diff = (s.sum() - dn) / 17 - dn / 9
        return obs, (diff >= obs - 1e-9).mean(), (diff <= obs + 1e-9).mean()
    st = torch.tensor(s, dtype=torch.float32, device=DEVICE)
    lab = torch.tensor(y.astype(np.float32), device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hi = lo = 0
    for _ in range(N_PERM // CHUNK):
        L = lab[torch.argsort(torch.rand(CHUNK, len(y), generator=gen), dim=1).to(DEVICE)]
        d = (L @ st) / L.sum(1) - ((1 - L) @ st) / (1 - L).sum(1)
        hi += int((d >= obs - 1e-6).sum())
        lo += int((d <= obs + 1e-6).sum())
    return obs, (hi + 1) / (N_PERM + 1), (lo + 1) / (N_PERM + 1)


def camera_z(t, M, design, genes):
    """CAMERA with variance inflation from residual correlation of the set; returns z."""
    g = [x for x in genes if x in M.index and x in t.index]
    m = len(g)
    Yg = M.loc[g].T.values.astype(float)
    Yg = np.where(np.isnan(Yg), np.nanmean(Yg, axis=0), Yg)
    C = np.corrcoef((Yg - design @ np.linalg.lstsq(design, Yg, rcond=None)[0]).T)
    rho = (np.nansum(C) - m) / (m * (m - 1))
    vif = 1 + (m - 1) * rho
    rest = t.drop(g)
    return (t[g].mean() - rest.mean()) / np.sqrt(t.var() * (vif / m + 1 / len(rest)))


class Cohort:
    def __init__(self, name, M, y, covar=None):
        self.name, self.M, self.y = name, M, np.asarray(y).astype(int)
        self.design = np.column_stack([np.ones(len(self.y)), self.y.astype(float)] + ([] if covar is None else [covar]))
        r = ebayes_na(M.values, self.design)
        r.index = M.index
        self.t = r.t_mod
        self.fit = r


def load():
    X, meta = heart()
    L, gl = li2020()
    P, gp = prosser()
    return X, meta, L, gl, P, gp


def sarc(M):
    return M.loc[[g for g in R.SARCOMERE if g in M.index]].median(axis=0)


# ----------------------------------------------------------------------------- Families T and P
def family_t(cohorts, tag, exact=True):
    rows = []
    for mid, genes in tqdm(MODS.items(), desc=f"T {tag}"):
        for c in cohorts:
            g = [x for x in genes if x in c.M.index and x in c.t.index]
            if len(g) < 3:
                continue
            obs, pu, pd_ = perm_oneside(score(c.M, g), c.y, exact=exact and c.name == "D")
            z = camera_z(c.t, c.M, c.design, g)
            rows.append({"module": mid, "cohort": c.name, "n_prot": len(g), "score_diff": obs, "p_self_up": pu, "p_self_down": pd_, "camera_z": z,
                         "p_cam_up": stats.norm.sf(z), "p_cam_down": stats.norm.cdf(z)})
    d = pd.DataFrame(rows)
    d["p_up"] = d[["p_self_up", "p_cam_up"]].max(axis=1)
    d["p_down"] = d[["p_self_down", "p_cam_down"]].max(axis=1)
    s = []
    for mid, b in d.groupby("module", sort=False):
        p, dirn = partial_conjunction(b.p_up, b.p_down)
        s.append({"module": mid, "label": R.MODULES[mid][0], "cohorts": ",".join(b.cohort), "direction": dirn, "p_replic": p,
                  **{f"diff_{r.cohort}": r.score_diff for r in b.itertuples()},
                  **{f"p2_{r.cohort}": min(1, 2 * min(r.p_up, r.p_down)) for r in b.itertuples()}})
    s = pd.DataFrame(s)
    s["q_replic"] = bh(s.p_replic)
    d.to_csv(os.path.join(RES, f"T_modules_by_cohort_{tag}.csv"), index=False)
    s.to_csv(os.path.join(RES, f"T_modules_summary_{tag}.csv"), index=False)
    return s


def family_p(cohorts, tag):
    rows = []
    allp = R.all_proteins()
    for g, mods in allp.items():
        bs, ses, ups, dns, cs = [], [], [], [], []
        row = {"gene": g, "modules": ";".join(mods), "named": g in R.NAMED}
        for c in cohorts:
            if g in c.fit.index:
                f = c.fit.loc[g]
                pu = stats.t.sf(f.t_mod, f.df)
                bs.append(f.beta); ses.append(abs(f.beta / f.t_mod)); ups.append(pu); dns.append(1 - pu); cs.append(c.name)
                row[f"lfc_{c.name}"] = f.beta
                row[f"p2_{c.name}"] = 2 * min(pu, 1 - pu)
        if not cs:
            continue
        row["cohorts"] = ",".join(cs)
        row["n_cohorts"] = len(cs)
        row["p_replic"], row["direction"] = partial_conjunction(ups, dns)
        w = 1 / np.array(ses) ** 2
        b = (w * np.array(bs)).sum() / w.sum()
        se = 1 / np.sqrt(w.sum())
        row.update({"pooled_lfc": b, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
                    "Q_het": float((w * (np.array(bs) - b) ** 2).sum()), "pooled_p": 2 * stats.norm.sf(abs(b / se))})
        rows.append(row)
    d = pd.DataFrame(rows)
    d["q_replic"] = bh(d.p_replic)
    one = d.n_cohorts == 1
    d.loc[one, "q_single"] = bh(d.loc[one, [c for c in d.columns if c.startswith("p2_")]].bfill(axis=1).iloc[:, 0])
    d["no_change_claim"] = (d.n_cohorts >= 2) & (d.ci_lo > -0.5) & (d.ci_hi < 0.5)
    d.sort_values("p_replic").to_csv(os.path.join(RES, f"P_proteins_{tag}.csv"), index=False)
    return d


# ----------------------------------------------------------------------------- Family L
def rank_t(a):
    return torch.argsort(torch.argsort(a, dim=-1), dim=-1).float()


def corr_batch(x, Y):
    """x: n, Y: b x n, Pearson correlations on the device."""
    x = x - x.mean()
    Y = Y - Y.mean(1, keepdim=True)
    return (Y @ x) / (x.norm() * Y.norm(dim=1) + 1e-12)


def link_cohort(F, anchor, genes, s=None, seed=7):
    """Within-failing association of the anchor with the partner set: permutation and matched competitive nulls."""
    g = [x for x in genes if x in F.index and x != anchor]
    if not g or anchor not in F.index:
        return None
    x = F.loc[anchor].values.astype(float)
    y = score(F, g)
    ok = ~np.isnan(x) & ~np.isnan(y)
    n = int(ok.sum())
    rx, ry = stats.rankdata(x[ok]), stats.rankdata(y[ok])
    rho = np.corrcoef(rx, ry)[0, 1]
    xt = torch.tensor(rx, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ry, dtype=torch.float32, device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hi = lo = 0
    for _ in range(N_PERM // CHUNK):
        Yp = yt[torch.argsort(torch.rand(CHUNK, n, generator=gen), dim=1).to(DEVICE)]
        r = corr_batch(xt, Yp)
        hi += int((r >= rho - 1e-6).sum())
        lo += int((r <= rho + 1e-6).sum())
    p_up, p_dn = (hi + 1) / (N_PERM + 1), (lo + 1) / (N_PERM + 1)
    pool = F.index.difference(g + [anchor])
    means = F.mean(axis=1)
    dec = pd.qcut(means.rank(method="first"), 10, labels=False)
    Z = zr(F.loc[pool]).iloc[:, np.where(ok)[0]]
    Zv = Z.values
    obs_mask = ~np.isnan(Zv)
    Z0 = torch.tensor(np.nan_to_num(Zv), dtype=torch.float32, device=DEVICE)
    O = torch.tensor(obs_mask.astype(np.float32), device=DEVICE)
    rng = np.random.default_rng(seed)
    pos = {d: np.where(dec[pool].values == d)[0] for d in range(10)}
    idx = np.column_stack([rng.choice(pos[dec[p]], N_COMP) for p in g])
    res, res_s = [], []
    zs = None
    if s is not None:
        zs = torch.tensor(stats.rankdata(np.asarray(s, float)[ok]), dtype=torch.float32, device=DEVICE)
    for i in range(0, N_COMP, 1000):
        ii = torch.as_tensor(idx[i:i + 1000].astype(np.int64), device=DEVICE)
        sc = Z0[ii].sum(1) / O[ii].sum(1).clamp(min=1)
        rk = rank_t(sc) + 1
        res.append(corr_batch(xt, rk))
        if zs is not None:
            res_s.append(corr_batch(zs, rk))
    null = torch.cat(res).cpu().numpy()
    out = {"n": n, "rho": rho, "p_perm_up": p_up, "p_perm_down": p_dn, "p_comp_up": (np.sum(null >= rho) + 1) / (N_COMP + 1),
           "p_comp_down": (np.sum(null <= rho) + 1) / (N_COMP + 1), "null_median": float(np.median(null)), "null_q95": float(np.quantile(null, .95)),
           "n_prot": len(g)}
    if zs is not None:
        rxz = np.corrcoef(rx, stats.rankdata(np.asarray(s, float)[ok]))[0, 1]
        ryz = np.corrcoef(ry, stats.rankdata(np.asarray(s, float)[ok]))[0, 1]
        part = lambda a, b: (a - rxz * b) / np.sqrt((1 - rxz ** 2) * (1 - b ** 2))  # noqa: E731
        pr = part(rho, ryz)
        nn = part(null, torch.cat(res_s).cpu().numpy())
        t = pr * np.sqrt((n - 3) / (1 - pr ** 2))
        out.update({"rho_partial": pr, "p_part_up": max(stats.t.sf(t, n - 3), (np.sum(nn >= pr) + 1) / (N_COMP + 1)),
                    "p_part_down": max(stats.t.cdf(t, n - 3), (np.sum(nn <= pr) + 1) / (N_COMP + 1))})
    return out


def family_l(fail, anchor, tag):
    rows = []
    for lid, genes in tqdm(LINKS.items(), desc=f"L {tag}"):
        for name, F in fail.items():
            gs = R.oxphos(F.index) if genes is None else genes
            if anchor in gs and len(gs) == 1:
                continue
            o = link_cohort(F, anchor, gs, s=sarc(F).values)
            if o:
                rows.append({"link": lid, "cohort": name, **o})
    d = pd.DataFrame(rows)
    d["p_up"] = d[["p_perm_up", "p_comp_up"]].max(axis=1)
    d["p_down"] = d[["p_perm_down", "p_comp_down"]].max(axis=1)
    s = []
    for lid, b in d.groupby("link", sort=False):
        p, dirn = partial_conjunction(b.p_up, b.p_down)
        pp, _ = partial_conjunction(b.p_part_up, b.p_part_down)
        fz = np.arctanh(b.rho.clip(-.999, .999))
        w = (b.n - 3).values
        zb = (w * fz).sum() / w.sum()
        s.append({"link": lid, "cohorts": ",".join(b.cohort), "direction": dirn, "p_replic": p, "pooled_rho": np.tanh(zb), "ci_lo": np.tanh(zb - 1.96 / np.sqrt(w.sum())),
                  "ci_hi": np.tanh(zb + 1.96 / np.sqrt(w.sum())), "p_replic_partial_sarc": pp,
                  **{f"rho_{r.cohort}": r.rho for r in b.itertuples()}, **{f"partial_{r.cohort}": r.rho_partial for r in b.itertuples()},
                  **{f"nullq95_{r.cohort}": r.null_q95 for r in b.itertuples()}})
    s = pd.DataFrame(s)
    s["q_replic"] = bh(s.p_replic)
    s["q_replic_partial"] = bh(s.p_replic_partial_sarc)
    d.to_csv(os.path.join(RES, f"L_links_by_cohort_{tag}.csv"), index=False)
    s.to_csv(os.path.join(RES, f"L_links_summary_{tag}.csv"), index=False)
    return s


# ----------------------------------------------------------------------------- Families E and S
def two_group(M, a, b):
    keep = np.r_[np.where(a)[0], np.where(b)[0]]
    return M.iloc[:, keep], np.r_[np.ones(a.sum()), np.zeros(b.sum())]


def family_e(L, gl, P, gp):
    rows = []
    targets = {k: MODS[k] for k in ["R1_DGC", "R2_SG_SSPN", "R5_REPAIR", "R12_FIBROSIS"]}
    targets["DAG1"] = ["DAG1"]
    for name, M, g in [("L", L, gl.values), ("P", P, gp.values)]:
        Mm, y = two_group(M, g == "ICM", g == "DCM")
        for t, genes in targets.items():
            mg = [x for x in genes if x in Mm.index]
            if t != "DAG1" and len(mg) < 3:
                continue
            obs, pu, pd_ = perm_oneside(score(Mm, mg), y)
            rows.append({"target": t, "cohort": name, "n": len(y), "ICM_minus_DCM": obs, "p_up": pu, "p_down": pd_})
    d = pd.DataFrame(rows)
    s = []
    for t, b in d.groupby("target", sort=False):
        w = np.sqrt(b.n.values)
        mid = (b.p_up.values + 1 - b.p_down.values) / 2  # mid-p, so that an extreme split with p=1 in one direction stays finite
        z = (w * stats.norm.isf(mid)).sum() / np.sqrt((w ** 2).sum())
        s.append({"target": t, "stouffer_z": z, "p": 2 * stats.norm.sf(abs(z)), **{f"diff_{r.cohort}": r.ICM_minus_DCM for r in b.itertuples()}})
    s = pd.DataFrame(s)
    s["q"] = bh(s.p)
    s.to_csv(os.path.join(RES, "E_aetiology.csv"), index=False)
    return s


def family_s(P, gp):
    hf = gp.isin(["ICM", "DCM", "HCMrEF"]).values
    nf, ch = (gp == "normal").values, (gp == "cHyp").values
    rows = []
    targets = dict(MODS)
    targets.update({"DAG1": ["DAG1"], "DMD": ["DMD"]})
    for con, a, b in [("cHyp_vs_NF", ch, nf), ("HFrEF_vs_cHyp", hf, ch), ("HFrEF_vs_NF", hf, nf)]:
        Mm, y = two_group(P, a, b)
        for t, genes in targets.items():
            mg = [x for x in genes if x in Mm.index]
            if len(mg) < (1 if t in ("DAG1", "DMD") else 3):
                continue
            obs, pu, pd_ = perm_oneside(score(Mm, mg), y)
            rows.append({"contrast": con, "target": t, "n_prot": len(mg), "diff": obs, "p": min(1, 2 * min(pu, pd_))})
    d = pd.DataFrame(rows)
    d["q"] = d.groupby("contrast").p.transform(bh)
    d.to_csv(os.path.join(RES, "S_stage_pxd.csv"), index=False)
    return d


# ----------------------------------------------------------------------------- Family O
def rn(v):
    r = stats.rankdata(v)
    return stats.norm.ppf((r - 0.5) / len(r))


def olink_design():
    E, m = _plasma_table()
    lod = olink_lod()
    E = E.loc[[p for p in E.index if p in lod.index and (E.loc[p] < lod[p]).mean() <= 0.5]]
    o = pd.read_csv(os.path.expanduser("~/exerkines/pre_quant.csv"), sep=";", usecols=["SampleID", "PlateID"], low_memory=False).drop_duplicates()
    o = o[~o.SampleID.astype(str).str.contains("_p2_")]
    o["patient"] = o.SampleID.map(D._norm_id)
    m["plate"] = o.drop_duplicates("patient").set_index("patient").PlateID.reindex(m.index)
    return E, m


def olink_scan(E, m, covars, tag):
    hf = m.index[m.is_HF == 1]
    rows = []
    outs = {"HF_vs_control": None, "NTproBNP": "NTproBNP_log", "6MWT": "6MWT", "handgrip": "handgrip", "psoas_density": "psoas_density"}
    for out, col in tqdm(outs.items(), desc=f"O {tag}"):
        if col is None:
            d = m[["is_HF", "age2", "BMI2"] + covars].dropna()
            des = np.column_stack([np.ones(len(d)), d.is_HF.astype(float), d.age2, d.BMI2] + _plate(d, covars))
        else:
            d = m.loc[hf, [col, "age2", "BMI2", "eGFR"] + covars].dropna()
            des = np.column_stack([np.ones(len(d)), rn(d[col].astype(float)), d.age2, d.BMI2, d.eGFR] + _plate(d, covars))
        Y = stats.zscore(E.loc[:, d.index].T.values, axis=0)
        XtXi = np.linalg.pinv(des.T @ des)
        H = XtXi @ des.T
        B = H @ Y
        res = Y - des @ B
        lev = np.clip(np.einsum("ij,ji->i", des, H), 0, .99)
        a = H[1] / (1 - lev)
        se = np.sqrt(((a[:, None] * res) ** 2).sum(0))
        t = B[1] / se
        p = 2 * stats.t.sf(np.abs(t), len(d) - des.shape[1])
        rows.append(pd.DataFrame({"outcome": out, "protein": E.index, "beta": B[1], "t": t, "p": p, "n": len(d)}))
    a = pd.concat(rows)
    a["rank_all"] = a.groupby("outcome").p.rank()
    a["n_assays"] = len(E)
    a["q_proteome"] = a.groupby("outcome").p.transform(bh)
    rv = a[a.protein.isin(R.all_proteins())].copy()
    rv["q_review"] = rv.groupby("outcome").p.transform(bh)
    rv.sort_values(["outcome", "p"]).to_csv(os.path.join(RES, f"O_plasma_{tag}.csv"), index=False)
    return a, rv


def _plate(d, covars):
    return [pd.get_dummies(d.plate, drop_first=True).astype(float).values] if "plate" in covars else []


def family_o():
    E, m = olink_design()
    a, rv = olink_scan(E, m, [], "primary")
    hits = rv[rv.q_review < 0.05]
    fl = []
    hf = m.index[m.is_HF == 1]
    cols = {"NTproBNP": "NTproBNP_log", "6MWT": "6MWT", "handgrip": "handgrip", "psoas_density": "psoas_density"}
    for out, b in hits.groupby("outcome"):
        if out == "HF_vs_control":
            d = m[["is_HF", "age2", "BMI2"]].dropna()
            des = np.column_stack([np.ones(len(d)), d.is_HF.astype(float), d.age2, d.BMI2])
        else:
            d = m.loc[hf, [cols[out], "age2", "BMI2", "eGFR"]].dropna()
            des = np.column_stack([np.ones(len(d)), rn(d[cols[out]].astype(float)), d.age2, d.BMI2, d.eGFR])
        Y = stats.zscore(E.loc[b.protein, d.index].T.values, axis=0)
        for g, p in zip(b.protein, _freedman_lane(Y, des)):
            fl.append({"outcome": out, "protein": g, "p_FL": p})
    pd.DataFrame(fl).to_csv(os.path.join(RES, "O_plasma_hits_freedman_lane.csv"), index=False)
    pc = PCA(1).fit(E.T.values - E.T.values.mean(0))
    s1 = pc.transform(E.T.values - E.T.values.mean(0))[:, 0]
    Ez = E.values - np.outer(E.values @ s1 / (s1 @ s1), s1) * 1.0
    Epc = pd.DataFrame(Ez, index=E.index, columns=E.columns)
    _, rv_pc = olink_scan(Epc, m, [], "S6_noPC1")
    ml = m.copy()
    _, rv_pl = olink_scan(E, ml, ["plate"], "S6_plate")
    sh = pd.crosstab(m.plate, m.is_HF)
    sh.to_csv(os.path.join(RES, "O_plate_by_group.csv"))
    # Q8: plasma DAG1 against every assay within HF
    d = m.loc[hf, ["age2", "BMI2", "eGFR"]].dropna()
    y = stats.zscore(E.loc["DAG1", d.index].values)
    tv = []
    cov = np.column_stack([np.ones(len(d)), d.age2, d.BMI2, d.eGFR])
    Yr = y - cov @ np.linalg.lstsq(cov, y, rcond=None)[0]
    Pm = E.loc[E.index != "DAG1", d.index].T.values
    Pm = (Pm - cov @ np.linalg.lstsq(cov, Pm, rcond=None)[0])
    r = (Pm * Yr[:, None]).sum(0) / (np.linalg.norm(Pm, axis=0) * np.linalg.norm(Yr))
    r = pd.Series(r, index=E.index[E.index != "DAG1"])
    pd.DataFrame({"r_partial_with_DAG1": r, "rank_abs": r.abs().rank(ascending=False)}).sort_values("rank_abs").to_csv(os.path.join(RES, "O_DAG1_partial_all_assays.csv"))
    return rv, rv_pc, rv_pl, r, sh


# ----------------------------------------------------------------------------- Family D
def family_d(X, meta):
    g = glycaemia_table()
    E, m = olink_design()
    rows = []
    h = meta.index[meta.is_HF == 1]
    dm = g.reindex(h).DM_treated
    Xh = X[h]
    for t, genes in [("tissue_R1", MODS["R1_DGC"]), ("tissue_R3", MODS["R3_GLYCO"]), ("tissue_DAG1", ["DAG1"]), ("tissue_CAV3", ["CAV3"])]:
        s = pd.Series(score(Xh, genes), index=h)
        a, b = s[dm == 1], s[dm == 0]
        rows.append({"target": t, "n_DM": len(a), "n_noDM": len(b), "diff": a.mean() - b.mean(), "p_MWU": stats.mannwhitneyu(a, b).pvalue if len(a) > 1 else np.nan})
    hf = m.index[m.is_HF == 1]
    for gene in ["DAG1", "DTNB", "NOS1", "SGCG"]:
        if gene not in E.index:
            continue
        d = pd.DataFrame({"y": E.loc[gene, hf], "dm": g.reindex(hf).DM_treated, "age": m.loc[hf, "age2"], "BMI": m.loc[hf, "BMI2"], "eGFR": m.loc[hf, "eGFR"]}).dropna()
        f = sm.OLS(d.y, sm.add_constant(d[["dm", "age", "BMI", "eGFR"]].astype(float))).fit(cov_type="HC3")
        rows.append({"target": f"plasma_{gene}", "n_DM": int(d.dm.sum()), "n_noDM": int((1 - d.dm).sum()), "diff": f.params["dm"], "p_MWU": f.pvalues["dm"]})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "D_diabetes.csv"), index=False)
    return d


# ----------------------------------------------------------------------------- main
def main():
    X, meta, L, gl, P, gp = load()
    yD = meta.is_HF.values
    yL = (gl != "Donor").values
    keepP = gp.isin(["ICM", "DCM", "HCMrEF", "normal"]).values
    Pc, yP = P.loc[:, keepP], gp[keepP].isin(["ICM", "DCM", "HCMrEF"]).values
    coh = [Cohort("D", X, yD), Cohort("L", L, yL), Cohort("P", Pc, yP)]
    T = family_t(coh, "primary")
    Pr = family_p(coh, "primary")
    # S1 referenced, S2 ANCOVA on sarcomeric score
    ref = lambda M: M - sarc(M)  # noqa: E731
    sens = {}
    c1 = [Cohort(n, ref(M).drop(index=[g for g in R.SARCOMERE if g in M.index]), y) for n, M, y in [("D", X, yD), ("L", L, yL), ("P", Pc, yP)]]
    sens["S1_ref"] = (family_t(c1, "S1_ref"), family_p(c1, "S1_ref"))
    c2 = [Cohort(n, M.drop(index=[g for g in R.SARCOMERE if g in M.index]), y, covar=sarc(M).values) for n, M, y in [("D", X, yD), ("L", L, yL), ("P", Pc, yP)]]
    pr2 = family_p(c2, "S2_ancova")
    # S3 discovery adjusted for log mass and age
    c3 = Cohort("D", X, yD, covar=np.column_stack([meta.log_mass.values, meta.age.values]))
    pr3 = family_p([c3], "S3_discovery_mass_age")
    # S4 PXD restricted to ICM + DCM
    k4 = gp.isin(["ICM", "DCM", "normal"]).values
    c4 = [coh[0], coh[1], Cohort("P", P.loc[:, k4], gp[k4].isin(["ICM", "DCM"]).values)]
    sens["S4_pxd"] = (family_t(c4, "S4_pxd"), family_p(c4, "S4_pxd"))
    fail = {"D": X.loc[:, yD == 1], "L": L.loc[:, yL], "P": Pc.loc[:, yP]}
    Lk = family_l(fail, "DAG1", "DAG1")
    Lk2 = family_l(fail, "DMD", "S5_DMD")
    E_ = family_e(L, gl, P, gp)
    S_ = family_s(P, gp)
    O_, O_pc, O_pl, rDAG, sh = family_o()
    D_ = family_d(X, meta)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print("\n=== T primary\n", T.round(4).to_string())
    print("\n=== P replic q<0.05\n", Pr[Pr.q_replic < .05].sort_values("p_replic")[["gene", "modules", "cohorts", "direction", "p_replic", "q_replic", "pooled_lfc", "ci_lo", "ci_hi", "lfc_D", "lfc_L", "lfc_P"]].round(4).to_string())
    print("\n=== no-change claim\n", Pr[Pr.no_change_claim].gene.tolist())
    print("\n=== L DAG1\n", Lk.round(4).to_string())
    print("\n=== L DMD\n", Lk2.round(4).to_string())
    print("\n=== E\n", E_.round(4).to_string())
    print("\n=== S\n", S_.round(4).to_string())
    print("\n=== O q_review<0.05\n", O_[O_.q_review < .05].round(4).to_string())
    print("\n=== plate\n", sh.to_string())
    print("\n=== MMP9 with DAG1\n", rDAG.get("MMP9"), r"rank", rDAG.abs().rank(ascending=False).get("MMP9"), "of", len(rDAG))
    print("\n=== D\n", D_.round(4).to_string())


if __name__ == "__main__":
    main()
