"""CAV3 and partners in public proteomes by aetiology and ventricle. Local files only.
Sydney bank (Comm Biol 2024, ICM-DM study) may overlap Li 2020, so it is not treated as independent of L."""
import time
import warnings
import torch
from mechlib import *  # noqa: F401,F403

DEV = torch.device("mps")
T0 = time.time()
torch.manual_seed(31)

warnings.filterwarnings("ignore")
PP = os.path.expanduser("~/dgc_ijms/external/public_prot/")
GENES = ["CAV3", "DMD", "DAG1", "DYSF", "CAVIN1", "CAVIN4", "POPDC1", "POPDC2", "BVES", "TRIM72", "ATP2A2", "SGCE", "UTRN", "HSPG2"]
REF = [g for g in markers()["cardiomyocyte"] if g not in CAVEOLAR + TSYSTEM]
rng = np.random.default_rng(31)
rows = []


def boot_means(M, B):
    """Bootstrap column means with NaN handling on the GPU: proteins by replicates."""
    n = M.shape[1]
    idx = torch.randint(0, n, (B, n), device=DEV)
    v, ok = torch.nan_to_num(M), (~torch.isnan(M)).float()
    return _bm(v, ok, idx)


def _bm(v, ok, idx):
    s, c = v[:, idx].sum(2), ok[:, idx].sum(2)
    return torch.where(c > 0, s / c.clamp(min=1), torch.full_like(s, float("nan")))


def nanmedian0(x):
    """Median over proteins for each replicate, NaN ignored."""
    nv = (~torch.isnan(x)).sum(0)
    s = torch.sort(torch.nan_to_num(x, nan=1e9), dim=0).values
    return s.gather(0, ((nv - 1) // 2).clamp(min=0).unsqueeze(0)).squeeze(0)


def effect(ds, label, A, case, ctrl, indep, B=10000):
    """A: proteins by samples, log2. Welch interval for the change, GPU bootstrap for the excess over cardiomyocyte proteins."""
    a, b = A[case], A[ctrl]
    R = [g for g in REF if g in A.index and A.loc[g, case + ctrl].notna().mean() > .7]
    if len(R) < 20:
        print(ds, label, "too few reference proteins", len(R))
        return
    med = float((a.loc[R].mean(axis=1) - b.loc[R].mean(axis=1)).median())
    G = [g for g in GENES if g in A.index and a.loc[g].notna().sum() >= 3 and b.loc[g].notna().sum() >= 3]
    if not G:
        return
    Ta = torch.tensor(a.loc[G + R].values, dtype=torch.float32, device=DEV)
    Tb = torch.tensor(b.loc[G + R].values, dtype=torch.float32, device=DEV)
    D = boot_means(Ta, B) - boot_means(Tb, B)
    ex = (D[:len(G)] - nanmedian0(D[len(G):])).cpu().numpy()
    for j, g in enumerate(G):
        x, y = a.loc[g].dropna().values, b.loc[g].dropna().values
        d = x.mean() - y.mean()
        v1, v2 = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        se = np.sqrt(v1 + v2)
        df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x) - 1) + v2 ** 2 / (len(y) - 1))
        q = stats.t.ppf(.975, df)
        rows.append({"dataset": ds, "contrast": label, "independent_of_L": indep, "gene": g, "n_case": len(x), "n_ctrl": len(y), "lfc": d, "lo": d - q * se, "hi": d + q * se,
                     "reference_median": med, "excess": d - med, "ex_lo": np.nanpercentile(ex[j], 2.5), "ex_hi": np.nanpercentile(ex[j], 97.5), "n_ref": len(R)})


# Sydney LV and RV, merged 2018 and 2020 sets
d = pd.read_excel(PP + "commbio/moesm4.xls", sheet_name="Supplementary Data 1", header=1)
d = d[~d.iloc[:, 0].astype(str).duplicated()].set_index(d.columns[0]).apply(pd.to_numeric, errors="coerce")
m = pd.read_excel(PP + "commbio/moesm4.xls", sheet_name="Supplementary Data 2", header=1).set_index("Sample")
print(pd.crosstab(m.Condition, m.Location).to_dict())
for loc in ["LV", "RV"]:
    ctrl = list(m.index[(m.Condition == "Donor") & (m.Location == loc)])
    for c in ["DCM", "ICM"]:
        effect("Sydney_CommBiol", f"{c} {loc}", d, list(m.index[(m.Condition == c) & (m.Location == loc)]), ctrl, False)

# Sydney ICM with and without diabetes
c = pd.read_excel(PP + "pxd052878/ICM-DM_study_proteomic_normalised_LOG2_data.xlsx", header=None)
cond = c.iloc[2, 1:].values
ids = c.iloc[1, 1:].astype(str).values
body = c.iloc[6:].copy()
body = body[~body[0].astype(str).duplicated()].set_index(0)
body.columns = ids
body = body.apply(pd.to_numeric, errors="coerce")
print(pd.Series(cond).value_counts().to_dict())
ctl = list(ids[cond == "Donor"])
for k in pd.unique(cond):
    if k != "Donor":
        effect("Sydney_ICMDM", f"{k} LV", body, list(ids[cond == k]), ctl, False)

# Independent LV and RV with RV dysfunction groups
des = pd.read_excel(PP + "pxd043768/RAWs_Description.xlsx", header=0)
L_ = des.iloc[:, :4].dropna()
R_ = des.iloc[:, 5:9].dropna()
L_.columns = R_.columns = ["raw", "side", "group", "patient"]
print(L_.group.value_counts().to_dict())
for side, tab, f in (("LV", L_, "Left"), ("RV", R_, "Right")):
    p = pd.read_csv(PP + f"pxd043768/{f}_Ventricle_proteinGroups.txt", sep="\t", low_memory=False)
    p.columns = [c.replace("﻿", "") for c in p.columns]
    p = p[p["Reverse"].isna() & p["Potential contaminant"].isna() & p["Only identified by site"].isna()]
    p["g"] = p["Fasta headers"].astype(str).str.extract(r"GN=(\S+)")[0]
    p = p[p["Protein IDs"].astype(str).str.count("sp\\|") == 1].dropna(subset=["g"]).drop_duplicates("g").set_index("g")
    col = "LFQ intensity" if any(c.startswith("LFQ intensity ") for c in p.columns) else "Intensity"
    names = {int(r.raw): f"{col} {int(r.raw):02d}" for r in tab.itertuples()}
    Q = p[[v for v in names.values() if v in p.columns]].replace(0, np.nan).astype(float)
    Q = np.log2(Q)
    Q = Q - Q.median() + Q.median().median()
    print(side, col, Q.shape, "CAV3 observed in", int(Q.loc["CAV3"].notna().sum()) if "CAV3" in Q.index else 0)
    s = pd.Series(tab.group.values, index=[names[int(r)] for r in tab.raw])
    gs = list(pd.unique(s))
    ctrl_lab = [g for g in gs if g.lower().startswith(("control", "donor", "nf", "non", "ctrl", "unused"))]
    print(side, gs, "control label", ctrl_lab)
    ct = list(s.index[s == ctrl_lab[0]])
    for k in gs:
        if k != ctrl_lab[0]:
            effect("PXD043768", f"{k} {side}", Q, list(s.index[s == k]), ct, True)
    effect("PXD043768", f"all HFrEF {side}", Q, list(s.index[s != ctrl_lab[0]]), ct, True)

# Rat: aortic banding (LV) and pulmonary banding (RV), hypertrophy and failure, plex removed
r = pd.read_excel(PP + "pxd047022/AOB_PAB_LVRV_TMT_RAT_MOUSE_HUMAN_Protein_ID.xlsx")
r = r[r.Species == "Rattus norvegicus"].dropna(subset=["Gene Name"])
r["G"] = r["Gene Name"].astype(str).str.extract(r"([A-Za-z0-9-]+)")[0].str.upper()
r = r.drop_duplicates("G").set_index("G")
cols = [c for c in r.columns if c.startswith(("LV_", "RV_"))]
Q = np.log2(r[cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan))
t = pd.read_excel(PP + "pxd047022/TMT_Labelling_Plan.xlsx", header=None)
plex = {}
for j in range(2, t.shape[1]):
    if str(t.iloc[0, j]).startswith("Mix"):
        for v in t.iloc[1:17, j].astype(str):
            f = v.split()
            if len(f) == 3:
                plex[f"{f[2]}_{f[0]}_{f[1]}"] = t.iloc[0, j]
ok = [c for c in cols if c in plex]
print("rat channels", len(cols), "mapped", len(ok), "plexes", len(set(plex.values())))
Q = Q[ok]
grp = pd.Series([c.split("_")[0] + "|" + c.split("_")[1] for c in ok], index=ok)
Dg = pd.get_dummies(grp).astype(float).values
Dp = pd.get_dummies(pd.Series([plex[c] for c in ok])).astype(float).values[:, 1:]
Z = np.c_[Dg, Dp]
Qf = Q[Q.notna().mean(axis=1) > .8]
Y = Qf.T.fillna(Qf.mean(axis=1)).T.values
B = np.linalg.lstsq(Z, Y.T, rcond=None)[0]
Y2 = Y - (Dp @ B[Dg.shape[1]:, :]).T
Qc = pd.DataFrame(Y2, index=Qf.index, columns=ok)
print(grp.value_counts().sort_index().to_dict())
for lab, ca, ct in [("AOB hypertrophy LV", "LV|AOB-H", "LV|Sham-H"), ("AOB failure LV", "LV|AOB-F", "LV|Sham-LF"), ("AOB failure RV", "RV|AOB-F", "RV|Sham-LF"), ("PAB hypertrophy RV", "RV|PAB-H", "RV|Sham-H"), ("PAB failure RV", "RV|PAB-F", "RV|Sham-RF"), ("PAB failure LV", "LV|PAB-F", "LV|Sham-RF")]:
    effect("Rat_PXD047022", lab, Qc, list(grp.index[grp == ca]), list(grp.index[grp == ct]), True)

T_ = pd.DataFrame(rows)
T_.to_csv(RES + "/H10_public_proteomes.csv", index=False)
print(T_[T_.gene == "CAV3"][["dataset", "contrast", "n_case", "n_ctrl", "lfc", "lo", "hi", "excess", "ex_lo", "ex_hi", "n_ref"]].round(2).to_string(index=False))
print(T_.pivot_table(index=["dataset", "contrast"], columns="gene", values="lfc", sort=False)[[g for g in ["CAV3", "POPDC2", "BVES", "POPDC1", "CAVIN1", "CAVIN4", "DMD", "DAG1", "DYSF", "ATP2A2", "SGCE", "UTRN"] if g in T_.gene.unique()]].round(2).to_string())
print(T_[(T_.dataset == "Rat_PXD047022") & T_.gene.isin(["CAV3", "POPDC1", "POPDC2", "BVES", "CAVIN1", "CAVIN4", "DMD", "DAG1", "DYSF", "ATP2A2"])].pivot_table(index="contrast", columns="gene", values="lfc", sort=False).round(2).to_string())
print(T_[(T_.dataset == "Rat_PXD047022") & (T_.gene == "CAV3")][["contrast", "n_case", "n_ctrl", "lfc", "lo", "hi", "excess", "ex_lo", "ex_hi", "n_ref"]].round(2).to_string(index=False))


def repool(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    w = 1 / s ** 2
    m0 = (w * y).sum() / w.sum()
    Q = (w * (y - m0) ** 2).sum()
    tau = max(0, (Q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w2 = 1 / (s ** 2 + tau)
    m, se = (w2 * y).sum() / w2.sum(), 1 / np.sqrt(w2.sum())
    k = len(y)
    q = stats.t.ppf(.975, k - 1) if k > 1 else 1.96
    return m, m - 1.96 * se, m + 1.96 * se, m - q * se, m + q * se, stats.chi2.sf(Q, k - 1) if k > 1 else np.nan


ours = pd.read_csv(RES + "/H1_CAV3_excess_over_cardiomyocyte.csv")
ours = ours.assign(s=(ours.ci_hi - ours.ci_lo) / 3.92)
T_["se_ex"] = (T_.ex_hi - T_.ex_lo) / 3.92
def get(ds, con, g):
    b = T_[(T_.dataset == ds) & (T_.contrast == con) & (T_.gene == g)]
    return (b.excess.iloc[0], b.se_ex.iloc[0]) if len(b) else None
res = []
for g in ["CAV3", "BVES", "POPDC2", "DAG1", "DYSF", "SGCE", "UTRN", "ATP2A2"]:
    o = ours[(ours.cohort == "D") & (ours.gene == ("POPDC1" if g == "BVES" else g))]
    l = ours[(ours.cohort == "L") & (ours.gene == ("POPDC1" if g == "BVES" else g))]
    base = [(o.excess_over_CM.iloc[0], o.s.iloc[0], "D")] if len(o) else []
    pxd = get("PXD043768", "all HFrEF LV", g)
    if pxd:
        base.append((*pxd, "PXD043768"))
    for lab, syd in {"with_Li": (l.excess_over_CM.iloc[0], l.s.iloc[0]) if len(l) else None, "with_Sydney_ICM": get("Sydney_CommBiol", "ICM LV", g), "with_Sydney_DCM": get("Sydney_CommBiol", "DCM LV", g)}.items():
        e = base + ([(*syd, lab)] if syd else [])
        if len(e) >= 2:
            m, a, b_, at, bt, ph = repool([x[0] for x in e], [x[1] for x in e])
            res.append({"gene": g, "bank_choice": lab, "k": len(e), "cohorts": ",".join(x[2] for x in e), "by_cohort": " / ".join(f"{x[0]:+.2f}" for x in e), "excess_pooled": m, "lo": a, "hi": b_, "lo_t": at, "hi_t": bt, "p_het": ph})
P_ = pd.DataFrame(res)
P_.to_csv(RES + "/H10_pooled_independent_banks.csv", index=False)
print(P_.round(2).to_string(index=False))
# ventricle and aetiology contrasts inside one experiment
for g in ["CAV3", "BVES", "POPDC2"]:
    for a, b_, lab in [(("Sydney_CommBiol", "ICM LV"), ("Sydney_CommBiol", "DCM LV"), "ICM-DCM LV"), (("Sydney_CommBiol", "ICM RV"), ("Sydney_CommBiol", "ICM LV"), "RV-LV in ICM"), (("Sydney_CommBiol", "DCM RV"), ("Sydney_CommBiol", "DCM LV"), "RV-LV in DCM"), (("PXD043768", "all HFrEF RV"), ("PXD043768", "all HFrEF LV"), "RV-LV PXD043768")]:
        x, y = get(*a, g), get(*b_, g)
        if x and y:
            d, se = x[0] - y[0], np.hypot(x[1], y[1])
            print(g, lab, round(d, 2), [round(d - 1.96 * se, 2), round(d + 1.96 * se, 2)])
print("elapsed s", round(time.time() - T0, 1))
