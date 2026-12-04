"""Amendment 15: checks requested by the reviewers of ijms-4741932 (rules in results/FREEZE.txt)."""
import glob
import gzip
import re
import time
import torch
from tqdm import tqdm
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403

t0 = time.time()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
B, NB = 20000, 10000
S14 = ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"]
CMREF = ["RBM20", "RBM24"]
COLL = ["COL1A1", "COL1A2", "COL3A1"]
ENDO = ["PECAM1", "VWF", "CDH5", "CD34"]

X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
y = meta.is_HF.values.astype(bool)
cen = lambda g: X.loc[g] - X.loc[g].median()  # noqa: E731
s14, u14 = idx(X, S14)
dgc, udgc = idx(X, DGC)
cav = cen("CAV3")
mhc = np.log2((2 ** X.loc[["MYH6", "MYH7"]]).sum()); mhc = mhc - mhc.median()

# permutation and bootstrap machinery shared by all group tests
yt = torch.tensor(y, device=dev)
P = torch.stack([torch.randperm(len(y)) for _ in tqdm(range(B), desc="perms")]).to(dev)
Pm = yt[P].float()
gen = torch.Generator(device="cpu").manual_seed(15)
IA = torch.randint(int(y.sum()), (NB, int(y.sum())), generator=gen).to(dev)
IB = torch.randint(int((~y).sum()), (NB, int((~y).sum())), generator=gen).to(dev)


def group_test(v):
    v = np.asarray(v, dtype=np.float32)
    vt = torch.tensor(v, device=dev)
    d = float(v[y].mean() - v[~y].mean())
    nd = ((Pm * vt).sum(1) / y.sum() - ((1 - Pm) * vt).sum(1) / (~y).sum()).abs().cpu().numpy()
    a, b = torch.tensor(v[y], device=dev), torch.tensor(v[~y], device=dev)
    bs = (a[IA].mean(1) - b[IB].mean(1)).cpu().numpy()
    return {"diff_log2": d, "fold": 2 ** d, "lo": 2 ** np.percentile(bs, 2.5), "hi": 2 ** np.percentile(bs, 97.5), "p_perm": (1 + (nd >= abs(d) - 1e-6).sum()) / (B + 1)}


def family(rows, name):
    G = pd.DataFrame(rows)
    if "p_perm" in G:
        G["q_BH"] = multipletests(G.p_perm, method="fdr_bh")[1]
    G.insert(0, "family", name)
    return G


def spear(a, b, n_adj=0):
    r = stats.spearmanr(a, b)[0]
    lo, hi = fisher_ci(r, len(a), n_adj)
    return r, lo, hi


out = []
# R1 reference stability
out.append(family([{"quantity": g, **group_test(cen(g))} for g in u14 + CMREF], "R1_reference_components"))
out.append(family([{"quantity": f"CAV3_rel_{g}", **group_test(cav - cen(g))} for g in u14 + CMREF], "R1_CAV3_rel_single_reference"))
loo = []
for g in u14:
    r, _ = idx(X, [h for h in u14 if h != g])
    loo.append({"quantity": f"CAV3_rel_S14_without_{g}", **group_test(cav - r)})
    loo.append({"quantity": f"DGC_rel_S14_without_{g}", **group_test(dgc - r)})
L = family(loo, "R1_leave_one_out"); L = L.drop(columns="q_BH")
out.append(L)
# R2 DGC constituents
out.append(family([{"quantity": f"{g}_rel_S14", **group_test(cen(g) - s14)} for g in udgc], "R2_DGC_constituents"))
loo = []
for g in udgc:
    r, _ = idx(X, [h for h in udgc if h != g])
    loo.append({"quantity": f"DGC_without_{g}_rel_S14", **group_test(r - s14)})
out.append(family(loo, "R2_DGC_leave_one_out").drop(columns="q_BH"))
# R4 myosin isoform
out.append(family([{"quantity": "MHC_weighted_per_DGC", **group_test(mhc - dgc)}, {"quantity": "MYH7_per_DGC", **group_test(cen("MYH7") - dgc)},
                    {"quantity": "MYH7_rel_cardiomyocyte", **group_test(cen("MYH7") - idx(X, CMREF)[0])}], "R4_myosin").drop(columns="q_BH"))
# R5 composition proxies
coll, ucoll = idx(X, COLL); endo, uendo = idx(X, ENDO)
out.append(family([{"quantity": "collagen_index", **group_test(coll)}, {"quantity": "endothelial_index", **group_test(endo)}], "R5_composition"))
G = pd.concat(out, ignore_index=True)

# R5 adjusted model: CAV3 relative to S14 ~ group + collagen + endothelium, bootstrap over hearts within groups
v = (cav - s14).values
Z = np.c_[np.ones(len(y)), y.astype(float), coll.values, endo.values]
beta = np.linalg.lstsq(Z, v, rcond=None)[0][1]
rng = np.random.default_rng(15)
bb = []
ia, ib = np.where(y)[0], np.where(~y)[0]
for _ in range(NB):
    s = np.r_[rng.choice(ia, len(ia)), rng.choice(ib, len(ib))]
    bb.append(np.linalg.lstsq(Z[s], v[s], rcond=None)[0][1])
adj = pd.DataFrame([{"family": "R5_adjusted", "quantity": "CAV3_rel_S14_adjusted_collagen_endothelium", "diff_log2": beta, "fold": 2 ** beta,
                     "lo": 2 ** np.percentile(bb, 2.5), "hi": 2 ** np.percentile(bb, 97.5)}])
G = pd.concat([G, adj], ignore_index=True)

# R3 shared denominator, within failing hearts
f = y
R3 = []
r, lo, hi = spear(cav[f], dgc[f]); R3.append({"x": "CAV3_total", "y": "DGC_total", "adjusted_for": "none", "n": int(f.sum()), "rho": r, "lo": lo, "hi": hi})
r, lo, hi = spear(residual(cav[f].values, [s14[f].values]), residual(dgc[f].values, [s14[f].values]), 1)
R3.append({"x": "CAV3_total", "y": "DGC_total", "adjusted_for": "S14_reference", "n": int(f.sum()), "rho": r, "lo": lo, "hi": hi})
r, lo, hi = spear((cav - s14)[f], (dgc - s14)[f]); R3.append({"x": "CAV3_rel_S14", "y": "DGC_rel_S14", "adjusted_for": "none (as in manuscript)", "n": int(f.sum()), "rho": r, "lo": lo, "hi": hi})
R3 = pd.DataFrame(R3)

# R7 lipids and CAV3 in hearts with both layers
F = os.path.expanduser("~/dgc_ijms/external/lipidomics/Publication_ready_deduplicated_lipidomics_matrix.xlsx")
n = pd.read_excel(F, "Deduplicated_Matrix")
bio = [c for c in n.columns if re.fullmatch(r"[LC]\d+", str(c))]
A = n[bio].apply(pd.to_numeric, errors="coerce")
A = A.apply(lambda r: r.fillna(r.min() / 2), axis=1)
tot = A.sum()
CL = {"sphingomyelin": ["PC-Cer[NS]", "PC-Cer[NDS]", "SM"], "glycosphingolipid": ["GM3", "Hex-Cer[NS]", "Hex2-Cer[NS]", "SHex-Cer[NS]"], "ceramide": ["Cer[NS]", "Cer[NMS]", "Cer"]}
S = pd.DataFrame({k: np.log2(A[n.Lipid_class.isin(v).values].sum() / tot) for k, v in CL.items()})
S["Cer_to_SM"] = S.ceramide - S.sphingomyelin
S.index = [("LVAD" + c[1:]) if c.startswith("L") else c for c in S.index]
both = [s for s in X.columns[y] if s in S.index]
c3 = (cav - s14)[both]
R7 = []
for k in ["sphingomyelin", "glycosphingolipid", "Cer_to_SM"]:
    rr = stats.spearmanr(c3, S.loc[both, k])
    lo, hi = fisher_ci(rr[0], len(both))
    R7.append({"x": "CAV3_rel_S14", "y": k, "n": len(both), "rho": rr[0], "lo": lo, "hi": hi, "p": rr[1]})
R7 = pd.DataFrame(R7); R7["q_BH"] = multipletests(R7.p, method="fdr_bh")[1]

# R6 transcripts
ALIAS = {"CAVIN1": "PTRF", "CAVIN2": "SDPR", "CAVIN3": "PRKCDBP", "CAVIN4": "MURC", "POPDC1": "BVES"}
GENES = CAVEOLAR + DGC + S14 + CMREF
fn = sorted(glob.glob(RNA + "magnet/*.csv.gz"))
D = pd.concat([pd.read_csv(x, index_col=0) for x in tqdm(fn, desc="MAGNet")], axis=1)
ens = pd.read_csv(RNA + "rna_tissue_consensus.tsv", sep="\t", usecols=["Gene", "Gene name"]).drop_duplicates().set_index("Gene")["Gene name"]
D = D[D.index.isin(ens.index)]; D.index = D.index.map(ens); D = D[~D.index.duplicated()]
ch, ti = {}, None
for l in gzip.open(RNA + "GSE141910_series_matrix.txt.gz", "rt"):
    if l.startswith("!Sample_title"):
        ti = [x.strip('"\n') for x in l.split("\t")[1:]]
    if l.startswith("!Sample_characteristics_ch1"):
        vv = [x.strip('"\n') for x in l.split("\t")[1:]]
        ch[vv[0].split(":")[0]] = [x.split(": ", 1)[-1] for x in vv]
m = pd.DataFrame(ch, index=ti).reindex(D.columns)
m["age"] = pd.to_numeric(m.age, errors="coerce")
gr = m.etiology.map({"Non-Failing Donor": "NF", "Dilated cardiomyopathy (DCM)": "DCM"})
s = gr.notna().values
Zc = pd.get_dummies(m.loc[s, ["Sex", "race"]], drop_first=True).astype(float); Zc["age"] = m.age[s].fillna(m.age.mean())
Xd = np.c_[np.ones(s.sum()), (gr[s] == "DCM").astype(float).values, Zc.values]
Y = D.loc[:, s].values.T
Bm, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
res = Y - Xd @ Bm
se = np.sqrt((res ** 2).sum(0) / (Y.shape[0] - Xd.shape[1]) * np.linalg.inv(Xd.T @ Xd)[1, 1])
mag = pd.DataFrame({"log2FC": Bm[1], "se": se}, index=D.index)
I = pd.read_pickle(RNA + "reichart/pb_info.pkl"); C = pd.read_parquet(RNA + "reichart/pb_counts.parquet")
CPM = np.log2(C.div(C.sum(axis=1), axis=0) * 1e6 + 1)
i = I[(I.cell == "cardiac muscle cell") & (I.tissue == "heart left ventricle") & (I.n_nuclei >= 50) & I.disease.isin(["normal", "dilated cardiomyopathy"])]
E = CPM.loc[i.index]
x = (i.disease == "dilated cardiomyopathy").astype(float).values
Za = np.c_[np.ones(len(x)), x, (i.sex == "male").astype(float).values, i.assay.str.contains("v3").astype(float).values]
Ba = np.linalg.lstsq(Za, E.values, rcond=None)[0]
ra = E.values - Za @ Ba
sa = np.sqrt((ra ** 2).sum(0) / (len(x) - Za.shape[1]) * np.linalg.pinv(Za.T @ Za)[1, 1])
atl = pd.DataFrame({"log2FC": Ba[1], "se": sa}, index=E.columns)
qa = stats.t.ppf(.975, len(x) - Za.shape[1])
R6 = []
for g in GENES:
    grp = "caveolar" if g in CAVEOLAR else "DGC" if g in DGC else "reference"
    a = ALIAS.get(g, g)
    row = {"gene": g, "set": grp}
    if g in mag.index:
        row.update({"MAGNet_DCM_vs_NF_log2FC": mag.loc[g, "log2FC"], "MAGNet_lo": mag.loc[g, "log2FC"] - 1.96 * mag.loc[g, "se"], "MAGNet_hi": mag.loc[g, "log2FC"] + 1.96 * mag.loc[g, "se"]})
    a = a if a in atl.index else g
    if a in atl.index:
        row.update({"atlas_CM_DCM_vs_normal_log2FC": atl.loc[a, "log2FC"], "atlas_lo": atl.loc[a, "log2FC"] - qa * atl.loc[a, "se"], "atlas_hi": atl.loc[a, "log2FC"] + qa * atl.loc[a, "se"]})
    R6.append(row)
R6 = pd.DataFrame(R6)

G.to_csv(RES + "/H27_D_reviewer_group_tests.csv", index=False)
R3.to_csv(RES + "/H27_D_CAV3_DGC_shared_denominator.csv", index=False)
R7.to_csv(RES + "/H27_D_CAV3_vs_lipids_within_failing.csv", index=False)
R6.to_csv(RES + "/H27_transcripts_caveolar_DGC_reference.csv", index=False)
print("S14 used:", u14, "| DGC used:", udgc, "| collagen:", ucoll, "| endothelial:", uendo, "| hearts with both layers:", len(both))
print(G.round(3).to_string(index=False)); print(R3.round(3).to_string(index=False)); print(R7.round(3).to_string(index=False)); print(R6.round(2).to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
