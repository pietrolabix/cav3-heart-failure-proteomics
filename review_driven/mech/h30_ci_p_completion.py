"""Amendment 17c: p values and intervals for Results estimates that lacked them; lipid sensitivity analyses on the amendment 17 matrix."""
import re
import warnings
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
warnings.filterwarnings("ignore")
rng = np.random.default_rng(17)
NP = 10000
S14 = ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"]
S8 = [g for g in S14 if g not in ("SLC2A1", "SLC2A4", "SLC16A1", "CD36", "CACNA1C", "CACNA2D1")]
X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
y = meta.is_HF.values.astype(bool)
cen = lambda g: X.loc[g] - X.loc[g].median()  # noqa: E731
s14, _ = idx(X, S14); s8, _ = idx(X, S8); cm, _ = idx(X, ["RBM20", "RBM24"]); dgc, _ = idx(X, DGC)
coll, _ = idx(X, ["COL1A1", "COL1A2", "COL3A1"]); endo, _ = idx(X, ["PECAM1", "VWF", "CDH5", "CD34"])
cav = cen("CAV3")


def perm_rho(a, b, k=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.spearmanr(a, b)[0]
    rb = pd.Series(b).rank().values
    ra = pd.Series(a).rank().values
    null = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(NP)])
    lo, hi = fisher_ci(r, len(a), k)
    return {"rho": r, "lo": lo, "hi": hi, "p_perm": (1 + (np.abs(null) >= abs(r) - 1e-12).sum()) / (NP + 1)}


rows = []
f = y
for nm, ref in [("S14", s14), ("S8", s8), ("CMREF", cm)]:
    rows.append({"what": f"CAV3 vs reference {nm}, within failing", **perm_rho(cav[f], ref[f])})
rows.append({"what": "CAV3 total vs DGC total, within failing", **perm_rho(cav[f], dgc[f])})
rows.append({"what": "CAV3 total vs DGC total adjusted for S14, within failing",
             **perm_rho(residual(cav[f].values, [s14[f].values]), residual(dgc[f].values, [s14[f].values]), 1)})
# Freedman-Lane permutation for the group coefficient adjusted for collagen and endothelium
v = (cav - s14).values
Z0 = np.c_[np.ones(len(y)), coll.values, endo.values]
Z = np.c_[np.ones(len(y)), y.astype(float), coll.values, endo.values]
beta = np.linalg.lstsq(Z, v, rcond=None)[0][1]
fit0 = Z0 @ np.linalg.lstsq(Z0, v, rcond=None)[0]; e0 = v - fit0
nb = np.array([np.linalg.lstsq(Z, fit0 + rng.permutation(e0), rcond=None)[0][1] for _ in range(20000)])
rows.append({"what": "CAV3 rel S14 adjusted for collagen and endothelium (group coefficient, log2)", "rho": beta, "p_perm": (1 + (np.abs(nb) >= abs(beta)).sum()) / 20001})
# transcripts: p from model standard errors
t = pd.read_csv(RES + "/H27_transcripts_caveolar_DGC_reference.csv").set_index("gene").loc["CAV3"]
se_m = (t.MAGNet_hi - t.MAGNet_lo) / (2 * 1.96)
rows.append({"what": "CAV3 mRNA MAGNet DCM vs NF (log2)", "rho": t.MAGNet_DCM_vs_NF_log2FC, "p_perm": 2 * stats.norm.sf(abs(t.MAGNet_DCM_vs_NF_log2FC) / se_m)})
qa = stats.t.ppf(.975, 67 - 4); se_a = (t.atlas_hi - t.atlas_lo) / (2 * qa)
rows.append({"what": "CAV3 mRNA atlas CM DCM vs normal (log2)", "rho": t.atlas_CM_DCM_vs_normal_log2FC, "p_perm": 2 * stats.t.sf(abs(t.atlas_CM_DCM_vs_normal_log2FC) / se_a, 63)})
O = pd.DataFrame(rows)

# lipids on the amendment 17 matrix
F = os.path.expanduser("~/dgc_ijms/external/lipidomics/Publication_ready_deduplicated_lipidomics_matrix.xlsx")
n = pd.read_excel(F, "Deduplicated_Matrix")
bio = [c for c in n.columns if re.fullmatch(r"[LC]\d+", str(c))]
yl = np.array([c[0] == "L" for c in bio])
A = n[bio].apply(pd.to_numeric, errors="coerce").apply(lambda r: r.fillna(r.min() / 2), axis=1)
C = pd.read_csv(RES + "/H28_insource_fragment_candidates.csv")
IS = n.Lipid_name.astype(str).str.contains(r"\(d[579]\)")
keep = ~n.Entity_ID.isin(set(C.loc[C.called, "fragment_id"])) & (n.Lipid_class != "DMPE") & ~IS
coel = set(C.loc[C.rule == "F1_Cer_from_SM", "fragment_id"])
CL = {"sphingomyelin": ["PC-Cer[NS]", "PC-Cer[NDS]", "SM"], "glycosphingolipid": ["GM3", "Hex-Cer[NS]", "Hex2-Cer[NS]", "SHex-Cer[NS]"], "ceramide": ["Cer[NS]", "Cer[NMS]", "Cer"]}


def lip(mask):
    tot = A[mask.values].sum()
    S = pd.DataFrame({k: np.log2(A[(n.Lipid_class.isin(v) & mask).values].sum() / tot) for k, v in CL.items()})
    S["Cer_to_SM"] = S.ceramide - S.sphingomyelin
    return S


def welch(M, yy):
    out = []
    for k in M:
        a, b = M[k].values[yy], M[k].values[~yy]
        d = a.mean() - b.mean(); se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        ab = np.r_[a, b]; nl = len(a)
        null = np.array([(lambda p: p[:nl].mean() - p[nl:].mean())(rng.permutation(ab)) for _ in range(20000)])
        out.append({"measure": k, "diff_log2": d, "lo": d - 1.98 * se, "hi": d + 1.98 * se, "p_perm": (1 + (np.abs(null) >= abs(d) - 1e-12).sum()) / 20001})
    return pd.DataFrame(out)


S17 = lip(keep)
W16b = welch(lip(keep & ~n.Entity_ID.isin(coel)), yl).assign(analysis="coelution_removed_A17")
c29 = np.array([b != "C29" for b in bio])
W16c = welch(lip(keep)[c29], yl[c29]).assign(analysis="without_C29_A17")
S17.index = [("LVAD" + c[1:]) if c.startswith("L") else c for c in S17.index]
both = [s for s in X.columns[y] if s in S17.index]
c3 = (cav - s14)[both]
R7 = pd.DataFrame([{"what": f"CAV3 rel S14 vs {k} (A17), hearts with both layers", **perm_rho(c3.values, S17.loc[both, k].values)} for k in ["sphingomyelin", "glycosphingolipid", "Cer_to_SM"]])
R7["q_BH"] = multipletests(R7.p_perm, method="fdr_bh")[1]
O = pd.concat([O, R7], ignore_index=True)
O.to_csv(RES + "/H30_ci_p_completion.csv", index=False)
pd.concat([W16b, W16c]).to_csv(RES + "/H30_lipid_sensitivity_A17.csv", index=False)
pd.set_option("display.width", 250)
print(O.round(4).to_string(index=False)); print(pd.concat([W16b, W16c]).round(4).to_string(index=False)); print("hearts with both layers:", len(both))
