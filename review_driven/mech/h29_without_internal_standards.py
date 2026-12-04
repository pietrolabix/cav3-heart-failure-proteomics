"""Amendment 17: as amendment 16 (in-source fragments and DMPE removed), plus the six spiked deuterated internal standards removed from every lipid measure."""
import re
import time
import warnings
import torch
from mechlib import *  # noqa: F401,F403
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
t0 = time.time()
F = os.path.expanduser("~/dgc_ijms/external/lipidomics/Publication_ready_deduplicated_lipidomics_matrix.xlsx")
n = pd.read_excel(F, "Deduplicated_Matrix")
bio = [c for c in n.columns if re.fullmatch(r"[LC]\d+", str(c))]
y = np.array([c[0] == "L" for c in bio])
A = n[bio].apply(pd.to_numeric, errors="coerce")
A = A.apply(lambda r: r.fillna(r.min() / 2), axis=1)

CER, SMC = ["Cer[NS]", "Cer[NDS]", "Cer[NMS]", "Cer"], ["PC-Cer[NS]", "PC-Cer[NDS]", "SM"]
PL = {"PC": "LPC", "PE": "LPE"}
PAPAR = ["PC", "PE", "PG", "PI", "PS"]


def chains(name):
    """Acyl/alkyl chains as (C, DB) tuples; sum composition as the total."""
    body = name.split(" ", 1)[1] if " " in name else name
    toks = re.findall(r"(\d+):(\d+)", body)
    ch = [(int(a), int(b)) for a, b in toks]
    return ch, (sum(c for c, _ in ch), sum(d for _, d in ch))


P = n[["Entity_ID", "Lipid_name", "Lipid_class", "RT_min"]].copy()
P["ch"], P["sum"] = zip(*P.Lipid_name.astype(str).map(chains))


def rho_both(i, j):
    a, b = A.iloc[i].values, A.iloc[j].values
    return stats.spearmanr(a[y], b[y])[0], stats.spearmanr(a[~y], b[~y])[0]


cand = []
for i, r in P.iterrows():
    if r.Lipid_class in CER:
        par = P[P.Lipid_class.isin(SMC) & (P["sum"] == r["sum"])]
        rule = "F1_Cer_from_SM"
    elif r.Lipid_class in PL.values():
        pcls = [k for k, v in PL.items() if v == r.Lipid_class][0]
        lyso = r.ch[0] if r.ch else None
        par = P[(P.Lipid_class == pcls) & P.ch.map(lambda c: len(c) < 2 or lyso in c)]
        rule = "F2_lyso_from_" + pcls
    elif r.Lipid_class == "PA":
        par = P[P.Lipid_class.isin(PAPAR) & (P["sum"] == r["sum"])]
        rule = "F3_PA_from_PL"
    else:
        continue
    par = par[(par.RT_min - r.RT_min).abs() <= 0.03]
    for j, q in par.iterrows():
        rl, rc = rho_both(i, j)
        cand.append({"rule": rule, "fragment": r.Lipid_name, "fragment_id": r.Entity_ID, "fragment_RT": r.RT_min, "precursor": q.Lipid_name,
                     "precursor_id": q.Entity_ID, "precursor_RT": q.RT_min, "rho_failing": rl, "rho_control": rc, "called": (rl >= .8) & (rc >= .8)})
Cn = pd.DataFrame(cand)
frag_ids = set(Cn.loc[Cn.called, "fragment_id"]) if len(Cn) else set()
keep = ~n.Entity_ID.isin(frag_ids) & (n.Lipid_class != "DMPE")
IS = n.Lipid_name.astype(str).str.contains(r"\(d[579]\)")
assert IS.sum() == 6, IS.sum()
keep_noIS = keep & ~IS

CLS = {"sphingomyelin": ["PC-Cer[NS]", "PC-Cer[NDS]", "SM"], "glycosphingolipid": ["GM3", "Hex-Cer[NS]", "Hex2-Cer[NS]", "SHex-Cer[NS]"], "ceramide": ["Cer[NS]", "Cer[NMS]", "Cer"],
       "ceramide_phosphate": ["CerP[NS]", "CerP[NDS]", "CerP[NP]"], "PE-ceramide": ["PE-Cer[NS]", "PE-Cer[NDS]"], "sterol_sulfate": ["ST"], "cardiolipin": ["CL", "MLCL"],
       "PC": ["PC"], "PE": ["PE"], "PI": ["PI"], "PG": ["PG"], "PA": ["PA"], "lysoPC": ["LPC"], "lysoPE": ["LPE"], "acylcarnitine": ["AC", "CAR"], "DMPE": ["DMPE"], "MGDG": ["MGDG"]}


def classes(mask):
    tot = A[mask.values].sum()
    S = pd.DataFrame({k: np.log2(A[(n.Lipid_class.isin(v) & mask).values].sum() / tot) for k, v in CLS.items() if (n.Lipid_class.isin(v) & mask).sum()})
    S["Cer_to_SM"] = S.ceramide - S.sphingomyelin
    return S


def test(M, B=20000):
    X = torch.tensor(M.values.T, dtype=torch.float32, device=DEV)
    yy = torch.tensor(y, device=DEV)
    obs = X[:, yy].mean(1) - X[:, ~yy].mean(1)
    g = torch.Generator(device="cpu").manual_seed(1)
    cnt = torch.zeros_like(obs)
    for _ in range(B // 2000):
        Pm = torch.argsort(torch.rand(2000, len(y), generator=g), 1).to(DEV)
        lab = yy[Pm]
        Lm = (X.unsqueeze(1) * lab.unsqueeze(0)).sum(2) / lab.sum(1)
        Cm = (X.unsqueeze(1) * (~lab).unsqueeze(0)).sum(2) / (~lab).sum(1)
        cnt += ((Lm - Cm).abs() >= obs.abs().unsqueeze(1)).sum(1)
    p = ((cnt + 1) / (B + 1)).cpu().numpy()
    a, b = M.values[y], M.values[~y]
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    d = obs.cpu().numpy()
    return pd.DataFrame({"measure": M.columns, "diff_log2": d, "lo": d - 1.98 * se, "hi": d + 1.98 * se, "p_perm": p, "q_BH": multipletests(p, method="fdr_bh")[1]})


R0 = test(classes(pd.Series(True, index=n.index)))
R1 = test(classes(keep))
R2 = test(classes(keep_noIS))
R = R1.merge(R2, on="measure", how="outer", suffixes=("_A16", "_A17"))
excl0 = lambda r: (r.lo > 0) | (r.hi < 0)  # noqa: E731
R["changed"] = (np.sign(R.diff_log2_A16) != np.sign(R.diff_log2_A17)) | ((R.lo_A16.gt(0) | R.hi_A16.lt(0)) != (R.lo_A17.gt(0) | R.hi_A17.lt(0)))
R.to_csv(RES + "/H29_classes_without_IS.csv", index=False)
yl, yc = [c for c in bio if c[0] == "L"], [c for c in bio if c[0] == "C"]
ISt = pd.DataFrame({"standard": n.Lipid_name[IS].values, "class": n.Lipid_class[IS].values,
                    "failing_over_control": (A.loc[IS.values, yl].mean(1) / A.loc[IS.values, yc].mean(1)).values,
                    "p_mannwhitney": [stats.mannwhitneyu(A.loc[i, yl], A.loc[i, yc]).pvalue for i in n.index[IS]]})
ISt.to_csv(RES + "/H29_internal_standards_by_group.csv", index=False)
print(ISt.round(3).to_string(index=False))
# amendment 17b: class signal relative to its matched spiked standard
MATCH = {"sphingomyelin": (["PC-Cer[NS]", "PC-Cer[NDS]", "SM"], "SM 18:1;2O/18:1(d9)"), "lysoPC": (["LPC"], "LPC 18:1(d7)"), "lysoPE": (["LPE"], "LPE 18:1(d7)"),
         "PE": (["PE"], "PE 15:0_18:1(d7)"), "PG": (["PG"], "PG 15:0_18:1(d7)"), "PI": (["PI"], "PI 15:0_18:1(d7)")}
NS = pd.DataFrame({k: np.log2(A[(n.Lipid_class.isin(v) & keep_noIS).values].sum() / A[(n.Lipid_name == s).values].iloc[0]) for k, (v, s) in MATCH.items()})
RN = test(NS)
B = R2.set_index("measure").loc[RN.measure, ["diff_log2", "lo", "hi", "q_BH"]].reset_index()
RN = RN.merge(B, on="measure", suffixes=("_IS", "_share"))
exc = lambda lo, hi: (lo > 0) | (hi < 0)  # noqa: E731
RN["call"] = np.where(np.sign(RN.diff_log2_IS) != np.sign(RN.diff_log2_share), "dependent on normalisation",
                      np.where(exc(RN.lo_IS, RN.hi_IS) & exc(RN.lo_share, RN.hi_share), "robust", "undetermined"))
RN.to_csv(RES + "/H29b_IS_normalised.csv", index=False)
print(RN.round(3).to_string(index=False))
print("entities A16:", int(keep.sum()), "| A17 (no IS):", int(keep_noIS.sum()))
print(R.round(3).to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
