"""Amendment 16: flag in-source fragments (Cer from SM, lyso from PC/PE, PA from phospholipids), drop DMPE, recompute lipid classes."""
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
R = R0.merge(R1, on="measure", how="outer", suffixes=("_unfiltered", "_filtered"))
excl0 = lambda r: (r.lo > 0) | (r.hi < 0)  # noqa: E731
R["changed"] = (np.sign(R.diff_log2_unfiltered) != np.sign(R.diff_log2_filtered)) | (R.lo_unfiltered.gt(0) | R.hi_unfiltered.lt(0)) != (R.lo_filtered.gt(0) | R.hi_filtered.lt(0))
Cn.to_csv(RES + "/H28_insource_fragment_candidates.csv", index=False)
R.to_csv(RES + "/H28_classes_filtered_vs_unfiltered.csv", index=False)
print("candidates:", len(Cn), "| called fragments:", len(frag_ids), "| DMPE removed:", int((n.Lipid_class == "DMPE").sum()), "| entities kept:", int(keep.sum()), "of", len(n))
if len(Cn):
    print(Cn.groupby("rule").called.agg(["size", "sum"]).to_string())
    print(Cn[Cn.called].round(3).to_string(index=False))
print(R.round(3).to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
