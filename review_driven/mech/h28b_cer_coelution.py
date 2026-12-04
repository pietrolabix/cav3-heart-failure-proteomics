"""Amendment 16b: sensitivity, all ceramides co-eluting with a same-sum sphingomyelin removed."""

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



C = pd.read_csv(RES + "/H28_insource_fragment_candidates.csv")
coel = set(C.loc[C.rule == "F1_Cer_from_SM", "fragment_id"])
cer_all = n.Lipid_class.isin(CER)
print("ceramide entities:", int(cer_all.sum()), "| co-eluting with same-sum SM:", len(coel))
share = A[(cer_all & n.Entity_ID.isin(coel)).values].sum() / A[cer_all.values].sum()
print("share of ceramide signal in co-eluting entities: median", round(float(share.median()), 3), "range", round(float(share.min()), 3), round(float(share.max()), 3))
keep16 = ~n.Entity_ID.isin(set(C.loc[C.called, "fragment_id"])) & (n.Lipid_class != "DMPE")
keep16b = keep16 & ~n.Entity_ID.isin(coel)
R = test(classes(keep16b))
R = R[R.measure.isin(["ceramide", "Cer_to_SM", "sphingomyelin", "glycosphingolipid"])]
R.to_csv(RES + "/H28b_ceramide_coelution_sensitivity.csv", index=False)
print(R.round(3).to_string(index=False))
