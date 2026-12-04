"""Heart lipidomics: L vs C only (H dropped), FDR at class and species level; within L, lipids vs plasma Olink and clinical traits (n<=64)."""
import time, warnings, re
import torch
from mechlib import *  # noqa: F401,F403
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
DEV = torch.device("mps")
t0 = time.time()
F = os.path.expanduser("~/dgc_ijms/external/lipidomics/Publication_ready_deduplicated_lipidomics_matrix.xlsx")
n = pd.read_excel(F, "Deduplicated_Matrix")
rev = pd.read_excel(F, "Annotation_Review")
flag = set(rev.iloc[:, 0].astype(str)) | set(rev.iloc[:, 2].astype(str))
n["good"] = n.Confidence_tier.isin(["A", "B"]) & ~n.Representative_feature.astype(str).isin(flag)
bio = [c for c in n.columns if re.fullmatch(r"[LC]\d+", str(c))]
y = np.array([c[0] == "L" for c in bio])
A = n[bio].apply(pd.to_numeric, errors="coerce")
A = A.fillna(A.min(axis=1) / 2, axis=0) if False else A.apply(lambda r: r.fillna(r.min() / 2), axis=1)
tot = A.sum()
CLS = {"sphingomyelin": ["PC-Cer[NS]", "PC-Cer[NDS]", "SM"], "glycosphingolipid": ["GM3", "Hex-Cer[NS]", "Hex2-Cer[NS]", "SHex-Cer[NS]"], "ceramide": ["Cer[NS]", "Cer[NMS]", "Cer"],
       "ceramide_phosphate": ["CerP[NS]", "CerP[NDS]", "CerP[NP]"], "PE-ceramide": ["PE-Cer[NS]", "PE-Cer[NDS]"], "sterol_sulfate": ["ST"], "cardiolipin": ["CL", "MLCL"],
       "PC": ["PC"], "PE": ["PE"], "PI": ["PI"], "PG": ["PG"], "PA": ["PA"], "lysoPC": ["LPC"], "lysoPE": ["LPE"], "acylcarnitine": ["AC", "CAR"], "DMPE": ["DMPE"], "MGDG": ["MGDG"]}
def classes(mask):
    S = pd.DataFrame({k: np.log2(A[(n.Lipid_class.isin(v) & mask).values].sum() / tot) for k, v in CLS.items() if (n.Lipid_class.isin(v) & mask).sum()})
    S["Cer_to_SM"] = S.ceramide - S.sphingomyelin
    S["caveolar_SM_glyco"] = np.log2(A[(n.Lipid_class.isin(CLS["sphingomyelin"] + CLS["glycosphingolipid"]) & mask).values].sum() / tot)
    return S
def test(M, B=20000):
    X = torch.tensor(M.values.T, dtype=torch.float32, device=DEV)  # features x samples
    yy = torch.tensor(y, device=DEV)
    obs = X[:, yy].mean(1) - X[:, ~yy].mean(1)
    g = torch.Generator(device="cpu").manual_seed(1)
    cnt = torch.zeros_like(obs)
    for _ in range(B // 2000):
        P = torch.argsort(torch.rand(2000, len(y), generator=g), 1).to(DEV)
        lab = yy[P]  # 2000 x samples
        Lm = (X.unsqueeze(1) * lab.unsqueeze(0)).sum(2) / lab.sum(1)
        Cm = (X.unsqueeze(1) * (~lab).unsqueeze(0)).sum(2) / (~lab).sum(1)
        cnt += ((Lm - Cm).abs() >= obs.abs().unsqueeze(1)).sum(1)
    p = ((cnt + 1) / (B + 1)).cpu().numpy()
    a, b = M.values[y], M.values[~y]
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    d = obs.cpu().numpy()
    return pd.DataFrame({"measure": M.columns, "diff_log2_L_minus_C": d, "lo": d - 1.98 * se, "hi": d + 1.98 * se, "p_perm": p, "q_BH": multipletests(p, method="fdr_bh")[1]})
S, S2 = classes(np.ones(len(n), bool)), classes(n.good.values)
rc = test(S).merge(test(S2)[["measure", "diff_log2_L_minus_C", "q_BH"]].rename(columns={"diff_log2_L_minus_C": "diff_tierAB", "q_BH": "q_tierAB"}), on="measure", how="left")
rc.to_csv(RES + "/H15_classes_L_vs_C.csv", index=False)
print("n L", y.sum(), "n C", (~y).sum()); print(rc.sort_values("p_perm").round(4).to_string(index=False))
Sp = np.log2(A.div(tot)).T
Sp.columns = n.Lipid_name.astype(str) + " |" + n.Entity_ID.astype(str)
rs = test(Sp, 20000)
rs["class"] = n.Lipid_class.values
rs["good"] = n.good.values
rs.to_csv(RES + "/H15_species_L_vs_C.csv", index=False)
print("species q<0.05:", int((rs.q_BH < .05).sum()), "of", len(rs), "| up", int(((rs.q_BH < .05) & (rs.diff_log2_L_minus_C > 0)).sum()), "| good-annotation significant", int(((rs.q_BH < .05) & rs.good).sum()))
print(rs[rs.q_BH < .05].groupby("class").diff_log2_L_minus_C.agg(["size", "median"]).sort_values("size", ascending=False).round(2).head(15).to_string())
cav = rs[rs["class"].isin(sum([CLS[k] for k in ["sphingomyelin", "glycosphingolipid", "ceramide", "sterol_sulfate"]], []) + ["PS", "PIP", "PIP2"])]
print(cav.sort_values("p_perm")[["measure", "class", "diff_log2_L_minus_C", "q_BH", "good"]].head(14).round(4).to_string(index=False))

# within L: lipids vs plasma Olink and clinical traits
E, m = olink_design()
olL = {int(re.sub(r"\D", "", i)): i for i in m.index[m.is_HF == 1]}
Lc = [c for c in bio if c.startswith("L") and int(c[1:]) in olL]
ids = [olL[int(c[1:])] for c in Lc]
print("lipid-Olink pairs", len(Lc))
Lmat = S.loc[Lc].reset_index(drop=True)
def rank(v): return pd.DataFrame(v).rank().values
Pm = E[ids].T.values
R1, R2 = rank(Lmat.values), rank(Pm)
R1 = (R1 - R1.mean(0)) / R1.std(0); R2 = (R2 - R2.mean(0)) / R2.std(0)
rho = R1.T @ R2 / len(Lc)
nn = len(Lc)
tt = rho * np.sqrt((nn - 2) / (1 - rho ** 2))
pv = 2 * stats.t.sf(np.abs(tt), nn - 2)
q = multipletests(pv.ravel(), method="fdr_bh")[1].reshape(pv.shape)
O = pd.DataFrame({"lipid_measure": np.repeat(Lmat.columns, Pm.shape[1]), "protein": np.tile(E.index, Lmat.shape[1]), "rho": rho.ravel(), "p": pv.ravel(), "q_all": q.ravel()})
panel = set(DEF.all_proteins())
Op = O[O.protein.isin(panel)].copy()
Op["q_panel"] = multipletests(Op.p, method="fdr_bh")[1]
O.to_csv(RES + "/H15_L_lipids_vs_olink.csv", index=False)
Op.to_csv(RES + "/H15_L_lipids_vs_olink_review_panel.csv", index=False)
print("Olink tests", len(O), "q_all<0.05:", int((O.q_all < .05).sum()), "| review panel tests", len(Op), "q_panel<0.05:", int((Op.q_panel < .05).sum()))
print(O.sort_values("p").head(15).round(5).to_string(index=False))
print(Op.sort_values("p").head(10).round(5).to_string(index=False))
# clinical
cl = ["NTproBNP_log", "handgrip", "6MWT", "psoas_density", "frailty", "sarcopenia", "EAT_volume", "eGFR", "age2", "BMI2"]
rows = []
for k in Lmat.columns:
    for c in cl:
        v = pd.to_numeric(m.loc[ids, c], errors="coerce").values
        ok = ~np.isnan(v)
        r, p = stats.spearmanr(Lmat[k].values[ok], v[ok])
        rows.append({"lipid_measure": k, "trait": c, "n": int(ok.sum()), "rho": r, "p": p})
Cl = pd.DataFrame(rows)
Cl["q"] = multipletests(Cl.p, method="fdr_bh")[1]
Cl.to_csv(RES + "/H15_L_lipids_vs_clinical.csv", index=False)
print("clinical tests", len(Cl), "q<0.05:", int((Cl.q < .05).sum()))
print(Cl.sort_values("p").head(10).round(4).to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
