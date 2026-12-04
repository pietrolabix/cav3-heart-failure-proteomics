"""Amendment 10: cohort D. C1 caveolin-specific loss vs caveolae; C2 severity and heart size within LVAD; C3 exploratory non-linearity."""
import re, os, time
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
t0 = time.time()
rng = np.random.default_rng(41)
X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
y = meta.is_HF.values.astype(bool)
S = ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"]
V = ["LDHB", "PGAM2", "ENO3", "MDH1", "GOT1", "HSPB7", "GPD1L", "PEBP1", "ALDOA", "PKM", "GAPDH", "CAPZA2"]
s_ = idx(X, S)[0]
c = lambda g: X.loc[g] - X.loc[g].median()


def grp(v, B=20000):
    v = np.asarray(v, float)
    d = v[y].mean() - v[~y].mean()
    P = np.array([rng.permutation(y) for _ in range(B)])
    nd = np.abs((P * v).sum(1) / y.sum() - ((~P) * v).sum(1) / (~y).sum())
    bs = np.array([rng.choice(v[y], y.sum()).mean() - rng.choice(v[~y], (~y).sum()).mean() for _ in range(10000)])
    return d, *np.percentile(bs, [2.5, 97.5]), (1 + (nd >= abs(d)).sum()) / (B + 1)


# C1
sh = cm_share()
rows = []
for g in ["CAV3", "CAVIN1", "CAVIN2", "CAVIN3", "CAVIN4", "EHD2", "EHD4", "PACSIN2", "PACSIN3", "BVES", "POPDC2", "CAV1", "CAV2"]:
    if g in X.index:
        d, lo, hi, p = grp(c(g) - s_)
        rows.append({"protein": g, "CM_share_LV_mRNA": round(float(sh.get(g, np.nan)), 2), "per_membrane_log2": d, "lo": lo, "hi": hi, "fold": 2 ** d, "p_perm": p})
for lab, a, b in [("CAV3_to_CAVIN4", "CAV3", "CAVIN4"), ("CAV3_to_CAVIN1", "CAV3", "CAVIN1"), ("CAV3_to_PACSIN3", "CAV3", "PACSIN3"), ("CAV3_to_EHD2", "CAV3", "EHD2")]:
    if b in X.index:
        d, lo, hi, p = grp(c(a) - c(b))
        rows.append({"protein": lab, "per_membrane_log2": d, "lo": lo, "hi": hi, "fold": 2 ** d, "p_perm": p})
C1 = pd.DataFrame(rows)
C1["q_BH"] = multipletests(C1.p_perm, method="fdr_bh")[1]
C1.to_csv(RES + "/H21_D_caveolin_specific.csv", index=False)
print(C1.round(3).to_string(index=False))

# C2 and C3 within LVAD
I = pd.DataFrame({"CAV3_per_membrane": c("CAV3") - s_, "DGC_per_membrane": idx(X, DGC)[0] - s_, "actomyosin_per_DGC": idx(X, ACTOMYOSIN)[0] - idx(X, DGC)[0],
                  "width_V_per_S": idx(X, V)[0] - s_, "CAVIN4_per_membrane": c("CAVIN4") - s_ if "CAVIN4" in X.index else np.nan})
b = pd.read_excel(os.path.expanduser("~/Downloads/bdanych-11.xlsx"), "Arkusz4", header=1)[["SampleID", "RV volume", "Atria Volume"]]
b["k"] = b.SampleID.astype(str).str.replace(r"\D", "", regex=True)
b = b[b.SampleID.astype(str).str.upper().str.startswith("L")].drop_duplicates("k").set_index("k")
F = I[y].copy()
F["NTproBNP_log"] = meta.NTproBNP_log[y].values
num = [re.sub(r"\D", "", i) for i in F.index]
F["atria_volume"] = pd.to_numeric(b["Atria Volume"].reindex(num), errors="coerce").values
F["RV_volume"] = pd.to_numeric(b["RV volume"].reindex(num), errors="coerce").values
et = pd.read_excel(os.path.expanduser("~/dgc_ijms/sources/12_glikemia_cukrzyca.xlsx"), "baza calosc w jednym arkuszu", usecols=lambda x: x in ("Patient", "Etiologia"))
et.index = et.Patient.astype(str).str.strip()
F["ICM"] = et[~et.index.duplicated()].Etiologia.reindex(F.index).astype(str).str.upper().str.contains("ICM|NIEDOKRW").values
W = []
for m_ in ["CAV3_per_membrane", "DGC_per_membrane", "actomyosin_per_DGC", "width_V_per_S"]:
    for t in ["NTproBNP_log", "atria_volume", "RV_volume"]:
        f = F[[m_, t]].dropna()
        r = stats.spearmanr(f[m_], f[t])[0]
        nl = np.array([stats.spearmanr(f[m_].values, rng.permutation(f[t].values))[0] for _ in range(10000)])
        lo, hi = fisher_ci(r, len(f))
        W.append({"index": m_, "trait": t, "n": len(f), "rho": r, "lo": lo, "hi": hi, "p_perm": (1 + (np.abs(nl) >= abs(r)).sum()) / 10001})
W = pd.DataFrame(W)
W["q_BH"] = multipletests(W.p_perm, method="fdr_bh")[1]
W.to_csv(RES + "/H21_D_severity_within_LVAD.csv", index=False)
print(W.round(3).to_string(index=False))
print("ICM hearts:", int(F.ICM.sum()), "| values ICM vs others (means):")
print(F.groupby("ICM")[["CAV3_per_membrane", "DGC_per_membrane", "actomyosin_per_DGC", "width_V_per_S"]].mean().round(2).to_string())
Q = []
for m_ in ["CAV3_per_membrane", "DGC_per_membrane", "actomyosin_per_DGC", "width_V_per_S"]:
    f = F[[m_, "NTproBNP_log"]].dropna()
    xx = (f.NTproBNP_log - f.NTproBNP_log.mean()).values
    yy = f[m_].values
    def q2(yv):
        Z = np.c_[np.ones(len(xx)), xx, xx ** 2]
        return np.linalg.lstsq(Z, yv, rcond=None)[0][2]
    ob = q2(yy)
    Z1 = np.c_[np.ones(len(xx)), xx]
    fit = Z1 @ np.linalg.lstsq(Z1, yy, rcond=None)[0]
    res = yy - fit
    nl = np.array([q2(fit + rng.permutation(res)) for _ in range(10000)])
    Q.append({"index": m_, "n": len(f), "quadratic_coef": ob, "p_perm_residual": (1 + (np.abs(nl) >= abs(ob)).sum()) / 10001})
Q = pd.DataFrame(Q)
Q.to_csv(RES + "/H21_D_nonlinearity_exploratory.csv", index=False)
print(Q.round(3).to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
