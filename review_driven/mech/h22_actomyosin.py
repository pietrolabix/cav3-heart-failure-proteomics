"""Amendment 11: why actomyosin per cardiomyocyte nucleus falls in cohort D."""
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
rng = np.random.default_rng(43)
X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
y = meta.is_HF.values.astype(bool)
cen = lambda g: X.loc[g] - X.loc[g].median()
wsum = lambda gs: np.log2((2 ** X.loc[[g for g in gs if g in X.index]]).sum())
V = idx(X, ["LDHB", "PGAM2", "ENO3", "MDH1", "GOT1", "HSPB7", "GPD1L", "PEBP1", "ALDOA", "PKM", "GAPDH", "CAPZA2"])[0]
S = idx(X, ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"])[0]
NCM = idx(X, ["RBM20", "RBM24"])[0]
ACTO_eq = idx(X, ACTOMYOSIN)[0]
MHC = wsum(["MYH6", "MYH7"]); MHC = MHC - MHC.median()
ACT = cen("ACTA1")
groups = {"thick": ["MYL2", "MYL3", "MYBPC3"], "thin": ["TPM1", "TNNT2", "TNNI3", "TNNC1"], "Zdisc": ["ACTN2", "LDB3", "MYOZ2", "TCAP", "CSRP3", "NEBL"], "Mband": ["MYOM1", "MYOM2", "OBSCN"],
          "proteasome": [g for g in X.index if isinstance(g, str) and (g.startswith("PSMA") or g.startswith("PSMB")) and len(g) == 5]}
Q = {"actomyosin_equal_weight": ACTO_eq, "MHC_weighted(MYH6+MYH7)": MHC, "sarcomeric_actin(ACTA1 group)": ACT, "TTN": cen("TTN")}
for k, g in groups.items():
    Q[k] = idx(X, g)[0]
for g in ["MYH6", "MYH7", "MYL4", "MYL7", "TNNI1", "TPM2", "DES", "TRIM63", "SQSTM1", "MAP1LC3B", "CAPN1", "CAPN2", "CTSB", "RBM20", "RBM24", "ACTB", "ACTG1"]:
    Q[g] = cen(g)
print("MYH6 share of MHC signal in donors:", round(float((2 ** X.loc["MYH6", ~y] / (2 ** X.loc["MYH6", ~y] + 2 ** X.loc["MYH7", ~y])).mean()), 3))
B = 20000
P = np.array([rng.permutation(y) for _ in range(B)])
rows = []
for k, q in Q.items():
    for norm, den in [("per_total", 0), ("per_volume", V), ("per_CM_nucleus", NCM), ("per_membrane", S)]:
        if k in ("RBM20", "RBM24") and norm == "per_CM_nucleus":
            continue
        if k in ("TRIM63", "SQSTM1", "MAP1LC3B", "CAPN1", "CAPN2", "CTSB", "proteasome") and norm not in ("per_total", "per_CM_nucleus"):
            continue
        v = (q - den).values
        d = v[y].mean() - v[~y].mean()
        nd = np.abs((P * v).sum(1) / y.sum() - ((~P) * v).sum(1) / (~y).sum())
        bs = np.array([rng.choice(v[y], y.sum()).mean() - rng.choice(v[~y], (~y).sum()).mean() for _ in range(5000)])
        rows.append({"quantity": k, "normalisation": norm, "fold": 2 ** d, "lo": 2 ** np.percentile(bs, 2.5), "hi": 2 ** np.percentile(bs, 97.5), "p_perm": (1 + (nd >= abs(d)).sum()) / (B + 1)})
R = pd.DataFrame(rows)
R["q_BH"] = multipletests(R.p_perm, method="fdr_bh")[1]
R.to_csv(RES + "/H22_D_actomyosin_decomposition.csv", index=False)
print(R.pivot_table(index="quantity", columns="normalisation", values="fold", sort=False)[["per_total", "per_volume", "per_CM_nucleus", "per_membrane"]].round(2).to_string())
print(R.pivot_table(index="quantity", columns="normalisation", values="q_BH", sort=False)[["per_total", "per_volume", "per_CM_nucleus", "per_membrane"]].round(3).to_string())
print(R[R.quantity.isin(["MHC_weighted(MYH6+MYH7)", "sarcomeric_actin(ACTA1 group)", "actomyosin_equal_weight", "MYH6", "MYH7", "RBM20", "RBM24"])].round(3).to_string(index=False))
