"""Amendment 8: cohort D, quantities scaling with r^0 (nuclei), r^2 (membrane), r^3 (cytosol); radius change and the proposed mechanism per cardiomyocyte."""
import re, time
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
t0 = time.time()
rng = np.random.default_rng(29)
X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
y = meta.is_HF.values.astype(bool)
N_CM = ["RBM20", "RBM24"]
N_CM_S = ["RBM20", "RBM24", "GATA4"]
N_ALL = [g for g in X.index if isinstance(g, str) and re.match(r"^(H2AC|H2BC|H3C|H4C)", g)]
S = ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"]
S_CORE = [g for g in S if g not in ("SLC2A1", "SLC2A4", "SLC16A1", "CD36", "CACNA1C", "CACNA2D1")]
V = ["LDHB", "PGAM2", "ENO3", "MDH1", "GOT1", "HSPB7", "GPD1L", "PEBP1", "ALDOA", "PKM", "GAPDH", "CAPZA2"]
ix = lambda g: idx(X, g)[0]
I = pd.DataFrame({"N_CM": ix(N_CM), "N_CM_S": ix(N_CM_S), "N_ALL": ix(N_ALL), "S": ix(S), "S_core": ix(S_CORE), "V": ix(V), "DGC": ix(DGC),
                  "CAV3": X.loc["CAV3"] - X.loc["CAV3"].median(), "ACTO": ix(ACTOMYOSIN), "OX": ix(DEF.oxphos(X.index))})
D = pd.DataFrame(index=I.index)
D["membrane_per_CM_nucleus"] = I.S - I.N_CM
D["membrane_per_CM_nucleus_core"] = I.S_core - I.N_CM
D["membrane_per_CM_nucleus_GATA4"] = I.S - I.N_CM_S
D["volume_per_CM_nucleus"] = I.V - I.N_CM
D["log2_r_from_membrane"] = 0.5 * D.membrane_per_CM_nucleus
D["log2_r_from_membrane_core"] = 0.5 * D.membrane_per_CM_nucleus_core
D["log2_r_from_volume"] = D.volume_per_CM_nucleus / 3
D["all_nuclei_per_CM_nucleus"] = I.N_ALL - I.N_CM
D["membrane_per_all_nuclei"] = I.S - I.N_ALL
D["DGC_per_CM_nucleus"] = I.DGC - I.N_CM
D["DGC_per_membrane"] = I.DGC - I.S
D["CAV3_per_membrane"] = I.CAV3 - I.S
D["CAV3_per_CM_nucleus"] = I.CAV3 - I.N_CM
D["actomyosin_per_CM_nucleus"] = I.ACTO - I.N_CM
D["actomyosin_per_DGC"] = I.ACTO - I.DGC
D["actomyosin_per_volume"] = I.ACTO - I.V
D["mito_per_CM_nucleus"] = I.OX - I.N_CM
D["mito_per_volume"] = I.OX - I.V
B = 20000
P = np.array([rng.permutation(y) for _ in range(B)])
rows = []
for c in D.columns:
    v = D[c].values
    d = v[y].mean() - v[~y].mean()
    nd = np.abs((P * v).sum(1) / y.sum() - ((~P) * v).sum(1) / (~y).sum())
    bs = np.array([rng.choice(v[y], y.sum()).mean() - rng.choice(v[~y], (~y).sum()).mean() for _ in range(10000)])
    rows.append({"index": c, "LVAD_minus_CZD": d, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "fold": 2 ** d, "p_perm": (1 + (nd >= abs(d)).sum()) / (B + 1),
                 "rho_mass_in_LVAD": stats.spearmanr(v[y], meta.log_mass.values[y])[0]})
G = pd.DataFrame(rows)
G["q_BH"] = multipletests(G.p_perm, method="fdr_bh")[1]
G.to_csv(RES + "/H19_D_scaling_LVAD_vs_CZD.csv", index=False)
print(G.round(3).to_string(index=False))
a, b = G.set_index("index").loc["log2_r_from_membrane"], G.set_index("index").loc["log2_r_from_volume"]
print(f"radius change: membrane-based x{2**a.LVAD_minus_CZD:.2f} [{2**a.lo:.2f}; {2**a.hi:.2f}], volume-based x{2**b.LVAD_minus_CZD:.2f} [{2**b.lo:.2f}; {2**b.hi:.2f}]")
# per-sample consistency of the two radius estimates, and isometry slope
for lab, s in {"all": np.ones(len(y), bool), "LVAD": y, "CZD": ~y}.items():
    r = stats.spearmanr(D.log2_r_from_membrane[s], D.log2_r_from_volume[s])
    sl = np.polyfit(D.membrane_per_CM_nucleus[s], D.volume_per_CM_nucleus[s], 1)[0]
    print(f"{lab}: rho(r_membrane, r_volume) = {r[0]:+.2f} p {r[1]:.3f}; slope volume on membrane = {sl:.2f} (isometric 1.5)")
F = D[y]
pairs = [("CAV3_per_membrane", "DGC_per_membrane"), ("CAV3_per_membrane", "log2_r_from_membrane"), ("CAV3_per_membrane", "mito_per_volume"), ("CAV3_per_membrane", "actomyosin_per_DGC"),
         ("log2_r_from_membrane", "actomyosin_per_DGC"), ("log2_r_from_membrane", "DGC_per_membrane"), ("log2_r_from_membrane", "mito_per_volume"), ("DGC_per_membrane", "actomyosin_per_DGC")]
W = []
for p, q in pairs:
    r = stats.spearmanr(F[p], F[q])[0]
    nl = np.array([stats.spearmanr(F[p].values, rng.permutation(F[q].values))[0] for _ in range(10000)])
    lo, hi = fisher_ci(r, len(F))
    W.append({"x": p, "y": q, "n": len(F), "rho": r, "lo": lo, "hi": hi, "p_perm": (1 + (np.abs(nl) >= abs(r)).sum()) / 10001})
W = pd.DataFrame(W)
W["q_BH"] = multipletests(W.p_perm, method="fdr_bh")[1]
W.to_csv(RES + "/H19_D_scaling_within_LVAD.csv", index=False)
print(W.round(3).to_string(index=False))
pd.concat([I, D], axis=1).to_csv(RES + "/H19_D_scaling_per_sample.csv")
print("elapsed", round(time.time() - t0, 1))
