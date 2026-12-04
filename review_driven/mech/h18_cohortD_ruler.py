"""Amendment 7: cohort D only. Volume = total protein, nuclei = histones (proteomic ruler); surface, DGC, CAV3 and mitochondria per volume, per surface and per nucleus."""
import re, time
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
t0 = time.time()
rng = np.random.default_rng(23)
X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
L = 2 ** X
tot = L.sum()
y = meta.is_HF.values.astype(bool)
HIST = [g for g in X.index if isinstance(g, str) and re.match(r"^(H2AC|H2BC|H3C|H4C|H2AZ|H3-3|H2AX|H2AJ|H1-|MACROH2A|H3-|H2BU|H4-)", g)]
CORE = [g for g in HIST if re.match(r"^(H2AC|H2BC|H3C|H4C)", g)]
SURF_I = [g for g in ["ATP1A1", "ATP1B1", "FXYD1", "SLC8A1", "SLC8A2", "SLC2A1", "SLC2A4", "SLC2A5", "SCN5A", "AQP4", "CACNG1"] if g in X.index]
OX = DEF.oxphos(X.index)
CMREF = [g for g in markers()["cardiomyocyte"] if g in X.index and g not in set(ACTOMYOSIN + SURF_I + DGC + CAVEOLAR + INTEGRIN)]
share = lambda g: np.log2(L.loc[[x for x in g if x in L.index]].sum() / tot)
I = pd.DataFrame({"VPN": -share(HIST), "VPN_core": -share(CORE), "SURF_per_volume": share(SURF_I), "DGC_per_volume": share(DGC), "CAV3_per_volume": share(["CAV3"]),
                  "ACTO_per_volume": share(ACTOMYOSIN), "MITO_per_volume": share(OX), "INT_per_volume": share(INTEGRIN), "CMREF": share(CMREF)})
I["SURF_per_nucleus"] = I.SURF_per_volume + I.VPN
I["DGC_per_surface"] = I.DGC_per_volume - I.SURF_per_volume
I["CAV3_per_surface"] = I.CAV3_per_volume - I.SURF_per_volume
I["DGC_per_actomyosin"] = I.DGC_per_volume - I.ACTO_per_volume
I["INT_per_actomyosin"] = I.INT_per_volume - I.ACTO_per_volume
I["MITO_per_nucleus"] = I.MITO_per_volume + I.VPN
I["log_mass"] = meta.log_mass.values
print("histones", len(HIST), "core", len(CORE), "SURF_I", SURF_I, "OX", len(OX), "CMREF", len(CMREF))
COLS = ["VPN", "VPN_core", "SURF_per_volume", "SURF_per_nucleus", "DGC_per_volume", "DGC_per_surface", "DGC_per_actomyosin", "INT_per_actomyosin", "CAV3_per_volume", "CAV3_per_surface",
        "ACTO_per_volume", "MITO_per_volume", "MITO_per_nucleus", "CMREF"]
rows = []
B = 20000
P = np.array([rng.permutation(y) for _ in range(B)])
for c in COLS:
    v = I[c].values
    d = v[y].mean() - v[~y].mean()
    nd = np.abs((P * v).sum(1) / y.sum() - ((~P) * v).sum(1) / (~y).sum())
    se = np.sqrt(v[y].var(ddof=1) / y.sum() + v[~y].var(ddof=1) / (~y).sum())
    bs = [rng.choice(v[y], y.sum()).mean() - rng.choice(v[~y], (~y).sum()).mean() for _ in range(5000)]
    rows.append({"index": c, "LVAD_minus_CZD_log2": d, "boot_lo": np.percentile(bs, 2.5), "boot_hi": np.percentile(bs, 97.5), "p_perm": (1 + (nd >= abs(d)).sum()) / (B + 1)})
G = pd.DataFrame(rows)
G["q_BH"] = multipletests(G.p_perm, method="fdr_bh")[1]
G.to_csv(RES + "/H18_D_LVAD_vs_CZD.csv", index=False)
print(G.round(4).to_string(index=False))
# shape: surface per nucleus against volume per nucleus
for lab, s in {"all": slice(None), "LVAD": y, "CZD": ~y}.items():
    b = np.polyfit(I.VPN[s], I.SURF_per_nucleus[s], 1)[0]
    print(f"shape slope {lab}: {b:.2f} (isometric 0.67, fixed surface per volume 1.00)")
# within LVAD
F = I[y]
W = []
pairs = [("CAV3_per_surface", "DGC_per_surface"), ("CAV3_per_surface", "DGC_per_actomyosin"), ("CAV3_per_volume", "MITO_per_volume"), ("CAV3_per_volume", "MITO_per_nucleus"),
         ("CAV3_per_volume", "VPN"), ("VPN", "DGC_per_surface"), ("VPN", "DGC_per_actomyosin"), ("VPN", "MITO_per_nucleus"), ("DGC_per_actomyosin", "MITO_per_volume")]
for a, b in pairs:
    r = stats.spearmanr(F[a], F[b])[0]
    nl = np.array([stats.spearmanr(F[a].values, rng.permutation(F[b].values))[0] for _ in range(10000)])
    pr = np.corrcoef(residual(F[a].values, [F.CMREF.values]), residual(F[b].values, [F.CMREF.values]))[0, 1]
    lo, hi = fisher_ci(r, len(F))
    W.append({"x": a, "y": b, "n": len(F), "rho": r, "lo": lo, "hi": hi, "p_perm": (1 + (np.abs(nl) >= abs(r)).sum()) / 10001, "partial_CMREF": pr})
W = pd.DataFrame(W)
W["q_BH"] = multipletests(W.p_perm, method="fdr_bh")[1]
W.to_csv(RES + "/H18_D_within_LVAD.csv", index=False)
print(W.round(3).to_string(index=False))
M_ = pd.DataFrame([{"index": c, "rho_with_log_mass_in_LVAD": stats.spearmanr(F[c], F.log_mass)[0], "p": stats.spearmanr(F[c], F.log_mass)[1]} for c in COLS])
M_.to_csv(RES + "/H18_D_mass_check.csv", index=False)
print(M_.round(3).to_string(index=False))
I.to_csv(RES + "/H18_D_indices_per_sample.csv")
print("elapsed", round(time.time() - t0, 1))
