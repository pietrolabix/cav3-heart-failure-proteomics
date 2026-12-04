"""Amendment 9: replication of the nucleus-free scaling indices in validation cohorts."""
import time
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
t0 = time.time()
rng = np.random.default_rng(37)
S = ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"]
S_CORE = [g for g in S if g not in ("SLC2A1", "SLC2A4", "SLC16A1", "CD36", "CACNA1C", "CACNA2D1")]
V = ["LDHB", "PGAM2", "ENO3", "MDH1", "GOT1", "HSPB7", "GPD1L", "PEBP1", "ALDOA", "PKM", "GAPDH", "CAPZA2"]
H = human_cohorts()
H["X_LV"], H["X_RV"] = pxd043768("LV"), pxd043768("RV")
EXPECT = {"width_V_per_S": -1, "width_core": -1, "DGC_per_membrane": 1, "CAV3_per_membrane": -1, "actomyosin_per_DGC": -1, "membrane_per_actomyosin": 1, "mito_per_volume": 1}
G, W, used = [], [], {}
for k, (A, y) in H.items():
    A = A.apply(pd.to_numeric, errors="coerce")
    y = np.asarray(y, bool)
    ix = {}
    for n_, g in {"S": S, "S_core": S_CORE, "V": V, "DGC": DGC, "ACTO": ACTOMYOSIN, "OX": DEF.oxphos(A.index)}.items():
        s, u = idx(A, g)
        ix[n_] = s
        used[(k, n_)] = len(u)
    I = pd.DataFrame(ix)
    I["width_V_per_S"] = I.V - I.S
    I["width_core"] = I.V - I.S_core
    I["DGC_per_membrane"] = I.DGC - I.S
    I["actomyosin_per_DGC"] = I.ACTO - I.DGC
    I["membrane_per_actomyosin"] = I.S - I.ACTO
    I["mito_per_volume"] = I.OX - I.V
    if "CAV3" in A.index and A.loc["CAV3"].notna().mean() >= .7:
        I["CAV3_per_membrane"] = (A.loc["CAV3"] - A.loc["CAV3"].median()) - I.S
    rows = []
    for c in EXPECT:
        if c not in I:
            continue
        ok = I[c].notna().values
        v, yy = I[c].values[ok], y[ok]
        d = v[yy].mean() - v[~yy].mean()
        se = np.sqrt(v[yy].var(ddof=1) / yy.sum() + v[~yy].var(ddof=1) / (~yy).sum())
        P = np.array([rng.permutation(yy) for _ in range(20000)])
        nd = np.abs((P * v).sum(1) / yy.sum() - ((~P) * v).sum(1) / (~yy).sum())
        bs = np.array([rng.choice(v[yy], yy.sum()).mean() - rng.choice(v[~yy], (~yy).sum()).mean() for _ in range(10000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"cohort": k, "index": c, "n_HF": int(yy.sum()), "n_ctrl": int((~yy).sum()), "diff_log2": d, "se": se, "lo": lo, "hi": hi, "fold": 2 ** d, "p_perm": (1 + (nd >= abs(d)).sum()) / 20001,
                     "same_direction_as_D": np.sign(d) == EXPECT[c], "replicated": bool(np.sign(d) == EXPECT[c] and (lo > 0 or hi < 0))})
    r = pd.DataFrame(rows)
    r["q_BH"] = multipletests(r.p_perm, method="fdr_bh")[1]
    G.append(r)
    F = I[y]
    for a, b in [("CAV3_per_membrane", "DGC_per_membrane"), ("CAV3_per_membrane", "mito_per_volume")]:
        if a in F and F[a].notna().sum() >= 8:
            f = F[[a, b]].dropna()
            rr = stats.spearmanr(f[a], f[b])[0]
            nl = np.array([stats.spearmanr(f[a].values, rng.permutation(f[b].values))[0] for _ in range(10000)])
            lo, hi = fisher_ci(rr, len(f))
            W.append({"cohort": k, "x": a, "y": b, "n_HF": len(f), "rho": rr, "lo": lo, "hi": hi, "p_perm": (1 + (np.abs(nl) >= abs(rr)).sum()) / 10001})
G = pd.concat(G)
G.to_csv(RES + "/H20_replication_by_cohort.csv", index=False)
W = pd.DataFrame(W)
W.to_csv(RES + "/H20_replication_within_HF.csv", index=False)
print({k: v for k, v in used.items() if k[1] in ("S", "V", "DGC", "ACTO")})
print(G.pivot_table(index="index", columns="cohort", values="fold", sort=False).reindex(EXPECT).round(2).to_string())
print(G.pivot_table(index="index", columns="cohort", values="q_BH", sort=False).reindex(EXPECT).round(4).to_string())
print(G.pivot_table(index="index", columns="cohort", values="replicated", sort=False).reindex(EXPECT).to_string())
print(G[["cohort", "index", "fold", "lo", "hi"]].assign(lo=lambda d: 2 ** d.lo, hi=lambda d: 2 ** d.hi).round(2).to_string(index=False))
for c, b in G[G.cohort.isin(["L", "P", "X_LV"])].groupby("index"):
    w = 1 / b.se ** 2
    m0 = (w * b.diff_log2).sum() / w.sum(); Q = (w * (b.diff_log2 - m0) ** 2).sum(); kk = len(b)
    tau = max(0, (Q - (kk - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if kk > 1 else 0
    w2 = 1 / (b.se ** 2 + tau); m = (w2 * b.diff_log2).sum() / w2.sum(); se = 1 / np.sqrt(w2.sum())
    print(f"pooled L,P,X_LV {c:24s} x{2**m:.2f} [{2**(m-1.96*se):.2f}; {2**(m+1.96*se):.2f}] k={kk} p_het={stats.chi2.sf(Q, kk-1) if kk>1 else float('nan'):.3f}")
print(W.round(3).to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
