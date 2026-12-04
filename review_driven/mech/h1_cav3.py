"""H1: which process lowers CAV3. Dilution, caveolar disassembly, T-system remodelling, control level."""
from mechlib import *  # noqa: F401,F403

M = markers()
print({k: len(v) for k, v in M.items()})
C = cohorts()
ref = [g for g in M["cardiomyocyte"] if g not in CAVEOLAR + TSYSTEM]
rng = np.random.default_rng(3)
rows, sets, cov = [], [], []
for name, (A, y) in C.items():
    A = A.apply(pd.to_numeric, errors="coerce")
    a, b = A.loc[:, y], A.loc[:, ~y]
    lfc = a.mean(axis=1) - b.mean(axis=1)
    R = [g for g in ref if g in A.index and A.loc[g].notna().mean() > .7]
    print(name, A.shape, "reference proteins", len(R), "median lfc", round(lfc[R].median(), 3))
    for g in CAVEOLAR + TSYSTEM:
        if g not in A.index or A.loc[g].notna().sum() < 8:
            continue
        ex = lfc[g] - lfc[R].median()
        boots = []
        for _ in tqdm(range(2000), desc=f"{name} {g}", leave=False, disable=True):
            ia, ib = rng.integers(0, a.shape[1], a.shape[1]), rng.integers(0, b.shape[1], b.shape[1])
            l = a.iloc[:, ia].loc[[g] + R].mean(axis=1) - b.iloc[:, ib].loc[[g] + R].mean(axis=1)
            boots.append(l[g] - l[R].median())
        rows.append({"cohort": name, "gene": g, "set": "caveolar" if g in CAVEOLAR else "t_system", "lfc": lfc[g], "excess_over_CM": ex,
                     "ci_lo": np.nanpercentile(boots, 2.5), "ci_hi": np.nanpercentile(boots, 97.5),
                     "pct_in_CM_reference": float((lfc[R] < lfc[g]).mean()), "n_obs": int(A.loc[g].notna().sum())})
    # within failing hearts: does CAV3 follow the T-system beyond cardiomyocyte content
    if "CAV3" in A.index:
        F = A.loc[:, y]
        cm = score(F, R)
        c3 = residual(F.loc["CAV3"].fillna(F.loc["CAV3"].mean()).values, [cm])
        def rho(g):
            v = F.loc[g]
            return np.corrcoef(c3, residual(v.fillna(v.mean()).values, [cm]))[0, 1]
        pool = [g for g in R if F.loc[g].notna().mean() > .7]
        rp = pd.Series({g: rho(g) for g in pool})
        for lab, gs in {"t_system": TSYSTEM, "caveolar_partners": [g for g in CAVEOLAR if g != "CAV3"]}.items():
            G = [g for g in gs if g in F.index and F.loc[g].notna().mean() > .7]
            obs = np.mean([rho(g) for g in G])
            null = np.array([rp.sample(len(G), random_state=int(s)).mean() for s in rng.integers(0, 2**31, 20000)])
            cov.append({"cohort": name, "set": lab, "n": len(G), "mean_partial_rho": obs, "reference_mean": rp.mean(),
                        "p_vs_CM_reference": (1 + (null >= obs).sum()) / 20001, "top": ", ".join(f"{g} {rho(g):+.2f}" for g in sorted(G, key=rho, reverse=True)[:5])})

t = pd.DataFrame(rows)
t.to_csv(RES + "/H1_CAV3_excess_over_cardiomyocyte.csv", index=False)
print(t[t.gene.isin(["CAV3", "CAVIN1", "CAVIN4", "CAVIN2", "CAV1", "CAV2", "EHD2", "POPDC1", "POPDC2", "BIN1", "JPH2", "CACNA1C", "RYR2", "DYSF", "TRIM72", "ATP1A2", "SLC8A1"])].round(3).to_string(index=False))
v = pd.DataFrame(cov)
v.to_csv(RES + "/H1_CAV3_within_failing_covariation.csv", index=False)
print(v.round(3).to_string(index=False))
