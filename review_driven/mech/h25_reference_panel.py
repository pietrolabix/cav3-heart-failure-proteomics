"""Amendment 13: CAV3 against each normalisation reference side by side (cohort D), and CAV3 detection counts per cohort."""
import time
import torch
from tqdm import tqdm
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
t0 = time.time()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
rng = np.random.default_rng(41)
S14 = ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"]
S8 = [g for g in S14 if g not in ("SLC2A1", "SLC2A4", "SLC16A1", "CD36", "CACNA1C", "CACNA2D1")]
X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
y = meta.is_HF.values.astype(bool)
s14, u14 = idx(X, S14); s8, u8 = idx(X, S8); cm, ucm = idx(X, ["RBM20", "RBM24"]); dgc, _ = idx(X, DGC)
cav = X.loc["CAV3"] - X.loc["CAV3"].median()
Q = pd.DataFrame({"CAV3": cav, "ref_sarcolemma_14": s14, "ref_sarcolemma_8": s8, "ref_cardiomyocyte_RBM20_RBM24": cm,
                  "CAV3_rel_sarcolemma_14": cav - s14, "CAV3_rel_sarcolemma_8": cav - s8, "CAV3_rel_cardiomyocyte": cav - cm,
                  "DGC_rel_sarcolemma_14": dgc - s14, "DGC_rel_sarcolemma_8": dgc - s8, "DGC_rel_cardiomyocyte": dgc - cm})
B, NB = 20000, 10000
yt = torch.tensor(y, device=dev)
P = torch.stack([torch.randperm(len(y), device="cpu") for _ in tqdm(range(B), desc="perms")]).to(dev)
Pm = yt[P].float()
rows = []
for c in tqdm(Q.columns, desc="indices"):
    v = Q[c].values.astype(np.float32)
    vt = torch.tensor(v, device=dev)
    d = v[y].mean() - v[~y].mean()
    nd = ((Pm * vt).sum(1) / y.sum() - ((1 - Pm) * vt).sum(1) / (~y).sum()).abs().cpu().numpy()
    a, b = torch.tensor(v[y], device=dev), torch.tensor(v[~y], device=dev)
    bs = (a[torch.randint(len(a), (NB, len(a)), device=dev)].mean(1) - b[torch.randint(len(b), (NB, len(b)), device=dev)].mean(1)).cpu().numpy()
    rows.append({"index": c, "n_failing": int(y.sum()), "n_donor": int((~y).sum()), "diff_log2": d, "fold": 2 ** d, "lo": 2 ** np.percentile(bs, 2.5), "hi": 2 ** np.percentile(bs, 97.5),
                 "p_perm": (1 + (nd >= abs(d) - 1e-7).sum()) / (B + 1), "sd_failing": v[y].std(ddof=1), "sd_donor": v[~y].std(ddof=1)})
G = pd.DataFrame(rows)
G["q_BH"] = multipletests(G.p_perm, method="fdr_bh")[1]
W = []
for r in ["ref_sarcolemma_14", "ref_sarcolemma_8", "ref_cardiomyocyte_RBM20_RBM24"]:
    rr = stats.spearmanr(Q.CAV3[y], Q[r][y])[0]
    lo, hi = fisher_ci(rr, int(y.sum()))
    W.append({"x": "CAV3", "y": r, "group": "failing", "n": int(y.sum()), "rho": rr, "lo": lo, "hi": hi})
W = pd.DataFrame(W)
H = human_cohorts(); H["X_LV"] = pxd043768("LV")
C = [{"cohort": "D", "failing_with_CAV3": int(X.loc["CAV3"].notna()[y].sum()), "n_failing": int(y.sum()), "control_with_CAV3": int(X.loc["CAV3"].notna()[~y].sum()), "n_control": int((~y).sum())}]
for k, (A, yy) in H.items():
    yy = np.asarray(yy, bool)
    has = A.loc["CAV3"].notna().values if "CAV3" in A.index else np.zeros(len(yy), bool)
    C.append({"cohort": k, "failing_with_CAV3": int(has[yy].sum()), "n_failing": int(yy.sum()), "control_with_CAV3": int(has[~yy].sum()), "n_control": int((~yy).sum())})
C = pd.DataFrame(C)
G.to_csv(RES + "/H25_D_reference_panel.csv", index=False)
W.to_csv(RES + "/H25_D_CAV3_vs_reference_within_failing.csv", index=False)
C.to_csv(RES + "/H25_CAV3_detection_by_cohort.csv", index=False)
Q.assign(failing=y).to_csv(RES + "/H25_D_reference_per_sample.csv")
print("references used:", u14, u8, ucm)
print(G.round(3).to_string(index=False)); print(W.round(3).to_string(index=False)); print(C.to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
