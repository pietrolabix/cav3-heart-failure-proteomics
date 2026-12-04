"""Amendment 14: do failing hearts without CAV3 loss show a mitochondrial deficit instead?"""
import time
import torch
from tqdm import tqdm
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
t0 = time.time()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
rng = np.random.default_rng(43)
X, meta, *_ = load()
X = X.apply(pd.to_numeric, errors="coerce")
y = meta.is_HF.values.astype(bool)
q = pd.read_csv(RES + "/H25_D_reference_per_sample.csv", index_col=0).reindex(X.columns)
cav = q.CAV3_rel_sarcolemma_14
cm = q.ref_cardiomyocyte_RBM20_RBM24
pres = y & (cav > cav[~y].min()).values
low = y & ~pres
ox = DEF.oxphos(X.index)
sets = {"OXPHOS": ox, "complex_I": [g for g in ox if g.startswith("NDUF")], "complex_III": [g for g in ox if g.startswith("UQCR") or g == "CYC1"],
        "complex_IV": [g for g in ox if g.startswith("COX")], "complex_V": [g for g in ox if g.startswith("ATP5")],
        "TCA_cycle": sorted(go_bp := set()), "FAO": [], "mito_ribosome": [], "mtDNA_encoded": [g for g in X.index if isinstance(g, str) and g.startswith("MT-")],
        "CKMT2": ["CKMT2"], "outer_membrane": marker_sets()["OUTER"]}
def gmt(fn, term):
    for l in open(ANN + fn):
        f = l.rstrip("\n").split("\t")
        if f[0].lower().startswith(term.lower()):
            return sorted({x.split(",")[0] for x in f[2:] if x})
    raise KeyError(term)
sets["TCA_cycle"] = gmt("GO_BP_2023.gmt", "Tricarboxylic Acid Metabolic Process (")
sets["FAO"] = gmt("GO_BP_2023.gmt", "Fatty Acid Beta-Oxidation (")
sets["mito_ribosome"] = gmt("GO_CC_2023.gmt", "Mitochondrial Ribosome (") if any(l.lower().startswith("mitochondrial ribosome (") for l in open(ANN + "GO_CC_2023.gmt")) else gmt("GO_CC_2023.gmt", "Mitochondrial Large Ribosomal Subunit (")
I, used = {}, {}
for k, g in sets.items():
    s, u = idx(X, g)
    if s is not None:
        I[k] = s - cm; used[k] = len(u)
I = pd.DataFrame(I)
I["OXPHOS_per_outer_membrane"] = I.OXPHOS - I.outer_membrane
print("proteins per set:", used, "| CAV3-preserved", int(pres.sum()), "CAV3-low", int(low.sum()), "donors", int((~y).sum()))
B, NB = 20000, 10000
def contrast(v, a, b):
    va, vb = v[a], v[b]; vv = np.r_[va, vb].astype(np.float32); na = len(va)
    d = va.mean() - vb.mean()
    t = torch.tensor(vv, device=dev)
    P = torch.argsort(torch.rand(B, len(vv), device=dev), 1)
    pv = t[P]; nd = (pv[:, :na].mean(1) - pv[:, na:].mean(1)).abs().cpu().numpy()
    ta, tb = torch.tensor(va.astype(np.float32), device=dev), torch.tensor(vb.astype(np.float32), device=dev)
    bs = (ta[torch.randint(len(ta), (NB, len(ta)), device=dev)].mean(1) - tb[torch.randint(len(tb), (NB, len(tb)), device=dev)].mean(1)).cpu().numpy()
    return d, np.percentile(bs, 2.5), np.percentile(bs, 97.5), (1 + (nd >= abs(d) - 1e-7).sum()) / (B + 1)
G, W = [], []
for c in tqdm(I.columns, desc="outcomes"):
    v = I[c].values
    for lab, a, b in [("preserved_vs_donor", pres, ~y), ("preserved_vs_low", pres, low), ("low_vs_donor", low, ~y)]:
        d, lo, hi, p = contrast(v, a, b)
        G.append({"outcome": c, "contrast": lab, "n_a": int(a.sum()), "n_b": int(b.sum()), "fold": 2 ** d, "lo": 2 ** lo, "hi": 2 ** hi, "p_perm": p})
    f = y
    r = stats.spearmanr(cav[f], I[c][f])[0]
    nl = np.array([stats.spearmanr(cav[f].values, rng.permutation(I[c][f].values))[0] for _ in range(10000)])
    lo, hi = fisher_ci(r, int(f.sum()))
    W.append({"outcome": c, "x": "CAV3_rel_sarcolemma_14", "n": int(f.sum()), "rho": r, "lo": lo, "hi": hi, "p_perm": (1 + (np.abs(nl) >= abs(r)).sum()) / 10001})
G = pd.DataFrame(G); G["q_BH"] = multipletests(G.p_perm, method="fdr_bh")[1]
W = pd.DataFrame(W); W["q_BH"] = multipletests(W.p_perm, method="fdr_bh")[1]
# descriptive clinical by group (de-identified table)
cl = pd.read_csv(os.path.expanduser("~/dgc_ijms/manuscript/versions/v12/tables/cohortD_LVAD_clinical_deidentified.csv"), index_col=0)
grp = pd.Series(np.where(pres, "CAV3-preserved", np.where(low, "CAV3-low", "donor")), index=X.columns)
lv = [c for c in X.columns if c.startswith("LVAD")]
cl["group"] = grp[lv].values if list(cl.index) == lv else grp.reindex(cl.index).values
cl["core_mass_g"] = meta.heart_mass_g.reindex(cl.index).values
desc = []
for g_, b in cl.groupby("group"):
    row = {"group": g_, "n": len(b), "DCM": int(b.Etiologia.astype(str).str.upper().str.contains("DCM|DILAT").sum()), "ICM": int(b.Etiologia.astype(str).str.upper().str.contains("ICM|NIEDOKRW").sum())}
    for v in ["EF", "LVEDd", "NtproBNP", "Czas trwania NS (dni)", "KLASA INTERMACS", "core_mass_g"]:
        row[v] = f"{b[v].median():.2f} [{b[v].quantile(.25):.2f}-{b[v].quantile(.75):.2f}]"
    desc.append(row)
desc = pd.DataFrame(desc)
G.to_csv(RES + "/H26_D_mito_by_CAV3_group.csv", index=False)
W.to_csv(RES + "/H26_D_mito_vs_CAV3_within_failing.csv", index=False)
desc.to_csv(RES + "/H26_D_CAV3_group_clinical.csv", index=False)
I.assign(group=grp.values, CAV3_rel_sarcolemma_14=cav.values).to_csv(RES + "/H26_D_mito_per_sample.csv")
pd.set_option("display.width", 250)
print(G.round(3).to_string(index=False)); print(W.round(3).to_string(index=False)); print(desc.to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
