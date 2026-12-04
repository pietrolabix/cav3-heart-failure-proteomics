"""Amendment 4: heart-muscle lipidomics, caveolar lipids, ceramide/sphingomyelin, and code-matched pairing with the proteome."""
import time, warnings, re
import torch
from mechlib import *  # noqa: F401,F403
warnings.filterwarnings("ignore")
DEV = torch.device("mps")
F = os.path.expanduser("~/dgc_ijms/external/lipidomics/Publication_ready_deduplicated_lipidomics_matrix.xlsx")
n = pd.read_excel(F, "Deduplicated_Matrix")
rev = pd.read_excel(F, "Annotation_Review")
flag = set(rev.iloc[:, 0].astype(str)) | set(rev.iloc[:, 2].astype(str))
bio = [c for c in n.columns if re.fullmatch(r"[CHL]\d+", str(c))]
grp = pd.Series([c[0] for c in bio], index=bio)
CLS = {"sphingomyelin": ["PC-Cer[NS]", "PC-Cer[NDS]", "SM"], "glycosphingolipid": ["GM3", "Hex-Cer[NS]", "Hex2-Cer[NS]", "SHex-Cer[NS]"], "ceramide": ["Cer[NS]", "Cer[NMS]", "Cer"],
       "ceramide_phosphate": ["CerP[NS]", "CerP[NDS]", "CerP[NP]"], "sterol_sulfate": ["ST"], "PS": ["PS"], "PIP_PIP2": ["PIP", "PIP2"], "cardiolipin": ["CL", "MLCL"],
       "PC": ["PC"], "PE": ["PE"], "lysoPC": ["LPC"], "acylcarnitine": ["AC", "CAR"]}
CLS["caveolar_score_lipids"] = CLS["sphingomyelin"] + CLS["glycosphingolipid"] + CLS["PS"] + CLS["PIP_PIP2"]


def shares(sub):
    A = sub[bio].apply(pd.to_numeric, errors="coerce").fillna(0)
    tot = A.sum()
    out = {k: np.log2(A[sub.Lipid_class.isin(v).values].sum() / tot) for k, v in CLS.items()}
    out["Cer_to_SM"] = out["ceramide"] - out["sphingomyelin"]
    out["glyco_to_SM"] = out["glycosphingolipid"] - out["sphingomyelin"]
    return pd.DataFrame(out).replace(-np.inf, np.nan)


def gdiff(S, a, b, B=10000):
    rows = []
    g = torch.Generator(device="cpu").manual_seed(4)
    for k in S.columns:
        x, y = S.loc[grp == a, k].dropna().values, S.loc[grp == b, k].dropna().values
        if len(x) < 3 or len(y) < 3:
            continue
        d = x.mean() - y.mean()
        tx, ty = torch.tensor(x, dtype=torch.float32, device=DEV), torch.tensor(y, dtype=torch.float32, device=DEV)
        bx = tx[torch.randint(0, len(x), (B, len(x)), generator=g).to(DEV)].mean(1)
        by = ty[torch.randint(0, len(y), (B, len(y)), generator=g).to(DEV)].mean(1)
        bs = (bx - by).cpu().numpy()
        pool = torch.tensor(np.r_[x, y], dtype=torch.float32, device=DEV)
        idx = torch.argsort(torch.rand(B, len(pool), generator=g).to(DEV), 1)
        pm = pool[idx]
        nd = (pm[:, :len(x)].mean(1) - pm[:, len(x):].mean(1)).abs().cpu().numpy()
        rows.append({"contrast": f"{a}-{b}", "measure": k, "n_a": len(x), "n_b": len(y), "diff_log2": d, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "p_perm": (1 + (nd >= abs(d)).sum()) / (B + 1)})
    return pd.DataFrame(rows)


t0 = time.time()
S = shares(n)
S2 = shares(n[n.Confidence_tier.isin(["A", "B"]) & ~n.Representative_feature.astype(str).isin(flag)])
print({k: int(n.Lipid_class.isin(v).sum()) for k, v in CLS.items()})
R = pd.concat([gdiff(S, "L", "C").assign(set="all"), gdiff(S, "H", "C").assign(set="all"), gdiff(S, "L", "H").assign(set="all"),
               gdiff(S2, "L", "C").assign(set="tierAB"), gdiff(S2, "H", "C").assign(set="tierAB")])
R.to_csv(RES + "/H14_lipid_classes_by_group.csv", index=False)
print(R[R.set == "all"].round(3).to_string(index=False))
print(R[R.set == "tierAB"].round(3).to_string(index=False))

# pairing check: cardiolipin share vs OXPHOS protein, code-matched
X, meta, *_ = load()
mp = {}
for c in X.columns:
    m = re.match(r"(LVAD|CZD)#?(\d+)", c)
    if m:
        mp[c] = ("L" if m.group(1) == "LVAD" else "C") + m.group(2)
pairs = [(p, l) for p, l in mp.items() if l in S.index]
print("code-matched pairs", len(pairs), "LVAD", sum(p.startswith("LVAD") for p, _ in pairs), "CZD", sum(p.startswith("CZD") for p, _ in pairs))
Xn = X.apply(pd.to_numeric, errors="coerce")
ox = pd.Series(score(Xn, [g for g in DEF.oxphos(Xn.index)]), index=Xn.columns)
P = pd.DataFrame({"prot": [p for p, _ in pairs], "lip": [l for _, l in pairs]})
P["OXPHOS"] = ox[P.prot].values
P["CAV3"] = Xn.loc["CAV3", P.prot].values
P["cardiolipin"] = S.loc[P.lip, "cardiolipin"].values
P["caveolar"] = S.loc[P.lip, "caveolar_score_lipids"].values
P["SM"] = S.loc[P.lip, "sphingomyelin"].values
P["Cer_to_SM"] = S.loc[P.lip, "Cer_to_SM"].values
P["HF"] = P.prot.str.startswith("LVAD")
sar = pd.Series(sarc(Xn).values, index=Xn.columns)
P["sarcomere"] = sar[P.prot].values
rng = np.random.default_rng(9)
def perm_rho(a, b, B=20000):
    r = stats.spearmanr(a, b)[0]
    nl = np.array([stats.spearmanr(a, rng.permutation(b))[0] for _ in range(B)])
    return r, (1 + (np.abs(nl) >= abs(r)).sum()) / (B + 1)
out = []
for lab, sub in {"all_pairs": P, "LVAD_only": P[P.HF]}.items():
    for a, b in [("cardiolipin", "OXPHOS"), ("CAV3", "caveolar"), ("CAV3", "SM"), ("CAV3", "Cer_to_SM")]:
        r, p = perm_rho(sub[a].values, sub[b].values, 5000)
        out.append({"set": lab, "n": len(sub), "x": a, "y": b, "rho": r, "p_perm": p})
    if lab == "LVAD_only":
        for b in ["caveolar", "SM", "Cer_to_SM"]:
            ra, rb = residual(sub["CAV3"].values, [sub.sarcomere.values]), residual(sub[b].values, [sub.sarcomere.values])
            out.append({"set": lab + "_sarcomere_partial", "n": len(sub), "x": "CAV3", "y": b, "rho": np.corrcoef(ra, rb)[0, 1], "p_perm": np.nan})
O = pd.DataFrame(out)
O.to_csv(RES + "/H14_pairing_and_CAV3.csv", index=False)
print(O.round(3).to_string(index=False))
print("elapsed", round(time.time() - t0, 1))
