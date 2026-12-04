"""SAP amendment 1.3: H1 and H1a with the ComplexPortal DGC core (CPX-2424) versus the literature-extended set (D01)."""
import itertools

import statsmodels.api as sm
import torch
from tqdm.auto import tqdm

from common import *  # noqa: F401,F403
from fixes import ebayes
from fixes2 import CM_WITH_CA, SARCOMERE, _per_cm
from gpu import DEVICE, T

CORE_CPX2424 = ["DMD", "DAG1", "SGCA", "SGCB", "SGCD", "SGCG", "SSPN", "SNTA1", "SNTB1", "DTNA"]
ASSOCIATED = ["UTRN", "SNTB2", "SGCE", "DTNB", "CAV3", "NOS1"]
EXTENDED = CORE_CPX2424 + ASSOCIATED
REFS = {"sarcomere (primary)": SARCOMERE, "10 CM markers": CM_WITH_CA, "TTN+MYBPC3+TNNT2": ["TTN", "MYBPC3", "TNNT2"], "none": []}


def exact_set_test(X, y, genes):
    g = [x for x in genes if x in X.index]
    s = set_score(X, g).values
    n, k = len(y), int((y == 0).sum())
    obs = s[y == 1].mean() - s[y == 0].mean()
    st, tot = T(s), float(s.sum())
    ex = total = 0
    it = itertools.combinations(range(n), k)
    while True:
        blk = list(itertools.islice(it, 300_000))
        if not blk:
            break
        dn = st[torch.as_tensor(np.array(blk), device=DEVICE)].sum(1)
        ex += int((((tot - dn) / (n - k) - dn / k).abs() >= abs(obs) - 1e-9).sum().item())
        total += len(blk)
    return obs, ex / total, len(g)


def dd01_dgc_definitions():
    X, meta = heart()
    y = meta.is_HF.values.astype(int)
    rows = []
    for name, genes in tqdm([("core CPX-2424", CORE_CPX2424), ("extended (literature)", EXTENDED), ("associated only", ASSOCIATED)], desc="D01 set tests"):
        obs, p, k = exact_set_test(X, y, genes)
        rows.append({"definition": name, "n_measured": k, "score_diff": obs, "p_exact": p})
    sets = pd.DataFrame(rows)
    save(sets, "D01_set_tests_definitions", index=False)
    prot = []
    for ref_name, ref in REFS.items():
        Xn = (_per_cm(X, ref) if ref else X).drop(index=[g for g in ref if g in X.index])
        r, _ = ebayes(Xn.values, sm.add_constant(meta.is_HF.astype(float)).values)
        r.index = Xn.index
        for fam, genes in [("core", CORE_CPX2424), ("extended", EXTENDED), ("associated", ASSOCIATED)]:
            sub = r.loc[[g for g in genes if g in r.index]].copy()
            sub["q"] = bh(sub.p)
            for g, x in sub.iterrows():
                prot.append({"reference": ref_name, "family": fam, "protein": g, "beta": x.beta, "q": x.q})
    pr = pd.DataFrame(prot)
    save(pr, "D01_protein_level_definitions", index=False)
    robust = {}
    for fam in ["core", "extended", "associated"]:
        sub = pr[pr.family == fam]
        cnt = sub.assign(sig=sub.q < 0.05).groupby("protein").sig.sum()
        robust[fam] = cnt[cnt == len(REFS)].index.tolist()
    prim = pr[(pr.family == "core") & (pr.reference == "sarcomere (primary)") & (pr.q < 0.05)]
    return result("DD01", "SAP 1.3: H1/H1a with ComplexPortal core vs literature-extended DGC",
                  "; ".join(f"{r.definition} ({r.n_measured} measured): diff {r.score_diff:+.2f}, exact p={r.p_exact:.2e}" for r in sets.itertuples())
                  + f" | core, sarcomeric ref, q<0.05: {', '.join(f'{x.protein} {x.beta:+.2f} (q={x.q:.3f})' for x in prim.itertuples()) or 'none'}"
                  + " | significant under all 4 references: " + "; ".join(f"{k}: {', '.join(v) or 'none'}" for k, v in robust.items()),
                  float(sets.p_exact.iloc[0]), "17 vs 9")


ALL = [dd01_dgc_definitions]
