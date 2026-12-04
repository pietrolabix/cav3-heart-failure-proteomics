"""Shared utilities for the advanced DGC analyses: data access, WGCNA core, fast PLS, VIP, Li & Ji."""
import ast
import json
import os
import re
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import data as D  # noqa: E402
from gene_sets import GENE_SETS, OLINK_DGC  # noqa: E402

OUT = os.path.join(ROOT, "results_adv")
PLOTS = os.path.join(OUT, "plots")
os.makedirs(PLOTS, exist_ok=True)
RNG = np.random.default_rng(42)
DGC = GENE_SETS["DGC_core"]


# ----------------------------------------------------------------------------- I/O
def save(df, name, index=True):
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=index)


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def result(mid, name, headline, p=np.nan, n="", note=""):
    return {"id": mid, "method": name, "headline": headline, "p": p, "n": n, "note": note}


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


# ----------------------------------------------------------------------------- data
def heart():
    """Myocardial proteome (genes x patients), sample meta and clinical table aligned to its columns."""
    X = D.heart_proteome()
    X = X[X.var(axis=1) > 1e-6]
    meta = D.ms_coding().loc[X.columns].copy()
    clin = D.clinical().reindex(X.columns)
    meta["log_mass"] = np.log(meta.heart_mass_g)
    meta["age"] = clin["age"]
    meta["NTproBNP_log"] = np.log10(clin["NTproBNP"])
    meta["EAT_volume"] = clin["EAT volume"]
    meta["EAT_density"] = clin["EAT density"]
    meta["BMI"] = clin["BMI"]
    return X, meta


def traits(meta):
    return meta[["is_HF", "log_mass", "age", "NTproBNP_log", "VA", "EAT_big", "EAT_denser", "EAT_volume", "EAT_density"]]


def kegg_sets(min_size=5, universe=None, extra=True):
    """KEGG pathways from the user's cache plus the curated DGC/mechanotransduction sets."""
    raw = json.load(open(os.path.join(os.path.expanduser("~"), "exerkines", "kegg_genes_cache.json")))
    sets = {}
    for k, v in raw.items():
        genes = v if isinstance(v, list) else ast.literal_eval(str(v))
        sets[f"KEGG_{k}"] = sorted(set(map(str, genes)))
    if extra:
        for k, v in GENE_SETS.items():
            sets[f"CUSTOM_{k}"] = sorted(set(v))
    if universe is not None:
        u = set(universe)
        sets = {k: [g for g in v if g in u] for k, v in sets.items()}
    return {k: v for k, v in sets.items() if len(v) >= min_size}


def zrows(X):
    return X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1, ddof=1).replace(0, np.nan), axis=0)


def set_score(X, genes):
    g = [x for x in genes if x in X.index]
    return zrows(X.loc[g]).mean(axis=0)


# ----------------------------------------------------------------------------- WGCNA (user's signed TOM style)
def scale_free_fit(expr, powers=range(1, 21), nbreaks=10):
    """Scale-free topology fit (signed R^2) and mean connectivity per soft power, as in WGCNA::pickSoftThreshold."""
    r = np.corrcoef(expr).astype(np.float32)
    np.fill_diagonal(r, 1.0)
    base = 0.5 * (1.0 + r)
    rows = []
    for b in powers:
        a = base ** b
        np.fill_diagonal(a, 0.0)
        k = a.sum(axis=1)
        hist, edges = np.histogram(k, bins=nbreaks)
        mids = 0.5 * (edges[1:] + edges[:-1])
        ok = hist > 0
        x, y = np.log10(mids[ok]), np.log10(hist[ok] / hist.sum())
        slope, intercept, rv, _, _ = stats.linregress(x, y)
        rows.append({"power": b, "signed_R2": -np.sign(slope) * rv ** 2, "slope": slope, "mean_k": k.mean()})
    return pd.DataFrame(rows)


def pick_power(fit, r2=0.8, default=12):
    ok = fit[fit.signed_R2 >= r2]
    return int(ok.power.iloc[0]) if len(ok) else default


def signed_tom(expr, beta):
    """Signed adjacency (0.5*(1+r))^beta and topological overlap, exactly as in the user's eighth_code.py."""
    r = np.corrcoef(expr).astype(np.float64)
    np.fill_diagonal(r, 1.0)
    adj = (0.5 * (1.0 + r)) ** beta
    np.fill_diagonal(adj, 0.0)
    L = adj @ adj
    k = adj.sum(axis=1)
    kmin = np.minimum.outer(k, k)
    tom = (L + adj) / (kmin + 1.0 - adj)
    np.fill_diagonal(tom, 1.0)
    tom = (tom + tom.T) / 2.0
    return adj, tom


def module_eigengenes(expr_df, labels):
    """PC1 per module with sign aligned to the module mean (user's convention). expr_df: genes x samples."""
    me = {}
    for m in sorted(set(labels) - {0}):
        sub = expr_df.values[labels == m]
        sub = (sub - sub.mean(axis=1, keepdims=True)) / (sub.std(axis=1, keepdims=True) + 1e-12)
        e = PCA(n_components=1).fit_transform(sub.T).ravel()
        if np.corrcoef(e, sub.mean(axis=0))[0, 1] < 0:
            e = -e
        me[f"M{m}"] = e
    return pd.DataFrame(me, index=expr_df.columns)


def wgcna(expr_df, beta=None, min_size=20, method="dynamic", cut_height=0.98, merge_dissim=0.25, deep_split=2):
    """Full WGCNA pass on a genes x samples frame. Returns dict with labels, MEs, kME, power fit and linkage."""
    from gpu import scale_free_fit_gpu, signed_tom_gpu
    expr = expr_df.values
    fit = scale_free_fit_gpu(expr)
    beta = beta or pick_power(fit)
    adj, tom = signed_tom_gpu(expr, beta)
    dist = np.clip(1.0 - tom, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="average")
    if method == "dynamic":
        from dynamicTreeCut import cutreeHybrid
        res = cutreeHybrid(link, dist, minClusterSize=min_size, deepSplit=deep_split, pamStage=False, verbose=0)
        labels = np.asarray(res["labels"]).astype(int)
    else:
        raw = fcluster(link, t=cut_height, criterion="distance")
        ids, counts = np.unique(raw, return_counts=True)
        keep = {old: new for new, old in enumerate([i for i, c in zip(ids, counts) if c >= min_size], start=1)}
        labels = np.array([keep.get(c, 0) for c in raw])
    # merge modules with highly correlated eigengenes
    while True:
        me = module_eigengenes(expr_df, labels)
        if me.shape[1] < 2:
            break
        c = np.array(me.corr().values, copy=True)
        np.fill_diagonal(c, -1)
        i, j = np.unravel_index(np.argmax(c), c.shape)
        if 1 - c[i, j] >= merge_dissim:
            break
        a, b = int(me.columns[i][1:]), int(me.columns[j][1:])
        labels[labels == b] = a
    uniq = [m for m in sorted(set(labels)) if m != 0]
    remap = {old: new for new, old in enumerate(uniq, start=1)}
    labels = np.array([remap.get(m, 0) for m in labels])
    me = module_eigengenes(expr_df, labels)
    kme = pd.DataFrame({m: expr_df.T.corrwith(me[m]) for m in me.columns})
    return {"labels": pd.Series(labels, index=expr_df.index), "ME": me, "kME": kme, "fit": fit, "beta": beta,
            "link": link, "tom": tom, "adj": adj}


def module_trait(me, tr):
    rows = []
    for m in me.columns:
        for t in tr.columns:
            v = tr[t].astype(float)
            ok = v.notna()
            if ok.sum() < 6 or v[ok].nunique() < 2:
                continue
            r, p = stats.pearsonr(me.loc[ok, m], v[ok])
            rows.append({"module": m, "trait": t, "r": r, "p": p, "n": int(ok.sum())})
    df = pd.DataFrame(rows)
    df["fdr"] = bh(df.p)
    return df


def heatmap_module_trait(mt, sizes, name, title):
    import seaborn as sns
    R = mt.pivot(index="module", columns="trait", values="r")
    P = mt.pivot(index="module", columns="trait", values="p")
    R = R.loc[sorted(R.index, key=lambda s: int(s[1:]))]
    P = P.loc[R.index, R.columns]
    ann = R.round(2).astype(str) + P.map(lambda p: "\n***" if p < 0.001 else ("\n**" if p < 0.01 else ("\n*" if p < 0.05 else "")))
    plt.figure(figsize=(1.1 * R.shape[1] + 3, 0.45 * R.shape[0] + 2))
    sns.heatmap(R, annot=ann, fmt="", cmap="vlag", vmin=-1, vmax=1, linewidths=0.4,
                yticklabels=[f"{m} (n={sizes.get(m, 0)})" for m in R.index], cbar_kws={"label": "Pearson r"})
    plt.title(title, fontweight="bold")
    savefig(name)


# ----------------------------------------------------------------------------- PLS
def vip(pls):
    """VIP scores of a fitted sklearn PLSRegression (same formula as the user's calculate_vip)."""
    t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    p, h = w.shape
    s = np.diag(t.T @ t @ q.T @ q)
    wn = (w / np.linalg.norm(w, axis=0)) ** 2
    return np.sqrt(p * (wn @ s) / s.sum())


def pls1_predict(Xtr, ytr, Xte, ncomp):
    """NIPALS PLS1 on centred/scaled training data; returns predictions for Xte for 1..ncomp components."""
    mx, sx = Xtr.mean(0), Xtr.std(0)
    sx[sx == 0] = 1.0
    my = ytr.mean()
    Xk = (Xtr - mx) / sx
    yk = ytr - my
    Xt = (Xte - mx) / sx
    W, P, Q, preds = [], [], [], []
    for _ in range(ncomp):
        w = Xk.T @ yk
        nw = np.linalg.norm(w)
        if nw == 0:
            break
        w /= nw
        t = Xk @ w
        tt = t @ t
        p = Xk.T @ t / tt
        q = yk @ t / tt
        Xk = Xk - np.outer(t, p)
        yk = yk - q * t
        W.append(w); P.append(p); Q.append(q)
        Wm, Pm = np.array(W).T, np.array(P).T
        beta = Wm @ np.linalg.pinv(Pm.T @ Wm) @ np.array(Q)
        preds.append(Xt @ beta + my)
    return preds


def loo_q2(X, y, max_comp=2):
    """Leave-one-out Q^2 for PLS1 with 1..max_comp components; returns array of Q^2 values."""
    n = len(y)
    pred = np.full((max_comp, n), np.nan)
    for i in range(n):
        tr = np.arange(n) != i
        ps = pls1_predict(X[tr], y[tr], X[~tr], max_comp)
        for c, pv in enumerate(ps):
            pred[c, i] = pv[0]
    ss = ((y - y.mean()) ** 2).sum()
    return 1 - np.nansum((pred - y) ** 2, axis=1) / ss


def li_ji_meff(corr):
    """Effective number of independent tests (Li & Ji 2005) from a correlation matrix."""
    ev = np.abs(np.linalg.eigvalsh(np.asarray(corr)))
    return float(np.sum((ev >= 1).astype(float) + (ev - np.floor(ev))))


def kegg_curated(universe=None, min_size=5, extra=True):
    """KEGG pathways curated a priori exactly as in the user's foxo/9-res3.py (is_cardiovascular_metabolic):
    >=5 measured proteins, disease/infection/addiction/autoimmune blacklist, and KEGG classes hsa00 (metabolism),
    hsa04 (signalling/systems) or hsa054 (cardiovascular disease). Gene lists come from HealthyvsLVAD_KEGGenrich.html."""
    from bs4 import BeautifulSoup
    blacklist = ["cancer", "carcinoma", "melanoma", "glioma", "leukemia", "sarcoma", "infection", "infectious", "viral",
                 "virus", "bacterial", "parasite", "malaria", "leishmaniasis", "amoebiasis", "pertussis", "tuberculosis",
                 "chagas", "toxoplasmosis", "hepatitis", "measles", "influenza", "herpes", "addiction", "cocaine",
                 "morphine", "nicotine", "alcoholism", "systemic lupus", "rheumatoid", "asthma", "allograft"]
    html = os.path.join(os.path.expanduser("~"), "Downloads", "HealthyvsLVAD_KEGGenrich.html")
    soup = BeautifulSoup(open(html, encoding="utf-8", errors="ignore"), "html.parser")
    u = set(universe) if universe is not None else None
    sets, total = {}, 0
    for row in soup.find("table").find_all("tr")[1:]:
        cols = [td.text.strip() for td in row.find_all("td")]
        if len(cols) < 8:
            continue
        total += 1
        kid, name = cols[0].strip().lower(), cols[1].strip()
        genes = sorted(set(cols[7].split()))
        if u is not None:
            genes = [g for g in genes if g in u]
        if len(genes) < min_size or any(b in name.lower() for b in blacklist):
            continue
        if not (kid.startswith("hsa00") or kid.startswith("hsa04") or kid.startswith("hsa054")):
            continue
        sets[f"KEGG_{name.replace(' ', '_').replace('/', '_').replace('-', '_')[:40]}"] = genes
    if extra:
        for k, v in GENE_SETS.items():
            g = [x for x in v if u is None or x in u]
            if len(g) >= min_size:
                sets[f"CUSTOM_{k}"] = g
    kegg_curated.total = total
    return sets
