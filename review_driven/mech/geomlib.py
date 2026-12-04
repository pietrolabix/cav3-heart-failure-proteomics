"""Marker sets and cohort loaders for amendment 6 (cell geometry from composition)."""
import re, warnings
from mechlib import *  # noqa: F401,F403
warnings.filterwarnings("ignore")
PP = os.path.expanduser("~/dgc_ijms/external/public_prot/")
ACTOMYOSIN = ["MYH7", "MYH6", "ACTC1", "MYL2", "MYL3", "TNNT2", "TNNI3", "MYBPC3"]
DGC = ["DMD", "DAG1", "SGCA", "SGCB", "SGCD", "SGCG", "SSPN", "SNTA1", "DTNA"]
INTEGRIN = ["ITGB1", "ITGA7", "VCL", "TLN1"]
EXCL = set(DGC + CAVEOLAR + ["UTRN", "SGCE", "SGCZ", "SNTB1", "SNTB2", "DTNB", "DYSF", "TRIM72", "BVES", "POPDC1", "POPDC2", "POPDC3", "ANXA1", "ANXA2", "ANXA5", "ANXA6",
            "ACTN2", "DES", "TCAP", "CSRP3", "LDB3", "MYOZ2", "FLNC", "OBSCN", "TTN", "NEBL", "XIRP1", "XIRP2", "SYNPO2L", "CRYAB"] + ACTOMYOSIN + INTEGRIN)


def go(term_sub):
    for l in open(ANN + "GO_CC_2023.gmt"):
        f = l.rstrip("\n").split("\t")
        if f[0].lower().startswith(term_sub.lower()):
            return {x.split(",")[0] for x in f[2:] if x}
    raise KeyError(term_sub)


def cm_share():
    I = pd.read_pickle(RNA + "reichart/pb_info.pkl")
    C = pd.read_parquet(RNA + "reichart/pb_counts.parquet")
    i = I[(I.tissue == "heart left ventricle") & (I.disease == "normal")]
    S = C.loc[i.index].groupby(i.cell.values).sum()
    return (S.loc["cardiac muscle cell"] / S.sum()).fillna(0)


def marker_sets():
    sh = cm_share()
    surf = sorted(g for g in go("Sarcolemma (") if g in sh.index and sh[g] >= .6 and g not in EXCL)
    outer = sorted(go("Mitochondrial Outer Membrane (") - set(DEF.oxphos(list(go("Mitochondrial Outer Membrane (")))))
    matrix = sorted(go("Mitochondrial Matrix (") - set(DEF.oxphos(list(go("Mitochondrial Matrix (")))))
    return {"SURF": surf, "OUTER": outer, "MATRIX": matrix}


def idx(A, genes, min_present=.7):
    g = [x for x in genes if x in A.index and A.loc[x].notna().mean() >= min_present]
    if not g:
        return None, []
    M = A.loc[g]
    return (M.sub(M.median(axis=1), axis=0)).mean(axis=0, skipna=True), g


def human_cohorts():
    out = {}
    for k, (A, y) in cohorts().items():
        out[k] = (A.apply(pd.to_numeric, errors="coerce"), np.asarray(y, bool))
    d = pd.read_excel(PP + "commbio/moesm4.xls", sheet_name="Supplementary Data 1", header=1)
    d = d[~d.iloc[:, 0].astype(str).duplicated()].set_index(d.columns[0]).apply(pd.to_numeric, errors="coerce")
    m = pd.read_excel(PP + "commbio/moesm4.xls", sheet_name="Supplementary Data 2", header=1).set_index("Sample")
    s = list(m.index[m.Location == "LV"])
    out["S"] = (d[s], (m.loc[s, "Condition"] != "Donor").values)
    return out


def rat():
    r = pd.read_excel(PP + "pxd047022/AOB_PAB_LVRV_TMT_RAT_MOUSE_HUMAN_Protein_ID.xlsx")
    r = r[r.Species == "Rattus norvegicus"]
    r["G"] = r["Gene Name"].astype(str).str.extract(r"([A-Za-z0-9-]+)")[0].str.upper()
    r = r.drop_duplicates("G").set_index("G")
    cols = [c for c in r.columns if c.startswith(("LV_", "RV_"))]
    Q = np.log2(r[cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan))
    t = pd.read_excel(PP + "pxd047022/TMT_Labelling_Plan.xlsx", header=None)
    plex = {}
    for j in range(2, t.shape[1]):
        if str(t.iloc[0, j]).startswith("Mix"):
            for v in t.iloc[1:17, j].astype(str):
                f = v.split()
                if len(f) == 3:
                    plex[f"{f[2]}_{f[0]}_{f[1]}"] = t.iloc[0, j]
    ok = [c for c in cols if c in plex]
    grp = pd.Series([c.split("_")[0] + "|" + c.split("_")[1] for c in ok], index=ok)
    Dg, Dp = pd.get_dummies(grp).astype(float).values, pd.get_dummies(pd.Series([plex[c] for c in ok])).astype(float).values[:, 1:]
    Qf = Q.loc[Q[ok].notna().mean(axis=1) > .8, ok]
    Y = Qf.T.fillna(Qf.mean(axis=1)).T.values
    B = np.linalg.lstsq(np.c_[Dg, Dp], Y.T, rcond=None)[0]
    return pd.DataFrame(Y - (Dp @ B[Dg.shape[1]:, :]).T, index=Qf.index, columns=ok), grp


def pxd043768(side="LV"):
    """Independent LV/RV cohort (HFrEF with and without RV dysfunction, donors): LFQ log2, median-centred; returns matrix and HF flag."""
    des = pd.read_excel(PP + "pxd043768/RAWs_Description.xlsx", header=0)
    t = (des.iloc[:, :4] if side == "LV" else des.iloc[:, 5:9]).dropna()
    t.columns = ["raw", "side", "group", "patient"]
    p = pd.read_csv(PP + f"pxd043768/{'Left' if side == 'LV' else 'Right'}_Ventricle_proteinGroups.txt", sep="\t", low_memory=False)
    p.columns = [c.replace("﻿", "") for c in p.columns]
    p = p[p["Reverse"].isna() & p["Potential contaminant"].isna() & p["Only identified by site"].isna()]
    p["g"] = p["Fasta headers"].astype(str).str.extract(r"GN=(\S+)")[0]
    p = p[p["Protein IDs"].astype(str).str.count("sp\\|") == 1].dropna(subset=["g"]).drop_duplicates("g").set_index("g")
    cols = [f"LFQ intensity {int(r):02d}" for r in t.raw]
    Q = np.log2(p[cols].replace(0, np.nan).astype(float))
    Q = Q - Q.median() + Q.median().median()
    return Q, (t.group.values != "Control")
