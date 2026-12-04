"""Loaders that harmonise the LVAD/donor multi-omics sources onto common patient IDs.

Patient IDs: LVAD recipients as "LVAD<n>", organ donors as "CZD<n>", plasma controls as "K<n>",
heart-transplant explants as "HT<n>".
"""
import os
import re
import warnings
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HOME = os.path.expanduser("~")
FULL = os.path.join(HOME, "Desktop", "full")
DOWNLOADS = os.path.join(HOME, "Downloads")

GROUP_LABELS = {1: "Healthy", 2: "HFrEF", 3: "EAT_big", 4: "EAT_small", 5: "VA", 6: "noVA",
                7: "EAT_less_dense", 8: "EAT_denser"}


def _norm_id(raw):
    s = str(raw).strip().replace("#", "").replace(" ", "").upper()
    m = re.match(r"^(LVAD|LV|L)(\d+)$", s)
    if m:
        return f"LVAD{int(m.group(2))}"
    m = re.match(r"^(CZD|C)(\d+)$", s)
    if m:
        return f"CZD{int(m.group(2))}"
    m = re.match(r"^(K|HT|H)(\d+)$", s)
    if m:
        return f"{'HT' if m.group(1) in ('HT', 'H') else 'K'}{int(m.group(2))}"
    return s


@lru_cache()
def ms_coding():
    """Sample sheet of the tissue/secretome mass-spec run (one row per patient)."""
    c = pd.read_excel(os.path.join(FULL, "MassSpec_coding.xlsx"))
    c = c[c["Pacjent"].notna()].copy()
    rows = []
    for pid, g in c.groupby("Pacjent", sort=False):
        groups = {int(x) for x in str(g["Grupa"].iloc[0]).replace(" ", "").split(",") if x}
        heart = g.loc[g["Próbka"] == "Heart"]
        mass = heart["Objętość/Masa"].astype(str).str.replace(",", ".").str.extract(r"([\d.]+)")[0]
        rows.append({
            "patient": _norm_id(pid),
            "heart_no": int(g["Mięsień"].dropna().iloc[0]),
            "secretome_no": int(g["EAT sekretom"].dropna().iloc[0]),
            "heart_mass_g": float(mass.iloc[0]),
            "is_HF": int(2 in groups),
            "EAT_big": 1 if 3 in groups else (0 if 4 in groups else np.nan),
            "VA": 1 if 5 in groups else (0 if 6 in groups else np.nan),
            "EAT_denser": 1 if 8 in groups else (0 if 7 in groups else np.nan),
        })
    return pd.DataFrame(rows).set_index("patient")


def _ms_matrix(path, prefix, number_col):
    d = pd.read_excel(path)
    d["gene"] = d["Genes"].astype(str).str.split(";").str[0].str.strip()
    cols = [c for c in d.columns if re.match(rf"^{prefix}_\d+$", str(c))]
    X = d[["gene"] + cols].copy()
    X[cols] = X[cols].apply(pd.to_numeric, errors="coerce")
    X = X[X["gene"].ne("nan") & X["gene"].ne("")]
    X["_mean"] = X[cols].mean(axis=1)
    X = X.sort_values("_mean", ascending=False).drop_duplicates("gene").set_index("gene")[cols]
    # genes that occur only at a non-first position of a multi-gene protein group get that group's values
    # (indistinguishable paralogues, e.g. MOB1A;MOB1B) instead of being silently dropped
    allg = [str(x) for x in d["Genes"].tolist()]
    extra = {}
    for row, gs in enumerate(allg):
        for g in gs.split(";")[1:]:
            g = g.strip()
            if g and g not in X.index and g not in extra:
                extra[g] = pd.to_numeric(d.iloc[row][cols], errors="coerce").values
    if extra:
        X = pd.concat([X, pd.DataFrame(extra, index=cols).T])
    code = ms_coding()
    num_to_pid = {int(r[number_col]): pid for pid, r in code.iterrows()}
    X.columns = [num_to_pid[int(c.split("_")[1])] for c in X.columns]
    return X


@lru_cache()
def heart_proteome():
    """Myocardial tissue proteome, log2 (facility-normalised and imputed), genes x patients."""
    return _ms_matrix(os.path.join(FULL, "Results_250149_serca.xlsx"), "serce", "heart_no")


@lru_cache()
def secretome():
    """EAT explant secretome, log2 intensities, genes x patients."""
    return _ms_matrix(os.path.join(FULL, "sekretom", "Results_250149_sekretom.xlsx"), "sekre", "secretome_no")


@lru_cache()
def olink():
    """Plasma Olink Explore NPX, patients x gene symbols (mean over duplicate assays)."""
    o = pd.read_csv(os.path.join(HOME, "exerkines", "pre_quant.csv"), sep=";", usecols=["SampleID", "Assay", "NPX"])
    o = o[~o["SampleID"].astype(str).str.contains(r"_p2_", regex=True)]
    o["patient"] = o["SampleID"].map(_norm_id)
    o["NPX"] = pd.to_numeric(o["NPX"].astype(str).str.replace(",", "."), errors="coerce")
    return o.pivot_table(index="patient", columns="Assay", values="NPX", aggfunc="mean")


@lru_cache()
def clinical():
    """Per-LVAD clinical table (age, BMI, NT-proBNP, body composition, EAT) plus donor age/sex."""
    dk = pd.read_excel(os.path.join(FULL, "dane-klinicyne.xlsx"), header=None).iloc[1:, 3:]
    dk.columns = [str(c).strip() for c in dk.iloc[0]]
    dk = dk.iloc[1:].dropna(subset=["lvad no"])
    dk["patient"] = dk["lvad no"].map(lambda x: f"LVAD{int(x)}")
    dk = dk.set_index("patient").drop(columns=["lvad no"]).apply(pd.to_numeric, errors="coerce")
    dk.columns = ["age", "height", "weight", "BMI", "NTproBNP"][: dk.shape[1]]

    ex = pd.read_excel(os.path.join(DOWNLOADS, "Exerkines final summary 4_03.xlsx"))
    ex["patient"] = ex["Patient"].map(_norm_id)
    ex = ex.set_index("patient").drop(columns=["Patient"]).apply(pd.to_numeric, errors="coerce")
    ex = ex.drop(columns=[c for c in ("Age", "BMI") if c in ex.columns])

    cz = pd.read_excel(os.path.join(DOWNLOADS, "CZD_clinical data.xlsx"), header=1)
    cz = cz[cz["Sample no."].astype(str).str.startswith("CZD")]
    cz = pd.DataFrame({"age": pd.to_numeric(cz["Age"], errors="coerce").values,
                       "sex_M": (cz["Sex"].astype(str).str.upper().str[0] == "M").astype(float).values},
                      index=cz["Sample no."].map(_norm_id))
    dk = dk[~dk.index.duplicated(keep="first")]
    ex = ex[~ex.index.duplicated(keep="first")]
    cz = cz[~cz.index.duplicated(keep="first")]
    out = dk.join(ex, how="outer")
    out = pd.concat([out, cz[~cz.index.isin(out.index)]], axis=0, sort=False)
    return out


def _lipid_file(name):
    z = zipfile.ZipFile(os.path.join(FULL, "lipidomics_matrixes_preEngine.zip"))
    with z.open(name) as fh:
        d = pd.read_excel(fh)
    area = [c for c in d.columns if str(c).startswith("Norm. Area:")]
    ids = [re.sub(r"^Norm\. Area:\s*", "", str(c)).split(".raw")[0].strip() for c in area]
    keep = [(c, i) for c, i in zip(area, ids) if not re.match(r"^(QC|Blank)", i, re.I)]
    X = d[[c for c, _ in keep]].apply(pd.to_numeric, errors="coerce")
    X.columns = [_norm_id(i) for _, i in keep]
    X.index = d["Name"].astype(str).str.replace(r"\s*\[.*$", "", regex=True)
    X = X.groupby(level=0).sum(min_count=1)
    return X


@lru_cache()
def lipids(tissue="miesienSerc"):
    """Lipid areas, species x samples, NEG and POS modes stacked (raw normalised areas).

    tissue: 'miesienSerc' (myocardium; IDs C=donor, L=LVAD, H=explant), 'osocze' (plasma), 'tluszczNas' (EAT).
    Mapping of tissue L<n> to LVAD<n> and C<n> to CZD<n> is assumed, not verified.
    """
    neg = _lipid_file(f"nikard_{tissue}_lipidy_NEG.xlsx")
    pos = _lipid_file(f"nikard_{tissue}_lipidy_POS.xlsx")
    pos = pos.loc[~pos.index.isin(neg.index)]
    return pd.concat([neg, pos], axis=0)


@lru_cache()
def radiomics_myocardium():
    """Myocardial CT radiomics (bdanych-11) with voxel volume and voxel count recovered from feature identities."""
    df = pd.read_excel(os.path.join(DOWNLOADS, "bdanych-11.xlsx"), sheet_name="baza myocardium", header=[0, 1]).iloc[:, :95]
    cols = []
    for a, b in df.columns:
        if pd.isna(a) and pd.isna(b):
            cols.append(None)
        elif pd.isna(a) or str(a).startswith("Unnamed"):
            cols.append(str(b))
        elif pd.isna(b) or str(b).startswith("Unnamed"):
            cols.append(str(a))
        else:
            cols.append(f"{a}_{b}")
    df.columns = cols
    df = df.dropna(how="all").set_index(df.columns[0])
    df.index = [_norm_id(i) for i in df.index.astype(str)]
    df = df[~df.index.duplicated() & (df.index != "NAN")]
    feats = [c for c in df.columns if c and str(c).startswith(("firstorder_", "glcm_", "glrlm_", "glszm_", "gldm_", "ngtdm_"))]
    R = df[feats].apply(lambda s: pd.to_numeric(s.astype(str).str.replace(",", "."), errors="coerce"))
    R = R.dropna(subset=["firstorder_Energy", "firstorder_RootMeanSquared"])
    R["voxel_vol_mm3"] = R["firstorder_TotalEnergy"] / R["firstorder_Energy"]
    R["n_vox"] = R["firstorder_Energy"] / R["firstorder_RootMeanSquared"] ** 2
    R["mask_vol_ml"] = R["n_vox"] * R["voxel_vol_mm3"] / 1000
    return R
