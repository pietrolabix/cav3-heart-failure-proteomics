"""Shared helpers for amendment 3 (mechanistic discrimination). Rules are in results/FREEZE.txt."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from run_review import *  # noqa: F401,F403,E402
import definitions as DEF  # noqa: E402

pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200, "display.max_colwidth", 60)
RNA = os.path.expanduser("~/dgc_ijms/external/rna/")
ANN = os.path.expanduser("~/dgc_ijms/external/annotations/")
CLASSES = {"cardiomyocyte": ["cardiomyocytes"], "fibroblast": ["fibroblasts"], "endothelial": ["vascular endothelial cells"],
           "myeloid": ["macrophages", "monocytes"], "smooth_muscle": ["smooth muscle cells", "vascular smooth muscle cells", "pericytes"]}
CAVEOLAR = ["CAV3", "CAV1", "CAV2", "CAVIN1", "CAVIN2", "CAVIN3", "CAVIN4", "EHD2", "EHD4", "PACSIN2", "PACSIN3", "POPDC1", "POPDC2"]
TSYSTEM = ["BIN1", "JPH1", "JPH2", "CACNA1C", "CACNA2D1", "CACNB2", "RYR2", "DYSF", "TRIM72", "TCAP", "MTM1", "SPEG", "NEXN", "ATP1A2", "SLC8A1"]


def hpa_cell():
    d = pd.read_csv(RNA + "rna_single_cell_type.tsv", sep="\t")
    return d.pivot_table(index="Gene name", columns="Cell type", values="nCPM", aggfunc="max")


def markers(ratio=4.0, floor=20.0):
    """Genes restricted to one heart cell class in HPA, excluding mitochondrial proteins."""
    w = hpa_cell()
    m = pd.DataFrame({k: w[[c for c in v if c in w.columns]].max(axis=1) for k, v in CLASSES.items()})
    mito = set(open(ANN + "mitochondrion.txt").read().split())
    out = {}
    for k in m.columns:
        rest = m.drop(columns=k).max(axis=1)
        out[k] = sorted(g for g in m.index[(m[k] >= floor) & (m[k] >= ratio * rest.clip(lower=1))] if g not in mito)
    return out


def cohorts():
    X, meta, L, gl, P, gp = load()
    yD, yL = meta.is_HF.values.astype(bool), (gl != "Donor").values
    keep = gp.isin(["ICM", "DCM", "HCMrEF", "normal"]).values
    Pc, yP = P.loc[:, keep], gp[keep].isin(["ICM", "DCM", "HCMrEF"]).values
    return {"D": (X, yD), "L": (L, yL), "P": (Pc, yP)}


def residual(y, Z):
    """Residuals of y on Z, both rank-transformed so that the partial correlation stays a Spearman type."""
    r = pd.Series(y).rank().values.astype(float)
    Zr = np.c_[np.ones(len(r)), *[pd.Series(z).rank().values for z in Z]]
    return r - Zr @ np.linalg.lstsq(Zr, r, rcond=None)[0]


def fisher_ci(r, n, k=0):
    if n - k - 3 <= 0:
        return np.nan, np.nan
    z, se = np.arctanh(np.clip(r, -.999, .999)), 1 / np.sqrt(n - k - 3)
    return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))
