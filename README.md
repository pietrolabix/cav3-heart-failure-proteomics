# Caveolin-3 in end-stage human heart failure: analysis code

Code and analysis plan for: Łaba P.J. et al., *Selective Reduction of Caveolin-3 in End-Stage Human Heart Failure: A Myocardial Proteomic and Lipidomic Study* (Int. J. Mol. Sci., under review, ijms-4741932).

## Contents

| Folder | What it holds |
|---|---|
| `plan/` | Time-stamped analysis plan (`FREEZE.txt`: every amendment was written before the analysis it describes was computed) and the plan documents it refers to |
| `review_driven/mech/` | One script per analysis family (`hNN_*.py`); each writes its result tables to `review_driven/results/` |
| `review_driven/`, `advanced/`, root | Shared loaders, protein sets and statistics used by those scripts |
| `figures/` | Figures, supplementary workbook and a check of every number in the manuscript against the result tables |

Main scripts by manuscript section: references and CAV3 (3.2) `h25`, `h27`; caveolar proteins (3.3) `h21`; DGC (3.4) `h19`, `h27`; sarcomere and myosin-to-DGC index (3.5) `h22`, `h27`; heart lipids (3.6) `h14`, `h15`, `h28`, `h28b`, `h28c`, `h29`; clinical correlations (3.7) `h24`, `h26`; external cohorts (3.8) `h10`, `h20`; intervals and p values completed in revision `h30`.

## Data

Patient-level clinical data and the per-sample proteomic and lipidomic matrices are not public; they are available from the corresponding author on reasonable request, in accordance with the ethics approval. Public data used: PRIDE PXD018678, PXD008934, PXD043768, PXD047022, PXD052878; GEO GSE141910; the single-nucleus atlas of Reichart et al. (2022). File locations are set at the top of `data.py`, `advanced/common.py` and `review_driven/mech/mechlib.py`.

## Environment

Python 3.12 with NumPy 2.5, pandas 3.0, SciPy 1.18, statsmodels 0.15, PyTorch 2.14 (permutations run on Apple MPS or CPU) and matplotlib 3.11 (`requirements.txt`).
