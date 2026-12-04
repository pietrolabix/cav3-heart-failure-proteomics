"""Plasma lipid panel (about one month before LVAD) for the 17 proteome patients; identifier columns never read."""
import os, re
from geomlib import *  # noqa: F401,F403
F = os.path.expanduser("~/Downloads/LVAD i Follow-up BAZA_96.xlsx")
hdr = pd.read_excel(F, "Database_LVAD", header=None, nrows=2)
lab = [(str(hdr.iat[1, j]) if str(hdr.iat[1, j]) != "nan" else str(hdr.iat[0, j])).strip() for j in range(hdr.shape[1])]
FORBID = {1, 2, 3, 5, 7}
keep = [j for j, l in enumerate(lab) if j not in FORBID and l in ("LVAD no.", "Cholesterol całk", "LDL", "HDL")]
keep = [j for i, j in enumerate(keep) if lab[j] not in [lab[k] for k in keep[:i]]]
d = pd.read_excel(F, "Database_LVAD", header=None, skiprows=2, usecols=keep); d.columns = [lab[j] for j in keep]
d = d[pd.to_numeric(d["LVAD no."], errors="coerce").notna()].copy(); d["code"] = "LVAD" + pd.to_numeric(d["LVAD no."]).astype(int).astype(str)
X, meta, *_ = load(); lv = [c for c in X.columns if c.startswith("LVAD")]
D = d.drop_duplicates("code").set_index("code").reindex(lv).drop(columns=["LVAD no."])
rows = []
for c in D.columns:
    v = pd.to_numeric(D[c].astype(str).str.replace(",", ".").str.extract(r"(-?[\d.]+)")[0], errors="coerce")
    rows.append({"variable": c, "n": int(v.notna().sum()), "median": v.median(), "q1": v.quantile(.25), "q3": v.quantile(.75)})
R = pd.DataFrame(rows); R.to_csv(RES + "/H24b_plasma_lipids_cohortD.csv", index=False); print(R.to_string(index=False))
