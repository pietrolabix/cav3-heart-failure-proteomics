"""Supplementary workbook: one sheet per CSV in this folder, group labels LVAD/CZD replaced by failing/donor."""
import glob
import os
import re
import sys
import pandas as pd

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
key = lambda f: [int(x) if x.isdigit() else x for x in re.findall(r"\d+|\D+", os.path.basename(f).split("_")[0])]  # noqa: E731
with pd.ExcelWriter(out) as w:
    for f in sorted(glob.glob(os.path.join(here, "TableS*.csv")), key=key):
        d = pd.read_csv(f)
        d.columns = [str(c).replace("LVAD", "failing").replace("CZD", "donor") for c in d.columns]
        d = d.replace({r"LVAD": "failing", r"CZD": "donor"}, regex=True)
        d.to_excel(w, sheet_name=os.path.basename(f).split("_")[0], index=False)
print("written", out)
