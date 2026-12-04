"""Local checks: dynamic range of the rat TMT data and the DAG1 result in PXD043768."""
import warnings
from mechlib import *  # noqa: F401,F403
warnings.filterwarnings("ignore")
PP = os.path.expanduser("~/dgc_ijms/external/public_prot/")
T_ = pd.read_csv(RES + "/H10_public_proteomes.csv")
print(T_[(T_.dataset == "PXD043768") & T_.gene.isin(["DAG1", "CAV3", "DYSF", "CAVIN1"]) & T_.contrast.str.startswith("all")][["contrast", "gene", "n_case", "n_ctrl", "lfc", "lo", "hi", "excess", "ex_lo", "ex_hi"]].round(2).to_string(index=False))
r = pd.read_excel(PP + "pxd047022/AOB_PAB_LVRV_TMT_RAT_MOUSE_HUMAN_Protein_ID.xlsx")
r = r[r.Species == "Rattus norvegicus"]
r["G"] = r["Gene Name"].astype(str).str.extract(r"([A-Za-z0-9-]+)")[0].str.upper()
r = r.drop_duplicates("G").set_index("G")
Q = np.log2(r[[c for c in r.columns if c.startswith(("LV_", "RV_"))]].apply(pd.to_numeric, errors="coerce").replace(0, np.nan))
def diff(a, b, side):
    A = Q[[c for c in Q.columns if c.startswith(f"{side}_{a}_")]].mean(axis=1)
    B = Q[[c for c in Q.columns if c.startswith(f"{side}_{b}_")]].mean(axis=1)
    return A - B
for lab, a, b, s in [("AOB failure LV", "AOB-F", "Sham-LF", "LV"), ("PAB failure RV", "PAB-F", "Sham-RF", "RV")]:
    d = diff(a, b, s).dropna()
    print(lab, "n", len(d), "pct 1/99", np.round(np.percentile(d, [1, 99]), 2), "max up", d.nlargest(6).round(2).to_dict(), "max down", d.nsmallest(4).round(2).to_dict())
    print("   ", {g: round(float(d[g]), 2) for g in ["NPPA", "NPPB", "POSTN", "COL1A1", "ATP2A2", "CAV3", "CAV1"] if g in d.index})
# human dynamic range for comparison
d = pd.read_excel(PP + "commbio/moesm4.xls", sheet_name="Supplementary Data 1", header=1)
d = d[~d.iloc[:, 0].astype(str).duplicated()].set_index(d.columns[0]).apply(pd.to_numeric, errors="coerce")
m = pd.read_excel(PP + "commbio/moesm4.xls", sheet_name="Supplementary Data 2", header=1).set_index("Sample")
hd = d[m.index[(m.Condition != "Donor") & (m.Location == "LV")]].mean(axis=1) - d[m.index[(m.Condition == "Donor") & (m.Location == "LV")]].mean(axis=1)
print("human Sydney LV pct 1/99", np.round(np.nanpercentile(hd, [1, 99]), 2), {g: round(float(hd[g]), 2) for g in ["NPPA", "POSTN", "CAV3"] if g in hd.index})
