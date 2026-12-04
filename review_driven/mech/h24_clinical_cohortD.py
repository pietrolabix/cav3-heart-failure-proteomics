"""Cohort D clinical table (de-identified) and echo against the mechanism indices. Identifier columns are never read."""
import re, warnings
from statsmodels.stats.multitest import multipletests
from geomlib import *  # noqa: F401,F403
warnings.filterwarnings("ignore")
rng = np.random.default_rng(59)
F = os.path.expanduser("~/Downloads/LVAD i Follow-up BAZA_96.xlsx")
hdr = pd.read_excel(F, "Database_LVAD", header=None, nrows=2)
lab = [(str(hdr.iat[1, j]) if str(hdr.iat[1, j]) != "nan" else str(hdr.iat[0, j])).strip() for j in range(hdr.shape[1])]
FORBID = {1, 2, 3, 5, 7}  # surname, first name, implant date, ID, PESEL
want = ["LVAD no.", "Wiek", "Wzrost", "Waga", "BMI", "BSA", "Etiologia", "Czas trwania NS (dni)", "NYHA", "NN", "cukrzyca leczona p.o", "cukrzyca leczona s.c", "POCHP",
        "Utrwalone AF", "Napadowe AF", "ICD", "CRT-d", "LVEDd", "LVESd", "LVVol", "LA (mm)", "LAVol", "EF", "TAPSE (mm)", "sPAP", "mPAP", "śr PCW", "PVR", "CO", "HGB", "GFR", "Kreatynina",
        "Albumina", "CRP", "NtproBNP", "ACE-I", "sartan", "ARNI", "Beta-bloker", "MRA", "SGLT2-I", "diuretyk pętlowy", "amiodaron", "dobutamina", "noradrenalina", "KLASA INTERMACS", "VO2 max (ml/min/kg)"]
idx_ = [j for j, l in enumerate(lab) if l in want and j not in FORBID]
seen, keep = set(), []
for j in idx_:
    if lab[j] not in seen:
        seen.add(lab[j]); keep.append(j)
d = pd.read_excel(F, "Database_LVAD", header=None, skiprows=2, usecols=keep)
d.columns = [lab[j] for j in keep]
d = d[pd.to_numeric(d["LVAD no."], errors="coerce").notna()].copy()
d["code"] = "LVAD" + pd.to_numeric(d["LVAD no."]).astype(int).astype(str)
X, meta, *_ = load()
lv = [c for c in X.columns if c.startswith("LVAD")]
D = d.set_index("code").reindex(lv)
print("proteome LVAD found in clinical file:", int(D["LVAD no."].notna().sum()), "of", len(lv))
nyha = D["NYHA"].astype(str).str.strip()
gfr_cens = D["GFR"].astype(str).str.contains(">")
num = D.drop(columns=["LVAD no.", "Etiologia", "NYHA"]).apply(lambda c: pd.to_numeric(c.astype(str).str.replace(",", ".").str.extract(r"(-?[\d.]+)")[0], errors="coerce"))
num["Etiologia"] = D["Etiologia"].astype(str)
num.to_csv(os.path.expanduser("~/dgc_ijms/manuscript/versions/v12/tables/cohortD_LVAD_clinical_deidentified.csv"))
# donors
c = pd.read_excel(os.path.expanduser("~/dgc_ijms/sources/09_kliniczne_dawcy_CZD.xlsx"), "Patient clinical data", header=1, usecols=lambda x: x in ("Sample no.", "Sex", "Age", "Przyczyna zgonu", "BMI", "wazopresyjne", "Kreatynina (mg%)"))
c["code"] = "CZD" + c["Sample no."].astype(str).str.extract(r"(\d+)")[0]
dn = [x for x in X.columns if x.startswith("CZD")]
C = c.drop_duplicates("code").set_index("code").reindex(dn)
print("donors found:", int(C["Age"].notna().sum()), "of", len(dn))
olm = olink_design()[1].reindex(lv)["plec"]
def fmt(v, kind="mediqr"):
    v = pd.to_numeric(v, errors="coerce").dropna()
    if not len(v): return "n/a"
    if kind == "n": return f"{int((v == 1).sum())}/{len(v)}"
    return f"{v.median():.1f} [{v.quantile(.25):.1f}--{v.quantile(.75):.1f}] (n={len(v)})"
rows = [("Age, years", fmt(num["Wiek"]), fmt(C["Age"])), ("BMI, kg/m$^2$", fmt(num["BMI"]), fmt(C["BMI"])),
        ("Male sex, n", f"{int((olm=='M').sum())}/{int(olm.notna().sum())}", f"{int((C['Sex'].astype(str).str.upper().str.startswith('M')).sum())}/{int(C['Sex'].notna().sum())}"),
        ("Aetiology DCM/ICM/other", f"{num.Etiologia.str.upper().str.contains('DCM|DILAT').sum()}/{num.Etiologia.str.upper().str.contains('ICM|NIEDOKRW').sum()}/{len(num)-num.Etiologia.str.upper().str.contains('DCM|DILAT|ICM|NIEDOKRW').sum()}", "--"),
        ("Heart failure duration, days", fmt(num["Czas trwania NS (dni)"]), "--"), ("NYHA class III / III--IV / IV, n", f"{(nyha=='III').sum()}/{(nyha=='III/IV').sum()}/{(nyha=='IV').sum()}", "--"), ("INTERMACS profile", fmt(num["KLASA INTERMACS"]), "--"),
        ("LVEF, \\%", fmt(num["EF"]), "--"), ("LVEDd, mm", fmt(num["LVEDd"]), "--"), ("LVESd, mm", fmt(num["LVESd"]), "--"), ("LV volume, mL", fmt(num["LVVol"]), "--"),
        ("TAPSE, mm", fmt(num["TAPSE (mm)"]), "--"), ("sPAP, mmHg", fmt(num["sPAP"]), "--"), ("PCWP, mmHg", fmt(num["śr PCW"]), "--"), ("Cardiac output, L/min", fmt(num["CO"]), "--"),
        ("NT-proBNP, pg/mL", fmt(num["NtproBNP"]), "--"), ("eGFR $>$60 reported, n", f"{int(gfr_cens.sum())}/{len(gfr_cens)}", "--"), ("eGFR if $\\le$60, mL/min/1.73 m$^2$", fmt(num["GFR"][~gfr_cens.values]), "--"), ("Creatinine", fmt(num["Kreatynina"]), fmt(C["Kreatynina (mg%)"])),
        ("Haemoglobin, g/dL", fmt(num["HGB"]), "--"), ("CRP, mg/L", fmt(num["CRP"]), "--"), ("Diabetes (oral or insulin), n", fmt(((num["cukrzyca leczona p.o"] == 1) | (num["cukrzyca leczona s.c"] == 1)).astype(int), "n"), "--"),
        ("Hypertension, n", fmt(num["NN"], "n"), "--"), ("Atrial fibrillation (permanent), n", fmt(num["Utrwalone AF"], "n"), "--"), ("ICD or CRT-D, n", fmt(((num["ICD"] == 1) | (num["CRT-d"] == 1)).astype(int), "n"), "--"),
        ("Beta-blocker, n", fmt(num["Beta-bloker"], "n"), "--"), ("ACE-I/ARB/ARNI, n", fmt(((num["ACE-I"] == 1) | (num["sartan"] == 1) | (num["ARNI"] == 1)).astype(int), "n"), "--"),
        ("MRA, n", fmt(num["MRA"], "n"), "--"), ("SGLT2 inhibitor, n", fmt(num["SGLT2-I"], "n"), "--"), ("Loop diuretic, n", fmt(num["diuretyk pętlowy"], "n"), "--"), ("Amiodarone, n", fmt(num["amiodaron"], "n"), "--"),
        ("Vasopressors before procurement, n", "--", f"{int((C['wazopresyjne'].notna() & C['wazopresyjne'].astype(str).str.strip().ne('') & ~C['wazopresyjne'].astype(str).str.lower().str.contains('nie|brak|^0$')).sum())}/{len(C)}"),
        ("Inotropes before implant (dobutamine or noradrenaline), n", fmt(((num["dobutamina"] == 1) | (num["noradrenalina"] == 1)).astype(int), "n"), "--"),
        ("Tissue mass analysed, g", fmt(meta.heart_mass_g[lv]), fmt(meta.heart_mass_g[dn]))]
T = pd.DataFrame(rows, columns=["Variable", f"LVAD (n={len(lv)})", f"Donor (n={len(dn)})"])
T.to_csv(os.path.expanduser("~/dgc_ijms/manuscript/versions/v12/tables/table1_cohortD.csv"), index=False)
with open(os.path.expanduser("~/dgc_ijms/manuscript/versions/v12/tables/table1_cohortD.tex"), "w") as fh:
    fh.write("\\begin{tabular}{lll}\n\\toprule\n" + " & ".join(T.columns) + " \\\\\n\\midrule\n")
    for r in T.itertuples(index=False):
        fh.write(" & ".join(str(x) for x in r) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print(T.to_string(index=False))
# echo vs mechanism within LVAD
S_ = ["ATP1A1", "ATP1A2", "ATP1B1", "FXYD1", "SLC8A1", "SLC2A1", "SLC2A4", "SCN5A", "SLC4A3", "SLC16A1", "ATP2B4", "CD36", "CACNA1C", "CACNA2D1"]
Xn = X.apply(pd.to_numeric, errors="coerce")
S = idx(Xn, S_)[0]
MHC = np.log2((2 ** Xn.loc[["MYH6", "MYH7"]]).sum()); MHC = MHC - MHC.median()
I = pd.DataFrame({"CAV3_per_membrane": (Xn.loc["CAV3"] - Xn.loc["CAV3"].median()) - S, "DGC_per_membrane": idx(Xn, DGC)[0] - S, "MHC_per_DGC": MHC - idx(Xn, DGC)[0],
                  "CAV3_to_CAVIN4": (Xn.loc["CAV3"] - Xn.loc["CAV3"].median()) - (Xn.loc["CAVIN4"] - Xn.loc["CAVIN4"].median())}).loc[lv]
W = []
for m_ in I.columns:
    for t in ["LVEDd", "LVESd", "LVVol", "EF", "TAPSE (mm)", "KLASA INTERMACS", "Czas trwania NS (dni)"]:
        f = pd.DataFrame({"a": I[m_], "b": num[t]}).dropna()
        if len(f) < 8: continue
        r = stats.spearmanr(f.a, f.b)[0]
        nl = np.array([stats.spearmanr(f.a.values, rng.permutation(f.b.values))[0] for _ in range(10000)])
        lo, hi = fisher_ci(r, len(f))
        W.append({"index": m_, "trait": t, "n": len(f), "rho": r, "lo": lo, "hi": hi, "p_perm": (1 + (np.abs(nl) >= abs(r)).sum()) / 10001})
W = pd.DataFrame(W); W["q_BH"] = multipletests(W.p_perm, method="fdr_bh")[1]
W.to_csv(RES + "/H24_D_echo_vs_mechanism.csv", index=False)
print(W.round(3).to_string(index=False))
