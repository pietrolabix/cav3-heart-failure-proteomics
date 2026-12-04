"""Check that every fold value with an interval in manuscript_v18.tex exists in the result tables (2-decimal match)."""
import re, os, glob
import numpy as np, pandas as pd
R = os.path.expanduser("~/dgc_ijms/review_driven/results/")
pool = set()
def add(*v):
    for x in v:
        if pd.notna(x):
            pool.add(round(float(x), 2))
for f in ["H19_D_scaling_LVAD_vs_CZD.csv", "H21_D_caveolin_specific.csv", "H20_replication_by_cohort.csv"]:
    d = pd.read_csv(R + f)
    lo, hi = [c for c in d.columns if c in ("lo",)][0], "hi"
    for r in d.itertuples():
        add(r.fold, 2 ** getattr(r, lo), 2 ** r.hi)
for f in ["H22_D_actomyosin_decomposition.csv", "H22_weighted_MHC_ratios.csv"]:
    d = pd.read_csv(R + f)
    for r in d.itertuples():
        add(r.fold, r.lo, r.hi, 1 / r.fold, 1 / r.lo, 1 / r.hi)
d = pd.read_csv(R + "H15_classes_L_vs_C.csv")
for r in d.itertuples():
    add(r.diff_log2_L_minus_C, r.lo, r.hi, 2 ** r.diff_log2_L_minus_C, 2 ** r.lo, 2 ** r.hi, r.q_BH)
for f in ["H19_D_scaling_within_LVAD.csv", "H20_replication_within_HF.csv", "H24_D_echo_vs_mechanism.csv", "H18_D_within_LVAD.csv"]:
    d = pd.read_csv(R + f)
    for r in d.itertuples():
        add(r.rho, r.lo, r.hi)
for f, cols in [("H1_MAGNet_mRNA.csv", ["log2FC", "ci_lo", "ci_hi"]), ("H1_atlas_cardiomyocyte_mRNA.csv", ["log2FC", "ci_lo", "ci_hi"])]:
    d = pd.read_csv(R + f)
    for c in cols:
        for x in d[c]:
            add(x)
d = pd.read_csv(R + "H25_D_reference_panel.csv")
for r in d.itertuples():
    add(r.fold, r.lo, r.hi, r.sd_failing, r.sd_donor, r.q_BH)
d = pd.read_csv(R + "H25_D_CAV3_vs_reference_within_failing.csv")
for r in d.itertuples():
    add(r.rho, r.lo, r.hi)
t = open("manuscript_v18.tex").read()
body = t[t.index("\\section{Results}"):t.index("\\section{Conclusions}")] + t[t.index("\\abstract{"):t.index("\\keyword")]
body = re.sub(r"\\begin\{table\}.*?\\caption\{Characteristics.*?\\end\{table\}", "", body, flags=re.S)
nums = set(re.findall(r"(?<![\d.])-?\d\.\d{2}(?!\d)", body.replace("$-$", "-").replace("$-", "-").replace("--", " ")))
miss = sorted(x for x in nums if round(abs(float(x)), 2) not in pool and round(float(x), 2) not in pool)
print("two-decimal numbers checked:", len(nums), "| not found in result tables:", miss)
# Amendment 15 (reviewer checks)
d = pd.read_csv(R + "H27_D_reviewer_group_tests.csv")
for r in d.itertuples():
    add(r.fold, r.lo, r.hi, r.q_BH)
for f in ["H27_D_CAV3_DGC_shared_denominator.csv", "H27_D_CAV3_vs_lipids_within_failing.csv"]:
    for r in pd.read_csv(R + f).itertuples():
        add(r.rho, r.lo, r.hi)
d = pd.read_csv(R + "H27_transcripts_caveolar_DGC_reference.csv")
for c in d.columns[2:]:
    for x in d[c]:
        add(x)
d = pd.read_csv(R + "H21_D_caveolin_specific.csv")
for r in d.itertuples():
    add(r.q_BH)
miss2 = sorted(x for x in nums if round(abs(float(x)), 2) not in pool and round(float(x), 2) not in pool)
print("after amendment 15 tables:", len(nums), "| not found:", miss2)

# Amendment 16 (in-source fragments)
d = pd.read_csv(R + "H28_classes_filtered_vs_unfiltered.csv")
for col in ["diff_log2_filtered", "lo_filtered", "hi_filtered"]:
    for x in d[col].dropna():
        add(x, 2 ** x)
for x in d.q_BH_filtered.dropna():
    add(x)
for r in pd.read_csv(R + "H28b_ceramide_coelution_sensitivity.csv").itertuples():
    add(r.diff_log2, r.lo, r.hi, r.q_BH)
miss3 = sorted(x for x in nums if round(abs(float(x)), 2) not in pool and round(float(x), 2) not in pool)
print("after amendment 16 tables:", len(nums), "| not found:", miss3)
