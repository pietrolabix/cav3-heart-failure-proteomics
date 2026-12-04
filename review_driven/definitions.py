"""Protein modules taken from Pradhan & Maczewski, Int. J. Mol. Sci. 2026, 27, 7948 (text, Figures 2-4, Table 1).

Inclusion rule: a protein enters if the review names it, or names its family, in connection with dystroglycan or DGC biology in
the heart. `NAMED` marks proteins named individually; the others are the members of a family the review names without listing
them. Module membership was fixed from the review text, before any effect in any cohort was inspected.
"""

MODULES = {
    # module id: (label, review section, genes)
    "R1_DGC": ("Dystrophin-glycoprotein complex", "1, 2, Fig. 2",
               ["DAG1", "DMD", "UTRN", "SGCA", "SGCB", "SGCD", "SGCG", "SGCE", "SGCZ", "SSPN", "SNTA1", "SNTB1", "SNTB2", "SNTG1",
                "SNTG2", "DTNA", "DTNB", "DRP2", "NOS1"]),
    "R2_SG_SSPN": ("Sarcoglycan-sarcospan subcomplex", "2", ["SGCA", "SGCB", "SGCD", "SGCG", "SGCE", "SGCZ", "SSPN"]),
    "R3_GLYCO": ("Matriglycan and O-mannosylation machinery", "2, 3, 5, 7, 13",
                 ["POMT1", "POMT2", "POMGNT1", "POMGNT2", "B3GALNT2", "FKTN", "FKRP", "LARGE1", "LARGE2", "CRPPA", "RXYLT1",
                  "GMPPB", "DPM1", "DPM2", "DPM3", "DOLK", "MPDU1", "B4GALNT2"]),
    "R4_LIGANDS": ("Extracellular dystroglycan ligands", "1, 2, Figs. 2-3",
                   ["LAMA2", "LAMB1", "LAMC1", "AGRN", "HSPG2", "EGFLAM", "THBS1", "THBS2", "THBS3", "THBS4"]),
    "R5_REPAIR": ("Membrane repair", "4", ["DYSF", "TRIM72", "ANXA1", "ANXA2", "ANXA5", "ANXA6", "CAV3"]),
    "R6_TTUBULE": ("T-tubule and excitation-contraction coupling", "5", ["CACNA1C", "RYR2", "ATP2A2", "CASQ2"]),
    "R7_HIPPO": ("Hippo-YAP", "6, Fig. 3", ["YAP1", "WWTR1", "TEAD1", "TEAD2", "TEAD3", "TEAD4", "LATS1", "LATS2", "STK3", "STK4"]),
    "R8_MRTF_SRF": ("MRTF-SRF", "6, Fig. 3", ["SRF", "MRTFA", "MRTFB", "ACTN2"]),
    "R9_MECHANO": ("Integrin and mechanosensing", "6, 11",
                   ["ITGB1", "ITGA5", "ITGA7", "PTK2", "SRC", "PIEZO1", "PIEZO2", "TRPV4", "MAPK1", "MAPK3", "AKT1"]),
    "R10_PROTEOLYSIS": ("Dystroglycan-cleaving proteases", "8, 13", ["MMP9", "MMP2", "CAPN1", "CAPN2", "CAPNS1"]),
    "R11_PROTEASOME": ("Proteasome", "9",
                       [f"PSMA{i}" for i in range(1, 8)] + [f"PSMB{i}" for i in range(1, 8)] + [f"PSMC{i}" for i in range(1, 7)]),
    "R12_FIBROSIS": ("Fibrosis and TGF-beta", "11",
                     ["TGFB1", "SMAD2", "SMAD3", "ACTA2", "COL1A1", "COL1A2", "COL2A1", "COL3A1", "FN1", "NOX4"]),
}

SINGLE = {"GJA1": "Connexin 43, section 4", "ACTB": "Actin, Fig. 2", "ACTG1": "Actin, Fig. 2"}

NAMED = {"DAG1", "DMD", "UTRN", "SSPN", "DRP2", "NOS1", "POMT1", "POMT2", "POMGNT1", "POMGNT2", "B3GALNT2", "FKTN", "FKRP", "LARGE1",
         "LARGE2", "CRPPA", "RXYLT1", "GMPPB", "DPM1", "DPM2", "DPM3", "DOLK", "MPDU1", "B4GALNT2", "AGRN", "HSPG2", "EGFLAM", "DYSF",
         "TRIM72", "ANXA6", "CAV3", "CACNA1C", "RYR2", "ATP2A2", "CASQ2", "YAP1", "WWTR1", "SRF", "MRTFA", "MRTFB", "ACTN2", "PTK2",
         "SRC", "TRPV4", "MMP9", "TGFB1", "ACTA2", "FN1", "NOX4", "GJA1", "COL1A1", "COL1A2", "COL2A1"}

OXPHOS_PREFIX = ("NDUF", "SDHA", "SDHB", "SDHC", "SDHD", "UQCR", "CYC1", "COX4", "COX5", "COX6", "COX7", "COX8", "ATP5")
OXPHOS_EXCLUDE = {"NDUFAF1", "NDUFAF2", "NDUFAF3", "NDUFAF4", "NDUFAF5", "NDUFAF6", "NDUFAF7", "NDUFAF8", "UQCC1", "UQCC2", "UQCC3"}

SARCOMERE = ["TNNT2", "TNNI3", "MYL2", "MYL3", "MYBPC3"]


def oxphos(universe):
    return sorted(g for g in universe if str(g).startswith(OXPHOS_PREFIX) and g not in OXPHOS_EXCLUDE)


def all_proteins():
    out = {}
    for mid, (_, _, genes) in MODULES.items():
        for g in genes:
            out.setdefault(g, []).append(mid)
    for g in SINGLE:
        out.setdefault(g, []).append("single")
    return out
