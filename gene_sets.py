"""Curated gene sets for dystrophin-glycoprotein complex (DGC) analyses."""

GENE_SETS = {
    # Core DGC: dystrophin/utrophin, dystroglycan, sarcoglycan-sarcospan, cytoplasmic partners
    "DGC_core": ["DMD", "UTRN", "DAG1", "SGCA", "SGCB", "SGCD", "SGCG", "SGCE", "SSPN",
                 "SNTA1", "SNTB1", "SNTB2", "DTNA", "DTNB", "CAV3", "NOS1"],
    "Sarcoglycans": ["SGCA", "SGCB", "SGCD", "SGCG"],
    # Enzymes building matriglycan on alpha-dystroglycan
    "DG_glycosylation": ["LARGE1", "FKTN", "FKRP", "POMT1", "POMT2", "POMGNT1", "POMGNT2", "B4GAT1",
                         "B3GALNT2", "POMK", "RXYLT1", "CRPPA", "DPM1", "DPM2", "DPM3", "GMPPB"],
    # Basement-membrane ligands of alpha-dystroglycan
    "BM_ligands": ["LAMA2", "LAMB1", "LAMB2", "LAMC1", "AGRN", "HSPG2", "NID1", "NID2", "COL4A1", "COL4A2"],
    # Integrin-based costamere (parallel mechanical link)
    "Costamere_integrin": ["ITGB1", "ITGA7", "VCL", "TLN1", "TLN2", "ILK", "PXN", "PTK2", "DES", "PLEC",
                           "FLNC", "SPTBN1", "ANK2"],
    "Hippo_core": ["YAP1", "WWTR1", "TEAD1", "TEAD4", "LATS1", "LATS2", "STK3", "STK4", "SAV1", "MOB1A",
                   "MOB1B", "NF2"],
    # Canonical YAP/TAZ-TEAD transcriptional targets
    "YAP_targets": ["CCN1", "CCN2", "ANKRD1", "AMOTL2", "AXL", "SERPINE1", "AJUBA", "NT5E", "FOSL1",
                    "TGFB2", "NUAK2"],
    "SRF_MRTF_core": ["SRF", "MRTFA", "MRTFB"],
    # Canonical SRF/MRTF (CArG) targets
    "SRF_targets": ["ACTA2", "TAGLN", "CNN1", "CNN2", "MYL9", "VCL", "FHL2", "CSRP1", "ZYX", "FLNA",
                    "TPM2", "ACTG1", "ACTB", "MYH9"],
    "Mito_OXPHOS": ["NDUFS1", "NDUFS2", "NDUFA9", "NDUFV1", "SDHA", "SDHB", "UQCRC1", "UQCRC2", "CYC1",
                    "COX4I1", "COX5A", "ATP5F1A", "ATP5F1B", "CKMT2", "CS", "TFAM", "VDAC1"],
    "Fibrosis_ECM": ["COL1A1", "COL1A2", "COL3A1", "COL5A1", "POSTN", "FN1", "LUM", "DCN", "FBN1", "TNC",
                     "THBS4", "LOX"],
    # nNOS-syntrophin-caveolin axis and Ca2+/conduction proteins relevant for arrhythmia
    "Arrhythmia_axis": ["NOS1", "SNTA1", "CAV3", "SCN5A", "GJA1", "RYR2", "ATP2A2", "PLN", "CASQ2",
                        "CAMK2D", "KCNJ2"],
    "HF_stress": ["NPPA", "NPPB", "ANKRD1", "MYH7", "XIRP2", "CRYAB", "HSPB1"],
}

# DGC-related proteins measured on the Olink Explore platform (plasma)
OLINK_DGC = ["DAG1", "DMD", "SGCG", "DTNB", "NOS1", "B4GAT1", "LAMB1", "ITGB1"]
