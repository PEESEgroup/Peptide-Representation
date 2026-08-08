from pathlib import Path
import json
import pandas as pd

OUT = Path(__file__).resolve().parent

attn = pd.read_csv(OUT / "scmtp_attention_weights_long.csv")
boot = pd.read_csv(OUT / "scmtp_bootstrap_intervals.csv")
gates = pd.read_csv(OUT / "scmtp_gate_values.csv")
branches = pd.read_csv(OUT / "scmtp_branch_contributions.csv")
hp = pd.read_csv(OUT / "scmtp_hyperparameter_sensitivity.csv")
audit = pd.read_csv(OUT / "scmtp_sample_selection_audit.csv")

tables = {
    "Fig6a_QueryMaps": attn,
    "Fig6b_EvidenceSensitivity": boot[boot.analysis == "evidence_decile"],
    "Fig6b_SurfaceEnrichment": boot[boot.analysis == "surface_enrichment"],
    "Fig6c_TerminalGates": gates,
    "Fig6d_ScoreTailBranches": branches,
    "Fig6e_Hyperparameters": hp,
    "SampleAudit": audit,
}
for name, table in tables.items():
    table.to_csv(OUT / f"_xlsx_{name}.csv", index=False)

metadata = pd.DataFrame([
    ("Figure", "Supplementary Fig. 6"),
    ("Title", "Representative evidence routing and available hyperparameter sensitivity of SC-MTP"),
    ("Checkpoint", str((OUT.parents[1] / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp" / "k1_default" / "best_train32_model_calibrated.pt").resolve())),
    ("Configuration", str((OUT.parents[1] / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp" / "k1_default" / "train32_config.json").resolve())),
    ("Bootstrap", "500 percentile replicates; exact sequence cluster"),
    ("Query normalization", "Per peptide-surface pair and query over valid residues"),
    ("Attention interpretation", "Diagnostic routing weight; not causal attribution"),
    ("Terminal gates", "N/C-terminal gates are not implemented"),
    ("Score direction", "Lower computational interaction score indicates more favourable predicted adsorption"),
], columns=["item", "value"])
metadata.to_csv(OUT / "_xlsx_Metadata.csv", index=False)
