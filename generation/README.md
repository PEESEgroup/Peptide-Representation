# Generation workflows

[Train42 and audit commands](cargo_flow/README_Train42_CARGO_Flow.md) cover the
exploratory 8–18 residue searches and the matched test and search comparisons
in Methods S6 and Tables S59, S61 and S62. The search wrapper uses the public ESM-2 t6/8M
representation. Its predictions require their own test assessment. The archived
runs and the corrected zero-offset implementation are documented separately.

The manuscript calls the method ARGO-Flow. Source paths and historical configuration fields retain `cargo_flow` or `CARGO-Flow`. The full ARGO-Flow library contains 5,095 distinct sequences, of which 4,975 passed the filters and had complete profiles. The matched libraries contain 5,032 distinct sequences each. The matched ARGO-Flow subset includes 4,912 of the 4,975 eligible sequences. Five of the six selective Pareto candidates and three broad-response candidates appear in Fig. S14.

[Supporting-data checks](../validation/README.md) use six ranked exports for Table S65. Table S66 uses a separate set of four settings and five seeds. Each setting contributes one summary per seed. The field `n_top` records the 250 retained sequences. The summary statistics use the 100 highest-reward sequences and 4,950 pairwise distances. These records support comparison of aggregate values across seeds. The individual rankings, pairwise distances and realised scoring budgets cannot be recovered from the summaries.

The scripts in [formal_fixed12](formal_fixed12/) belong to the separate
fixed-length campaign. The peptide selected for the PET trajectories came
from a fixed-12-mer panel. The search logs and normalisation rules below
`cargo_flow/` apply only to that directory. Keep the fixed-length outputs,
configurations and historical code separate when tracing the MD comparison.
