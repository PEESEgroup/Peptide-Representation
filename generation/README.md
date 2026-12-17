# Generation workflows

[Train42 and audit commands](cargo_flow/README_Train42_CARGO_Flow.md) cover the
exploratory 8–18 residue searches and the matched test and search comparisons
in Methods S6 and Tables S62–S63. The search wrapper uses the public ESM-2 t6/8M
representation. Its predictions require their own test assessment. The archived
runs and the corrected zero-offset implementation are documented separately.

The scripts in [formal_fixed12](formal_fixed12/) belong to the separate
fixed-length campaign. The peptide selected for the PET trajectories came
from a fixed-12-mer panel. The search logs and normalisation rules below
`cargo_flow/` apply only to that directory. Keep the fixed-length outputs,
configurations and historical code separate when tracing the MD comparison.
