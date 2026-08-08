# Supplementary Fig. 6 audit report

## Audited implementation

- Residue/motif-stream dimension: 96.
- Cached global sequence representation: 320.
- Motif queries: Q = 4.
- Query/key/value space: 96.
- Motif kernel: one residue.
- Attention normalization: separately for every peptide–surface pair and query over valid residue positions.
- Padding and special positions: excluded before softmax, multiplied by the valid mask and renormalized.
- N-terminal gate: not implemented.
- C-terminal gate: not implemented.
- Terminal width: not applicable.
- Global residual gate: implemented as a 160-dimensional vector.
- Score-tail gates: two scalar gates per observation.
- Score-tail outputs: additive normalized-score corrections, each weighted by 0.12 before calibration and conversion to the surface score scale.
- Observation-level uncertainty head: not implemented.

## Diagnostic sample and representative

The existing, completed explanation list contains 120 unique held-out sequences sampled as two observations per surface and observed-score decile. It was reused rather than reselected. The representative sequence `MWYTSFHAVHDG` ranked first under the recorded selection score. Its observed pair is PVC; the remaining five surface conditions are model evaluations. The maximum deviation of query-weight sums from one was below 8.0e-8.

## Evidence–sensitivity result

Sensitivity was the median absolute locally recomputed score change across 19 non-identity substitutions at a residue. Median sensitivity rose from 1.002 in the lowest evidence decile to 3.594 in the highest. The highest-decile within-sequence permutation control was 1.750. Surface-specific top-decile enrichment ranged from 1.479 (nylon) to 2.970 (PET). All reported intervals use 500 percentile bootstrap replicates with the exact sequence as the cluster.

## Gate and branch result

Because terminal gates are absent, no terminal-gate behavior or terminal contribution is inferred. The plotted global-residual gate mean is descriptive and unsigned. The favourable/low-score branch produced increasingly negative score corrections toward the strong-binding deciles, whereas the high-score branch became positive toward weaker-binding deciles. These are model-local prediction corrections, not experimental affinity changes.

## Hyperparameter evidence

Two protocol-matched completed configurations were found. Validation RMSE was 2.917171 for the single-residue default and 2.954388 for surface-gated spans 1/2/3/4 (difference +0.037217). Retained validation predictions were unavailable, so paired cluster intervals could not be reconstructed. The following sweeps remain missing: query number, query dimension, terminal gate form, terminal width and score-tail threshold. Terminal-width sensitivity is also structurally not applicable to the audited model.

## Quality checks

- Query weights sum to one over valid residues: pass.
- Padding/special-token weights: zero by audited implementation; all displayed sequences contain 12 valid residues.
- Shared colour scale in panel a: pass.
- Terminal gate values originate from a real forward pass: not applicable; component absent and shown as absent.
- Global gate is not presented as a terminal gate: pass.
- Gate magnitude is not presented as a signed contribution: pass.
- Score-tail branches are not labelled sequence termini: pass.
- Low-score tail is identified as stronger/favourable binding: pass.
- Representative selection is algorithmic and fully audited: pass.
- Bootstrap unit is the exact sequence cluster: pass.
- No incompatible predecessor ablation is mixed into panel e: pass.
- Every panel has corresponding CSV source data: pass.
