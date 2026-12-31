# Train42 variable-length search and retrospective checks

These commands use paths relative to the repository root. The read-only
analyses require NumPy and pandas. Supply the frozen inputs for each analysis
separately. The sample seed file and toy scorer only demonstrate the interface.
The commands do not download data or weights.

The companion package contains selected predictions, settings, summaries and scoring-order records. For the archive route see [supporting-data checks](../../validation/README.md). The commands below use the original, more detailed input exports. The historical `cargo_flow` identifier corresponds to ARGO-Flow in the manuscript.

## Matched predictions on the pooled test partition (Table S59)

Use the complete primary test CSV with one row per `Sequence,surface` and columns
`Score,predicted_score,predicted_score_norm`. Include both
`predicted_score_uncalibrated,predicted_score_norm_uncalibrated` for the
pre-affine comparison. Surface names are PE, PP, PET, PVC, NYLON and PMMA.

```bash
audit=generation/cargo_flow/scripts/audit_search.py
python "$audit" select --test test.csv --out keys.csv
# Obtain frozen search predictions for only the Sequence,surface keys.
python "$audit" metrics --test test.csv --scores t6.csv --stats stats.json --out metrics.csv
```

Selection takes the first 1,024 keys per polymer by the hexadecimal SHA-256
digest of `20261217|surface|Sequence` in UTF-8. Only key fields and their
digests are exported. Use only sequence and polymer for scoring. The archived
search procedure used the frozen downstream head with the mean residue
embedding of public ESM-2 t6/8M and no external affine transformation.
Supply one dimensionless `z_pred` (or archived `generation_z`) per selected key.
For example, a training statistics JSON maps each surface to an object such
as `{"mean": 0.0, "std": 1.0}` using the actual checkpoint statistics.
The JSON may also wrap the mapping under `surface_stats` or `surface_target_stats`.

The audit reconstructs source scores as `mean + std * z_pred` without fitting
to test labels. It reports source-scale RMSE, MAE, R² and Spearman correlation
plus normalised errors by polymer and in balanced pools with and without PMMA.
This compares complete inference procedures. It cannot isolate the encoder effect.

## Logged search effort and offset replay (Tables S61 and S62)

```bash
python "$audit" budget --runs archive --test test.csv --reference references.csv \
  --verify-t6 --out search_audit
```

The archive has subdirectories `train32_target_only`, `response_profile`,
`cargo_flow` and, for the historical comparison, `calibrated_response_profile`.
Use all four archived directories for Tables S61 and S62. Each contains
`train42_config.json`, `train42_training_history.csv`,
`train42_final_samples.csv`, and `_scoring_tmp/{stage}_{method}_scored.csv`,
where stages are `round000` onward and `final`. The optional `--verify-t6` checks
model name, tensor count and transform flags in adjacent `*_scored.report.json`
files. These fields alone cannot establish the checkpoint identity. Supply
the original novelty reference library (the seed CSV when no separate library
was specified). Its length bound is checked. The caller must verify provenance.

* `clipping.csv` records each optimisation round with logged and zero offsets.
  For the archive method the novelty and diversity additions lie between zero
  and `1.2 * 18 / length` because reference and archive lengths are at most 18.
  Zero possible exponent clips certifies no clipping. A positive bound requires
  the actual distances to decide which calls clipped.
* `final_replay.csv` verifies the archived final utilities and rewards using
  logged distances. It compares the normalised reward mass on each fixed set
  by total variation distance. This replay cannot estimate training variability.
* `effort.csv` and `prefixes.csv` charge one call per complete six-polymer
  profile in an optimisation round, including repeated calls across rounds.
  Final draws and later rescoring are excluded. The smallest logged budget
  sets the prefix length for every run. Within a round the tie-breaker is
  SHA-256 of `20261217|Sequence`. Deduplication follows truncation.
* `reporting_scales.csv` gives the primary test output means and sample SDs
  from `predicted_score_norm`. Reporting uses the negative standardised search
  score for each polymer. Hits require PET utility and the margin over the
  strongest competitor each ≥ 1, with zero composition penalty. Suffixes 5 and
  4 include and omit PMMA as a competitor, respectively. Domain counts require
  12 residues without Cys or Pro.

The historical shifted profile and CARGO-Flow added source-scale residuals to
normalised predictions. Without clipping, adding a constant per polymer changes
the linear utility by a constant. The resulting common exponential factor
cancels under normalisation when the additive reward floor is negligible.
Finite policy fits may still differ. The shifted profile is retained only as an
archived control. Use the logged scores for the historical comparison.

## Corrected prospective implementation

The launcher requires Bash, PyTorch, NumPy, pandas, a seed CSV with a
`Sequence` column and a trusted external scorer. The scorer receives a
`Sequence,surface` CSV and must return exactly one finite, unshifted
`z_pred` per key with an identical `predicted_score` column. The launcher
uses a new output directory. Replace the example command with the actual
scorer and supply its checkpoint and encoder separately.

```bash
SEED_CSV=seeds.csv OUT_ROOT=prospective \
SCORER_CMD='python models/infer_scmtp_candidates.py --input {input} --output {output} --checkpoint best_train32_model_calibrated.pt --strict_sequences --prediction_transform identity --device cpu' \
bash generation/cargo_flow/scripts/run_train42_cargo_flow_ablation.sh
```

The example runs a new policy fit when invoked. Command arguments use POSIX
quoting and literal paths. Shell expansions and pipelines are disabled.
Source offsets and the shifted arm are disabled for new fits. Legacy
`*_cal` and `*_calibrated` columns now carry unshifted scores. The residual
builder is retained for historical bookkeeping only.

Defaults use seed 42, 50 rounds, 128 policy draws per round, 50 updates per
round and 5,000 final draws plus the archive. The first round also includes
seeds and an initial policy draw batch. The archive method proposes 128
additional random edits per round, starting from seeds. The profile reward
uses the mean off-target score. Threshold reporting uses the strongest
competitor. The archive method bundles novelty, diversity and edits, so a
matched prefix measures their joint performance within a fit. Variable-length
results describe scorer-dependent search behaviour outside the training
domain. The separate fixed-12-mer campaign used for MD selection has its own
configuration and provenance.
