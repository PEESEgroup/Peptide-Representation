# Downstream target withholding and anchor calibration

The v5 analysis reuses a sequence encoder that was exposed to all six polymers. Each fold withholds one target during downstream fitting. The five primary targets are PE, PP, PET, PVC and NYLON. Their downstream training sets retain PMMA labels. The PMMA-target fold excludes PMMA labels during downstream fitting and retains the same encoder exposure. Omitting this target from a macro average changes only the evaluation scope. Scores remain in the respective source units.

## Evaluate archived outputs

Run from the repository root with NumPy and pandas installed. For Tables S17b,c and S50, use the extracted data package. Here and below `DATA` denotes its root. Choose a new or empty output directory.

```sh
python transfer/evaluate_downstream.py --tables DATA/Supporting/Prediction_Calibration --output runs/anchors
```

This route reads the six existing fold diagnostics in `S17a.csv` and reconstructs the anchor comparisons from `Train35A_draw_logs.csv`. It validates the zero-anchor rows against S17a. Independent calculation of the underlying S17a diagnostics requires the original labels and predictions.

To calculate S17a directly from the original prediction exports, supply both upstream archives.

```sh
python transfer/evaluate_downstream.py --folds path/to/Train34B --anchors path/to/Train35A --output results/downstream
```

For each target `S`, provide the following files.

- `Train34B/LOSO_S/predicted_scores_LOSO_S.csv` with one row per unique `Sequence`, a `surface` column, the source label `Score` and the frozen `predicted_score`.
- `Train35A/LOSO_S/predicted_score/train35A_results.csv` with `surface,base_pred_col,K,repeat,strategy,method,chosen_candidate,N_anchor_seq,N_excluded_seq,hamming_exclude,anchor_score_mean,anchor_score_std,N_query,RMSE,R2,Mean_Residual,anchor_bias_value`. Include a zero-anchor reference and the `anchor_bias` and `hybrid_cv` rows for `prediction_quantile`, K = 8, 16, 32, 64 and 128 and repeats 0 through 9. The script checks the zero-anchor diagnostics against Train34B and pairs draw summaries by target, K and repeat. Only anchor sequences are excluded from the queries.

## Outputs and interpretation

- `S17a.csv` reports full-fold diagnostics. Raw R² uses the original scale. Scaled R² standardises the predicted and observed vectors separately. The constant reference uses the query mean. The oracle adds the mean observed minus predicted score across all queries. Both diagnostics require all query labels.
- `S17c.csv` averages each metric equally across targets in each scope. Query counts are sums.
- `anchor_draws.csv` and `anchor_by_target.csv` compare uncorrected, oracle, anchor-only and cross-validation-selected errors on the same query sets. For the offset-only method, let b be the added anchor bias and m the mean of prediction + b − label. The oracle RMSE is sqrt(RMSE² − m²). The uncorrected RMSE is sqrt(oracle RMSE² + (m − b)²). These identities recover matched diagnostics from archived moments. The logs do not independently verify individual anchor identities or reproduce the calibration fits.
- `S50_primary.csv` and `S50_all.csv` average over draws within target, then equally across targets. K = 0 represents the frozen predictor. `beyond_offset` counts draws in which cross-validation chose a candidate other than the offset. Variation across draws describes anchor sampling conditional on a fixed model.

## Legacy and separate experiments

The historical scripts implement other runs. `train_strict_loso_scmtp.py` covers Train33, `run_strict_anchor_fewshot.py` covers Train34C variants and `run_formal_kshot_bias_loso.py` evaluates separate K-shot experiments including Train36 variants. The optional expert extension is under `expert_models/`. These scripts do not generate the Train34B and Train35A archives used above.
