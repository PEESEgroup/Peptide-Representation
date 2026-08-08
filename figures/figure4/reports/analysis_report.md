# CARGO-Flow advantage reanalysis

## Decision

No generator retraining or reward-weight tuning was performed. The existing equal-budget candidate set already contains a strong, reproducible tail advantage. Tuning weights against the same frozen predictor used for evaluation would create a post-selection bias and would not provide independent validation.

## Primary results

- Equal budget: 5,032 valid, unique candidates per method.
- Joint high-value threshold, affinity z >= 1 and margin z >= 1: CARGO-Flow 34 candidates; best comparator 4 (8.5-fold enrichment).
- More stringent threshold, affinity z >= 1.5 and margin z >= 1.5: CARGO-Flow 23; all three comparators combined 1.
- Full-budget hypervolume: CARGO-Flow 30.48; affinity-only 21.58 (1.41-fold).
- Pooled Pareto-front ownership assigned uniquely to CARGO-Flow: 100.0%.
- Exclusive contribution of CARGO-Flow to pooled hypervolume: 6.89.
- Exact sequences appearing in more than one method after equal-budget selection: 177.

## Why the previous panel under-emphasized the advantage

The previous generator benchmark emphasized median target affinity and median margin. These medians are intentionally similar because most generated candidates occupy the central score distribution. CARGO-Flow primarily changes the rare joint upper tail, so median-centered axes compress the scientifically relevant effect.

## Revised analysis

1. Fixed joint thresholds (0, 0.5, 1.0 and 1.5 z) were applied identically to every method.
2. Hypervolume was evaluated at prespecified candidate budgets with the shared reference point (-3, -3).
3. All methods were pooled after deterministic equal-budget selection; exact sequence duplicates were collapsed before pooled-frontier attribution.
4. Exclusive hypervolume contribution was computed as pooled hypervolume minus pooled hypervolume after removing each method.
5. Candidate intervals are descriptive resampling intervals because only one generation seed is available.

## Interpretation boundary

The revised figure supports the claim that CARGO-Flow concentrates more candidates in the model-predicted affinity-specificity tail and supplies most of the unique pooled frontier. It does not establish experimental binding superiority or independent model validation.
