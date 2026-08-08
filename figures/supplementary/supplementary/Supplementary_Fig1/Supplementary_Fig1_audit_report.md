# Supplementary Fig. 1 audit report

Generated: 2026-07-29T22:02:52.603323+00:00

## Formal data decision

- Frozen atlas: `<ORIGINAL_PROJECT_ROOT>\sequence_surface_dataset_real5d_6surface.csv`.
- Builder: `<ORIGINAL_PROJECT_ROOT>\build_sequence_surface_dataset_real5d_6surface.py`.
- Raw records: 2,138,266.
- Frozen peptide-surface pairs: 2,077,353.
- Globally unique peptide sequences: 2,077,284.
- Cross-surface unique sequences: 52.
- Records removed by duplicate consolidation: 60,913.
- The current Figure 1 resolves the same atlas path and independently reports the same six surface counts.

## Cleaning implementation

- Surface identity is assigned from the verified source-file mapping; no raw surface column is used.
- Sequence normalization is whitespace stripping followed by uppercase conversion.
- The supported alphabet is `ACDEFGHIKLMNPQRSTVWY`, verified from the builder.
- The builder does not explicitly filter sequence length. All raw and final records are 12-mers, so the requested length assertion passes without inventing a filtering loss.
- Duplicate consolidation sorts Score ascending and retains the first normalized sequence within each surface, equivalent to retaining the minimum valid computational interaction score.

## Surface audit

| Surface | Raw | Final | Duplicate groups | Duplicate records removed | Length failures | Alphabet failures | Missing/non-finite scores |
|---|---:|---:|---:|---:|---:|---:|---:|
| PE | 715,508 | 715,508 | 0 | 0 | 0 | 0 | 0 |
| PP | 433,487 | 433,487 | 0 | 0 | 0 | 0 | 0 |
| PET | 441,978 | 381,065 | 47,144 | 60,913 | 0 | 0 | 0 |
| PVC | 208,608 | 208,608 | 0 | 0 | 0 | 0 | 0 |
| nylon | 142,614 | 142,614 | 0 | 0 | 0 | 0 | 0 |
| PMMA | 196,071 | 196,071 | 0 | 0 | 0 | 0 | 0 |

## Mandatory assertions

| Assertion | Result | Observed | Expected |
|---|---|---|---|
| PE final count | PASS | `715508` | `715508` |
| PP final count | PASS | `433487` | `433487` |
| PET final count | PASS | `381065` | `381065` |
| PVC final count | PASS | `208608` | `208608` |
| nylon final count | PASS | `142614` | `142614` |
| PMMA final count | PASS | `196071` | `196071` |
| total final count | PASS | `2077353` | `2077353` |
| all retained sequences have length 12 | PASS | `[12, 12]` | `[12, 12]` |
| all retained scores are finite | PASS | `True` | `True` |
| only six supported surfaces retained | PASS | `['NYLON', 'PE', 'PET', 'PMMA', 'PP', 'PVC']` | `['NYLON', 'PE', 'PET', 'PMMA', 'PP', 'PVC']` |
| no duplicate Sequence x surface pair remains | PASS | `0` | `0` |
| duplicate groups retain minimum valid score | PASS | `{'PE': {'same_sequence_index': True, 'all_retained_scores_equal_raw_valid_minimum': True, 'maximum_absolute_difference': 0.0}, 'PP': {'same_sequence_index': True, 'all_retained_scores_equal_raw_valid_minimum': True, 'maximum_absolute_difference': 0.0}, 'PET': {'same_sequence_index': True, 'all_retained_scores_equal_raw_valid_minimum': True, 'maximum_absolute_difference': 0.0}, 'PVC': {'same_sequence_index': True, 'all_retained_scores_equal_raw_valid_minimum': True, 'maximum_absolute_difference': 0.0}, 'NYLON': {'same_sequence_index': True, 'all_retained_scores_equal_raw_valid_minimum': True, 'maximum_absolute_difference': 0.0}, 'PMMA': {'same_sequence_index': True, 'all_retained_scores_equal_raw_valid_minimum': True, 'maximum_absolute_difference': 0.0}}` | `all surfaces true; maximum absolute difference <= 1e-12` |
| historical 2,077,284 is global unique peptide count | PASS | `2077284` | `2077284` |

## Duplicate-score verification

- PE: index match=True; minimum-score match=True; maximum absolute difference=0.0.
- PP: index match=True; minimum-score match=True; maximum absolute difference=0.0.
- PET: index match=True; minimum-score match=True; maximum absolute difference=0.0.
- PVC: index match=True; minimum-score match=True; maximum absolute difference=0.0.
- nylon: index match=True; minimum-score match=True; maximum absolute difference=0.0.
- PMMA: index match=True; minimum-score match=True; maximum absolute difference=0.0.

## Split audit

- The frozen atlas has no split column.
- No persisted sequence-disjoint split manifest was identified.
- Therefore `No exact-sequence split leakage` is displayed as `not auditable`, not as a pass.

## Interpretation boundary

- Interaction scores are computational interaction scores, not experimental affinities.
- Lower scores indicate more favourable predicted adsorption.
- PS is excluded from every audit table and panel.