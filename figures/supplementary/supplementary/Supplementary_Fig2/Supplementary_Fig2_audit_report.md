# Supplementary Fig. 2 audit report

Generated: 2026-08-01T01:02:19.470496+00:00

## Figure contract

- Core conclusion: the six raw training-label landscapes differ, while within-surface redundancy and minimum-score retention are independently auditable from valid pre-dedup records.
- Evidence chain: full distributions (a), complete ECDFs (b), record/sequence counts (c), and multiplicity plus retention shift (d).
- Archetype: quantitative grid.

## Formal inputs and score definition

- Final atlas: `<ORIGINAL_PROJECT_ROOT>\sequence_surface_dataset_real5d_6surface.csv`.
- Pre-dedup sources: `<ORIGINAL_PROJECT_ROOT>\data2` (six verified surface-specific files).
- Builder: `<ORIGINAL_PROJECT_ROOT>\build_sequence_surface_dataset_real5d_6surface.py`.
- `Score` is selected from the verified builder and final-atlas schema; it is a computational interaction score, not a prediction file or experimental affinity.
- Lower scores indicate more favourable predicted adsorption.

## Score summary

```csv
surface,n,minimum,q01,q05,q10,q25,median,q75,q90,q95,q99,maximum,mean,standard_deviation,iqr,unique_score_values
PE,715508,-59.6183197397,-48.493302461,-41.1254203485,-38.387745134,-32.6952336663,-24.5843373593,-17.166534419,-11.880372181,-9.13084567515,-4.20302078026,16.8754617766,-24.9725941075,10.1810963281,15.5286992474,715508
PP,433487,-52.3294758367,-44.0715440738,-37.9185539882,-34.0191379327,-26.8390891334,-18.0324907148,-11.4588605488,-7.189895557,-4.9342870813,-0.885928267467,9.59597643998,-19.4325391446,10.2429056912,15.3802285846,433487
PET,381065,-63.79,-54.27,-50.35,-47.55,-39.86,-26.69,-16.22,-9.49,-6.29,-1.04,11.16,-27.7145165785,14.1083394474,23.64,6886
PVC,208608,-66.2530081707,-56.1970893345,-50.7412163899,-46.681606705,-38.6109192646,-31.1783636891,-24.2206695384,-18.8746736341,-15.7635738491,-9.05985515421,5.06231788699,-31.7990899667,10.5765846937,14.3902497261,208608
nylon,142614,-74.3317336375,-66.2034567526,-57.2427671436,-53.3556490478,-45.3528877976,-36.0928314355,-28.4015180401,-22.2921613321,-19.0436435489,-13.3522772942,1.84891164336,-37.0550756775,11.8283027087,16.9513697575,142614
PMMA,196071,-54.684954022,-43.1314211671,-35.5309114389,-31.1964448802,-23.4852020945,-14.9655591136,-7.54966591804,-2.54258990109,-0.125581415265,7.36512927558,163.105020995,-15.8772709922,11.3244117241,15.9355361765,196071
```

## Sequence and duplicate counts

```csv
surface,valid_pre_dedup_records,unique_valid_sequences,unique_sequence_surface_groups,final_retained_pairs,records_removed_by_deduplication,duplication_rate,retention_fraction
PE,715508,715508,715508,715508,0,0.0,1.0
PP,433487,433487,433487,433487,0,0.0,1.0
PET,441978,381065,381065,381065,60913,0.137819076968,0.862180923032
PVC,208608,208608,208608,208608,0,0.0,1.0
nylon,142614,142614,142614,142614,0,0.0,1.0
PMMA,196071,196071,196071,196071,0,0.0,1.0
```

- Global final peptide-surface pairs: 2,077,353.
- Global unique peptide sequences: 2,077,284.
- Sequences present on more than one surface: 52.
- Excess surface occurrences beyond one per global sequence: 69.
- Historical 2,077,284 interpretation: verified.

## Duplicate diagnostics

- PE: duplicated groups=0; maximum multiplicity=1; median duplicated-group multiplicity=None; median delta-retain=None; q95 delta-retain=None; groups with different scores=0; exact repeated rows beyond first=0.
- PP: duplicated groups=0; maximum multiplicity=1; median duplicated-group multiplicity=None; median delta-retain=None; q95 delta-retain=None; groups with different scores=0; exact repeated rows beyond first=0.
- PET: duplicated groups=47,144; maximum multiplicity=55; median duplicated-group multiplicity=2.0; median delta-retain=0.010000000000001563; q95 delta-retain=0.8399999999999963; groups with different scores=32,891; exact repeated rows beyond first=23,136.
- PVC: duplicated groups=0; maximum multiplicity=1; median duplicated-group multiplicity=None; median delta-retain=None; q95 delta-retain=None; groups with different scores=0; exact repeated rows beyond first=0.
- nylon: duplicated groups=0; maximum multiplicity=1; median duplicated-group multiplicity=None; median delta-retain=None; q95 delta-retain=None; groups with different scores=0; exact repeated rows beyond first=0.
- PMMA: duplicated groups=0; maximum multiplicity=1; median duplicated-group multiplicity=None; median delta-retain=None; q95 delta-retain=None; groups with different scores=0; exact repeated rows beyond first=0.

## Mandatory assertions

| Assertion | Result | Observed | Expected |
|---|---|---|---|
| final PE count | PASS | `715508` | `715508` |
| final PP count | PASS | `433487` | `433487` |
| final PET count | PASS | `381065` | `381065` |
| final PVC count | PASS | `208608` | `208608` |
| final nylon count | PASS | `142614` | `142614` |
| final PMMA count | PASS | `196071` | `196071` |
| total final count | PASS | `2077353` | `2077353` |
| histogram counts reconcile | PASS | `{'PE': 715508, 'PET': 381065, 'PMMA': 196071, 'PP': 433487, 'PVC': 208608, 'nylon': 142614}` | `{'PE': 715508, 'PP': 433487, 'PET': 381065, 'PVC': 208608, 'NYLON': 142614, 'PMMA': 196071}` |
| ECDF begins at or above zero and ends exactly at one | PASS | `{'first': {'PE': 1.39760841248e-06, 'PET': 2.62422421372e-06, 'PMMA': 5.10019329733e-06, 'PP': 2.30687425459e-06, 'PVC': 4.79368001227e-06, 'nylon': 7.0119343122e-06}, 'last': {'PE': 1.0, 'PET': 1.0, 'PMMA': 1.0, 'PP': 1.0, 'PVC': 1.0, 'nylon': 1.0}}` | `all first values >= 0; all last values = 1` |
| ECDF counts reconcile | PASS | `{'PE': 715508, 'PET': 381065, 'PMMA': 196071, 'PP': 433487, 'PVC': 208608, 'nylon': 142614}` | `{'PE': 715508, 'PP': 433487, 'PET': 381065, 'PVC': 208608, 'NYLON': 142614, 'PMMA': 196071}` |
| no final duplicate pair | PASS | `0` | `0` |
| multiplicity-weighted records reconcile | PASS | `{'PE': 715508, 'PP': 433487, 'PET': 441978, 'PVC': 208608, 'NYLON': 142614, 'PMMA': 196071}` | `{'PE': 715508, 'PP': 433487, 'PET': 441978, 'PVC': 208608, 'nylon': 142614, 'PMMA': 196071}` |
| multiplicity groups reconcile | PASS | `{'PE': 715508, 'PET': 381065, 'PMMA': 196071, 'PP': 433487, 'PVC': 208608, 'nylon': 142614}` | `{'PE': 715508, 'PP': 433487, 'PET': 381065, 'PVC': 208608, 'nylon': 142614, 'PMMA': 196071}` |
| retained duplicate score equals group minimum | PASS | `0.0` | `<=1e-12` |
| delta_retain non-negative | PASS | `0.0` | `>=-1e-12` |
| Panel c source values complete | PASS | `[{'surface': 'PE', 'valid_pre_dedup_records': 715508, 'unique_valid_sequences': 715508, 'final_retained_pairs': 715508}, {'surface': 'PP', 'valid_pre_dedup_records': 433487, 'unique_valid_sequences': 433487, 'final_retained_pairs': 433487}, {'surface': 'PET', 'valid_pre_dedup_records': 441978, 'unique_valid_sequences': 381065, 'final_retained_pairs': 381065}, {'surface': 'PVC', 'valid_pre_dedup_records': 208608, 'unique_valid_sequences': 208608, 'final_retained_pairs': 208608}, {'surface': 'nylon', 'valid_pre_dedup_records': 142614, 'unique_valid_sequences': 142614, 'final_retained_pairs': 142614}, {'surface': 'PMMA', 'valid_pre_dedup_records': 196071, 'unique_valid_sequences': 196071, 'final_retained_pairs': 196071}]` | `six complete surface rows` |
| Panel d reconstructable | PASS | `{'PET': {'count': 47144, 'median': 0.01}}` | `{'PET': {'count': 47144, 'median': 0.010000000000001563}}` |

## Export and reproducibility validation

```json
{
  "all_17_assertions_passed": true,
  "all_source_data_reloaded": true,
  "figure_source_surface_order": true,
  "svg_has_editable_text": true,
  "pdf_single_page": true,
  "pdf_image_xobjects": [],
  "pdf_is_vector_only": true,
  "png_pixels": [
    4251,
    4370
  ],
  "png_dpi": [
    599.9988,
    599.9988
  ],
  "png_is_600dpi": true,
  "all_passed": true
}
```

## Provenance boundary

- No predicted-score, test-prediction, generated-candidate or counterfactual file was used.
- PS is excluded.
- No project input was modified.