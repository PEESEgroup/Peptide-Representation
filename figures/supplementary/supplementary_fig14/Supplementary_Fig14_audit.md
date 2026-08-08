# Supplementary Fig. 14 audit

## Evaluation design

- Evaluation panel: **64 external sequence-disjoint peptides** evaluated on PE, PP and PET.
- Grammar fitting panel: **120 peptides**.
- Exact-sequence overlap: **0**.
- Decisions per displayed method: **192**.
- Historical rule selections were exactly reproduced from the saved grammar pipelines.
- The implementation selected the maximum predicted raw Δy. Because lower raw scores are more favourable, this historical direction favoured predicted score increases. Figure 14 preserves those selections and corrects their interpretation; it does not reselect edits after observing outcomes.

## Direction audit

Positive historical raw changes mean weaker predicted interaction. All formal Figure 14 quantities are direction-harmonized so that positive values indicate improvement.

Historical summaries:

```
                                 median_delta_y  fraction_delta_y_positive  historical_margin_rate
method_code method                                                                                
R0          Random matched             2.648931                   0.708333                0.562500
R1          Universal edit             4.727498                   0.812500                0.557292
R2          Surface-conditioned        4.727498                   0.812500                0.557292
R3          Conditional grammar        5.415975                   0.822917                0.541667
```

Direction-corrected summaries:

```
                                      median_delta_affinity  beneficial_rate  median_delta_margin  margin_rate  joint_rate
method_code method                                                                                                        
R0          Matched random                        -0.229589         0.270833            -0.000782     0.500000    0.229167
R1          Universal edit                        -0.429222         0.187500             0.064109     0.562500    0.187500
R2          Surface-conditioned edit              -0.429222         0.187500             0.064109     0.562500    0.187500
R3          Conditional grammar                   -0.510574         0.177083             0.086145     0.557292    0.177083
```

## Normalization and margin

Surface-specific means and standard deviations were read from the frozen predictor checkpoint's training-derived `surface_target_stats`. The primary off-target set is the other two surfaces among PE, PP and PET. A six-surface diagnostic margin could not be reconstructed for the matched 64-peptide panel and was not imputed.

## Matched-random controls

The archived random control was not strict: it matched source residue and region but could change position and did not explicitly exclude the rule-selected replacement. It is excluded from the formal comparison. New controls match peptide, target surface, position, source residue and region, exclude the selected replacement and sample from the remaining 18 canonical alternatives. The displayed baseline is the locked seed-42 draw matched to the conditional-grammar edit. Paired rule advantages use rule-specific strict controls. Random-control sensitivity includes 100 complete matched draws and is kept separate from sequence-bootstrap uncertainty.

## Bootstrap

Five hundred paired bootstrap replicates resample the 64 unique peptides. All surfaces, methods and controls remain linked within a sampled peptide. Intervals represent peptide-sampling uncertainty, not model-seed uncertainty.

## Edit concentration

```
                     method  replacement_entropy_bits  unique_replacements  duplicate_selected_edit_fraction  tie_frequency
0       Conditional grammar                  1.892256                    6                               0.0       0.197917
1  Surface-conditioned edit                  0.696212                    2                               0.0       0.734375
2            Universal edit                  0.696212                    2                               0.0       0.734375
```

## Quality control

26 of 26 automated checks passed. The result is an internal frozen-model audit, not experimental or causal validation.
