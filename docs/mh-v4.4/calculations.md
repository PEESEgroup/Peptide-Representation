# Supplementary calculation conventions

## Input representation and parameter accounting

For repeated observations of one sequence on one polymer, retain the minimum finite score. If the sequence occurs on more than one polymer, keep every polymer record in the same split. Count distinct sequences before shuffling. Removing a polymer before forming these groups can change assignments.

The surface pathway concatenates the polymer embedding, family embedding, projected nominal descriptors and projected chemical indicators. Their widths sum to 24 + 12 + 32 + 24 = 92. The chemical projection takes six input flags. Expanding them to 24 features leaves the width of the polymer state at 96. The 27 peptide features comprise five residue-class fractions, a charge-density term, a length term and 20 individual frequencies. Class definitions are task specific. See [feature construction](../../models/scmtp_features.py).

The global vector averages valid residue states. Boundary states and padding do not enter the mean. A residual adapter adds the result of two learned linear transforms with layer normalisation, an intermediate rectifier and dropout. Count every distinct parameter tensor once. Cached sequence vectors are outputs and do not add trainable parameters.

In each pooling branch a polymer state supplies four query shifts of width 96. For query q and site i, form the dot product of the query and key divided by the square root of 96. Mask padding, apply softmax over residues and multiply the resulting weights by the sigmoid gate for that query. Divide by the gated sum plus 10⁻⁸. The values are the unprojected local vectors. The four summaries contribute 384 features before projection to 160.

The peptide projection receives the central pool and 96 explicit-feature channels. The gate on the cached representation receives 160 + 320 + 96 = 576 inputs. Peptide and polymer projections, their elementwise product and absolute difference, and the two tail pools contribute 4 × 192 + 2 × 160 = 1,088 channels. The optional expert correction receives 256 + 192 + 96 = 544 inputs. Check the [fitted architecture](../../models/train_descriptor_aware_scmtp.py) for the score head.

Auxiliary routing uses a dense distribution over one shared expert, three superfamily experts and nine family experts. For probabilities p, the effective number is exp(−Σ p log p), taking zero terms by continuity. Calculate it separately for each relevant distribution. The effective number of an averaged distribution generally differs from the mean effective number.

If a polymer has n rows and each row has weight n raised to minus η, its probability mass is proportional to n raised to 1 − η. Normalise over the polymers in the current fit. Batch counts are expectations. Training uses the actual partition counts.

## Score transformations and uncertainty

Given fixed query predictions p and observed scores y, define the signed residual r = p − y. The mean absolute error is the mean of |r|. RMSE is the square root of mean(r²). On a nonconstant observed vector, R² equals one minus mean(r²) divided by the population variance of y. A pooled statistic counts observations. A polymer macro-average gives each individual statistic equal weight.

For the scaled diagnostic, centre each vector separately and divide by its own population standard deviation. The squared error of the two unit-variance vectors averages to 2(1 − Pearson r). Scaled R² therefore equals 2 Pearson r − 1. Constant vectors have no such scale. This statistic is distinct from the squared correlation.

An oracle adds the mean of y − p on the entire query set. Its squared RMSE equals mean(r²) − mean(r)². A support-set correction adds the mean of y − p estimated from anchors alone. Evaluate the original, oracle and support corrections on the identical non-anchor query set. Positive affine slopes preserve ranks. The validation-scale limits differ between downstream fits. The [downstream guide](../../transfer/README.md) explains the stored-moment reconstruction.

For paired bootstrap comparisons, draw one weight per sequence and apply it to every matched observation and model using that sequence. A draw with all zero weights has no defined mean. Keep the sign convention fixed for both models. Resampling a fixed fitted model cannot estimate variation across training runs.

## Paired substitutions

For a single edit use the mutant score minus the parent score. Average repeated sites within a parent before pooling parents when the unit is a peptide. In a stratum of n eligible parents, its weight is n divided by the sum of counts over retained strata. Use the wild-type window when assigning motifs. In the nested site-level regression keep every observation of a given parent in the same fold. Select the penalty using the mean inner-fold RMSE. A dense penalty path is a separate sensitivity analysis.

For a terminal-minus-internal contrast within one parent, match the starting residue, replacement and polymer. The shared parent term cancels. Form A and B as the two polymer changes and report each component. The difference D = A − B cancels a constant added within either polymer. With positive scales a and b, the rescaled contrast has the sign of A − (b/a)B. Opposing nonzero signs are stable. For parallel nonzero changes, the breakpoint is A/B. At the breakpoint the contrast is zero. See [the functions](paired_checks.py) for numerical examples.

A predicted sign agrees only when the source and prediction have the same nonzero sign. Exclude exact source ties from this denominator and keep them in the error and correlation calculations. The decrease versus nondecrease classification counts an observed tie as a nondecrease. Report its denominator separately. For a sign reference compare with the more frequent observed sign. For a magnitude reference use the mean absolute observed change as the zero-change error.

## Historical search and library definitions

The search first samples a length and then conditional position logits up to that length. Its log probability is the log length probability plus the sum of the selected position log probabilities. The backward correction used in the historical objective is minus log Γ(L + 1). Reporting uses the negative standardised prediction. The preference margin subtracts the maximum competing utility. Balanced utility is the smaller of target utility and margin.

The historical profile term uses the mean competing normalised score minus the target score. Suppose each polymer receives a constant offset c. Before clipping, the target contribution shifts by minus c for the target and the profile contribution shifts by the mean competitor offset minus the target offset. With a fixed competitor set the weighted change to the linear utility is sequence independent. Exponentiation multiplies all rewards by the same factor. Normalising the weights cancels that factor if clipping is inactive and the additive floor can be neglected. Training trajectories can still differ. The current prospective implementation disables the historical source-scale offsets.

Selection counts depend on whether the input is the entire generated library, the equal-size benchmark before filtering, the eligible subset, the examples selected for display or the separate fixed-length simulation panel. Deduplicate before assigning sequence-level counts. For a hit require both stated thresholds and a zero physicochemical penalty. Divide by the stated benchmark count for a yield per thousand. A search budget counts actual complete profiles evaluated, including repeat calls. A retained library size cannot establish that budget.

For nearest reference identity, divide the number of identical residues at corresponding positions by the longer sequence length and maximise across references. Internal diversity uses the mean pairwise Levenshtein distance divided by the longer length for each pair. Online novelty uses the candidate length. Sequence-balanced triplet frequencies average the per-sequence frequencies of overlapping triplets, then Shannon entropy is computed on that average distribution.

## Contact summaries

For each frame, let d be the shortest distance from each peptide heavy atom to the fixed PET face. Atom contact fraction averages the indicator d ≤ cutoff over atoms, then frames. Occupancy counts frames in which at least one atom meets the cutoff. Occupancy after first contact has a different denominator. Keep full-trajectory and common-window statistics separate. Form the median across independent replicas after summarising each trajectory. Compute percentage-point differences before rounding.

A shared water count uses a geometric distance condition to both partners. Group counts depend on the number of accessible PET atoms. Neither calculation supplies a thermodynamic free energy.
