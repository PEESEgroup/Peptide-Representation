# Supplementary Figure 16 audit

## Formal inputs and set reconciliation

Formal matched-budget candidates were read from `figure4_cargo_advantage_20260726/data/equal_budget_candidates.csv`, the full candidate catalogue from `figure4_revision/data/candidate_profiles_wide.csv`, the verified generator registry from `figure4_revision/reports/generator_mapping.csv`, and the frozen atlas from `sequence_surface_dataset_real5d_6surface.csv`. Available valid, unique, complete-profile counts were 5,042 (affinity-only), 5,032 (response profile), 5,033 (calibrated response profile) and 5,095 (CARGO-Flow). The frozen comparison budget is therefore 5,032 per method; no method was topped up with replacement. The historical 5,042 value applies only to the affinity-only available set. The reconstructed predictor-training partition contains 1,454,098 unique sequences and the full atlas contains 2,077,284 unique sequences. All four verified runs used generation seed 42.

## Metric implementation audit

The frozen Figure 4 implementation defines nearest-training identity as aligned positional matches divided by the longer sequence length against a locked, surface-stratified 4,998-sequence training reference. This definition was reused for comparability; it is not normalized Levenshtein identity and is not an exhaustive nearest-neighbour search over the full training partition. The full training partition and full atlas were used for exhaustive exact-match checks, both of which returned zero matches for every method. A separate locked 5,000-sequence atlas reference supplies the secondary non-exact atlas diagnostic. Direct locked-reference recomputation matched the vectorized identity implementation for one fixed sequence from each generator.

Internal diversity uses normalized global Levenshtein distance. Full-set estimates use 1,000,000 uniformly sampled unordered pairs per method without replacement (seed 1616); shortlist estimates use every pair. Overlapping 3-mers are weighted so each sequence contributes total weight one. Entropy uses log base 2, effective repertoire size is 2^H, and the established `top_motif_dominance` implementation means the frequency of the single most common 3-mer. GRAVY uses the Kyte–Doolittle scale. Low complexity is maximum single-residue fraction >0.45. No verified sequence-clustering threshold was found, so cluster-derived metrics were omitted rather than invented.

## Main numerical findings

- Exact training and exact full-atlas match rates were 0 for every method. Median locked-reference identities were 0.286, 0.286, 0.294 and 0.286 for affinity-only, response profile, calibrated profile and CARGO-Flow, respectively.
- Full-set mean pairwise normalized distances were 0.891–0.892. Top-100 values were 0.876, 0.878, 0.877 and 0.803, respectively. Thus CARGO-Flow showed reduced shortlist diversity without a comparable full-set collapse.
- Full-set 3-mer entropies were 12.870–12.879 bits. The most-common 3-mer frequency was 0.0955% for CARGO-Flow versus 0.0320–0.0372% for comparators; near-maximal entropy argues against global 3-mer collapse but supports localized enrichment.
- GRAVY Wasserstein distances from training were 0.447–0.464. Generated mean hydrophobic fractions were approximately 0.398–0.400 versus 0.443 in training; the data do not support a global hydrophobicity increase.
- Cysteine and proline were absent from the frozen training partition but occurred at approximately 5% each in all generated libraries. The corresponding log2 fold changes depend on the fixed 10−6 pseudocount. Generated libraries were also depleted in W and H and enriched in V relative to training.

## Uncertainty and limitations

The 500 sequence-level Poisson bootstrap replicates describe candidate-set sampling variability only and not generation-seed or model-training variability. Entropy, dominance and Jensen–Shannon intervals use centred bootstrap deviations to account for plug-in bias. Only one verified generation seed exists, so multi-seed reproducibility was not claimed. The locked nearest-identity sample is an established diagnostic rather than exhaustive nearest-neighbour search; exhaustive exact-match results are reported separately.

## QA outcome

All programmatic assertions and export checks in `Supplementary_Fig16_QA.txt` passed. The final PDF, SVG and PNG were reproduced byte-for-byte across consecutive plotting runs. The SVG contains editable text and no embedded raster images. The 600-dpi PNG was visually inspected after iterative spacing revisions; the final non-white bounding box remains inside the canvas.
