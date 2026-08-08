# Supplementary Fig. 8 model selection

The formal comparison contains the eight prediction files in the matched SC-MTP ablation suite. All files contain the same 311,603 sequence-disjoint test observations, identical observed scores and identical surface counts. The calibrated `predicted_score` column is used throughout.

`Global sequence–surface fusion` is the publication label for the matched `no_motif_branch` run; it is not duplicated as a second model. `Full SC-MTP` denotes the full multi-component, multi-span reference configuration. `Single-residue motif` is retained as a matched candidate because it may outperform that reference.

Excluded families are listed in `Supplementary_Fig8_incomparable_models.csv`. Descriptor-only sanity controls are incomplete (79,999 observations), while strict LOSO, anchor adaptation, expert/pretraining and generation models use different protocols.
