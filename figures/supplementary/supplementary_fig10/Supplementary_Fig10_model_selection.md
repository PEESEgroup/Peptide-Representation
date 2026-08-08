# Supplementary Fig. 10 model selection

The formal auxiliary-pretraining implementation is the hierarchical surface-family
adapter v2. It is selected because its post-filter data report exactly reconciles
501 positive peptide-material pairs, 492 unique peptides, 482 sequence clusters,
22 positive materials, 2,142 binary pairs and 1,641 stratified pseudo-negative
pairs, and because the downstream transfer code explicitly supports its exported
checkpoint format.

Formal inputs:

- Configuration: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\data\aux_adapter_v2_config.json`
- Positive manifest: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\data\positive_pairs_v2.csv`
- Binary pairs: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\data\aux_binary_pairs_v2.csv`
- Contrastive/ranking pairs: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\data\aux_contrastive_pairs_v2.csv`
- Frozen token cache: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\cache\esm2_t12_surface_adapter_v2.pt`
- Best single checkpoint: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\runs\multiseed_v2\selected\best_aux_adapter_v2.pt`
- Best complete auxiliary checkpoint used for held-out representation diagnostics: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\runs\multiseed_v2\seed_22\best_model.pt`
- Selected top-3 parameter average: `<ORIGINAL_PROJECT_ROOT>\surface_family_aux_adapter_v2\runs\multiseed_v2\selected\topk_averaged_aux_adapter_v2.pt`

Five completed seeds (11, 22, 33, 44 and 55) were found. The three exported
representations with the highest validation selection score were seeds 22, 11 and
44. Their 188 shared exported tensors were averaged. Auxiliary prediction heads and
surface-ID embeddings were intentionally omitted from the export, so this operation
is parameter averaging for downstream initialization, not prediction ensembling or
uncertainty estimation.

The earlier four-expert auxiliary package is retained only as a historical version
and is excluded from the formal figure.
