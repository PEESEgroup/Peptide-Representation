# Rapid PET peptide MD pilot

This package supports a beginner-friendly first validation:

- one PET surface,
- four selected peptides,
- three replicas per peptide,
- contact-stability analysis rather than binding free energy.

## Files

- `scripts/select_pet_md_pilot_peptides.py`: selects P1–P4.
- `scripts/make_md_pilot_project.py`: creates the folder layout.
- `scripts/build_peptide_pdbs.py`: builds simple peptide PDB files.
- `scripts/analyze_adsorption.py`: analyzes GROMACS mindist/contact XVG files.
- `scripts/merge_md_metrics.py`: merges all replicas.
- `CODEX_MD_PROMPT.md`: safe Codex instructions.

## Example selection command

```bash
python3 scripts/select_pet_md_pilot_peptides.py \
  --train42_root ../seq2surface_runs_transf_6suf_real5d_train42_cargo_flow_PET \
  --rescue_root ../seq2surface_runs_transf_6suf_real5d_train42_v2_diversity_rescue_PET \
  --target_surface PET \
  --scorer_cmd 'python3.8 ../train32_inference_wrapper_package/scripts/infer_train32_candidates.py --input {input} --output {output} --code_root ~/projects/peptides --train32_root ../seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp --embedding_cache ../debug_train32_inference/esm2_t6_cache.pt --device cuda' \
  --out_dir ../PET_MD_pilot_selection
```

## Folder setup

```bash
python3 scripts/make_md_pilot_project.py \
  --selected_csv ../PET_MD_pilot_selection/md_pilot_selected_4.csv \
  --out_root ../PET_MD_pilot \
  --replicas 3
```

## Peptide PDB files

```bash
python3 -m pip install --user PeptideBuilder biopython
python3 scripts/build_peptide_pdbs.py \
  --selected_csv ../PET_MD_pilot_selection/md_pilot_selected_4.csv \
  --out_dir ../PET_MD_pilot/peptide_pdbs
```

The PDB files are starting coordinates only. Let CHARMM-GUI/GROMACS add hydrogens
and generate the topology under the same CHARMM force-field family as the PET slab.

## Analysis

After each trajectory has `mindist.xvg` and `contacts.xvg`:

```bash
python3 scripts/analyze_adsorption.py \
  --mindist mindist.xvg \
  --contacts contacts.xvg \
  --peptide_id EXAMPLE_PEPTIDE \
  --sequence ACDE... \
  --replica rep1 \
  --out adsorption_metrics.csv
```

Merge all replicas:

```bash
python3 scripts/merge_md_metrics.py \
  --root ../PET_MD_pilot \
  --out_dir ../PET_MD_pilot/analysis
```


## Selection v2 fix

The v2 selector treats `train42_v2_diversity_rescued_panel.csv` as a
`diversity_rescued` panel even when the file retains an original `method` column.
It also reuses an existing common-score cache instead of rescoring tens of
thousands of sequences.

To recover an old failed run without rerunning Train32:

```bash
python3 scripts/recover_selection_from_cached_candidates.py \
  --cached_candidates ../PET_MD_pilot_selection/all_standardized_candidates.csv \
  --selector_script scripts/select_pet_md_pilot_peptides.py \
  --out_dir ../PET_MD_pilot_selection_fixed \
  --target_surface PET
```
