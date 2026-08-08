# Train43 — Train32 downstream transfer comparison for auxiliary motif adapters

## Purpose

Train43 performs a controlled downstream comparison of five models:

1. `train32_baseline`
2. `train32_legacy_v1`
3. `train32_full_v2`
4. `train32_tier_ab_v2`
5. `train32_random_capacity`

The goal is to determine whether the auxiliary material-binding pretraining improves the
Train32 peptide–polymer regressor, and whether any gain is attributable to learned material
knowledge rather than extra parameters.

## Core experimental controls

### Same Train32 starting point

In the standard known-surface experiment, all five variants load the same Train32
`k1_default` checkpoint.  The auxiliary branch contributes through a bounded residual whose
last layer is initialized to zero.  Therefore, all variants implement exactly the same Train32
prediction at epoch 0.

### Same downstream architecture for full v2, Tier A/B v2, and random capacity

`train32_full_v2`, `train32_tier_ab_v2`, and `train32_random_capacity` use the same hierarchical
adapter architecture and parameter count.  The random-capacity variant skips checkpoint
loading but follows the same freeze/unfreeze and learning-rate schedule.

### Safe transfer of v1 and v2 surface context

The auxiliary surface-ID embeddings are not copied into the six-polymer task.

- **Legacy v1:** a new projection maps the Train32 surface representation into the old v1
  surface-context space.  A learned mixture over the four pretrained family embeddings avoids
  assigning PE/PET/etc. to an invalid old family.
- **v2:** all downstream polymers are mapped to the pretrained `synthetic_polymer` family and
  `organic_synthetic` superfamily.  PE, PP, PET, PVC, NYLON, and PMMA remain distinct through
  their Surface Atlas v2 descriptor vectors and the Train32 descriptor-aware surface embedding.

### Freeze–unfreeze schedule

The default schedule follows the intended v2 transfer protocol:

1. epochs 1–5: freeze checkpoint-loaded adapter modules;
2. train the new Train32→adapter token bridge, downstream surface-context projection, and
   zero-initialized regression residual;
3. after epoch 5: unfreeze transferred modules at a low learning rate.

### Strict LOSO

Strict LOSO does **not** initialize the backbone from the all-surface Train32 checkpoint.  It uses
Train32 architecture with the Train25B initialization route and forces descriptor-only surface
conditioning.  Note that auxiliary pretraining is external pretraining: v2 contains PP and nylon
binding examples.  For a stronger claim of material-unseen transfer, retrain a surface-heldout
auxiliary checkpoint for the corresponding target material.

## Package structure

```text
train43_train32_aux_downstream_package/
  README_Train43_aux_downstream.md
  data/
    surface_atlas_v2.csv
  configs/
    checkpoints.env.example
  src/
    aux_transfer_branches.py
    train43_model.py
    train43_train32_aux_downstream.py
    inspect_train43_checkpoints.py
    find_train43_checkpoints.py
    summarize_train43_downstream.py
    plot_train43_downstream_nature.py
  scripts/
    run_train43_debug.sh
    run_train43_standard_grid.sh
    run_train43_loso_grid.sh
  validation/
    STATIC_VALIDATION.txt
```

## Required project files

Run from the peptide project code root containing at least:

```text
train_sequence_surface_baseline19_cached_ablation.py
train_sequence_surface_baseline30_sc_motif_tail_pooling.py
train_sequence_surface_baseline32_descriptor_aware_scmtp.py
train_sequence_surface_baseline33_loso_descriptor_scmtp.py
```

The original dataset and Train19/Train30 sequence cache must also be available.

## 1. Install package

```bash
cd ~/projects/peptides
python3.8 -m zipfile -e train43_train32_aux_downstream_package.zip .
```

The package can remain in its own folder; it does not need to overwrite the existing model files.

## 2. Locate checkpoints

```bash
cd ~/projects/peptides
python3.8 train43_train32_aux_downstream_package/src/find_train43_checkpoints.py \
  --root ~/projects/peptides
```

Copy and edit the environment file:

```bash
cp train43_train32_aux_downstream_package/configs/checkpoints.env.example \
   train43_train32_aux_downstream_package/configs/checkpoints.env
nano train43_train32_aux_downstream_package/configs/checkpoints.env
```

Required paths:

```text
TRAIN32_ROOT
LEGACY_V1_CHECKPOINT
FULL_V2_CHECKPOINT
TIER_AB_V2_CHECKPOINT
SURFACE_ATLAS_V2
```

For v2 top-k averaged checkpoints, preserve their source checkpoints when possible so the loader
can inherit metadata.  If source paths have moved, use `best_aux_adapter_v2.pt` or a single exported
`surface_family_motif_adapter_v2_for_downstream.pt` with metadata.

## 3. Checkpoint audit

```bash
cd ~/projects/peptides
source train43_train32_aux_downstream_package/configs/checkpoints.env

PYTHONPATH=./train43_train32_aux_downstream_package/src:$PYTHONPATH \
python3.8 train43_train32_aux_downstream_package/src/inspect_train43_checkpoints.py \
  --legacy_v1_checkpoint "$LEGACY_V1_CHECKPOINT" \
  --full_v2_checkpoint "$FULL_V2_CHECKPOINT" \
  --tier_ab_v2_checkpoint "$TIER_AB_V2_CHECKPOINT" \
  --surface_atlas_v2 "$SURFACE_ATLAS_V2" \
  --out ./train43_checkpoint_audit.json
```

Verify that each pretrained adapter loads a substantial number of tensors.  The exact count can
vary with checkpoint export format; zero loaded tensors is an error.

## 4. Debug run

```bash
cd ~/projects/peptides
CODE_ROOT=~/projects/peptides \
CHECKPOINT_ENV=./train43_train32_aux_downstream_package/configs/checkpoints.env \
VARIANT=train32_full_v2 \
bash train43_train32_aux_downstream_package/scripts/run_train43_debug.sh
```

This uses three training batches and one epoch to validate imports, data loading, checkpoint
transfer, forward/backward, evaluation, and file writing.  It is not a scientific result.

## 5. Standard known-surface grid

One seed first:

```bash
cd ~/projects/peptides
mkdir -p logs

CODE_ROOT=~/projects/peptides \
CHECKPOINT_ENV=./train43_train32_aux_downstream_package/configs/checkpoints.env \
OUT_ROOT=./seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream \
SEEDS="42" \
EPOCHS=40 \
MAX_EPOCHS_PER_RUN=10 \
FREEZE_EPOCHS=5 \
nohup bash train43_train32_aux_downstream_package/scripts/run_train43_standard_grid.sh \
  > logs/train43_standard_grid.out 2>&1 &
```

Monitor:

```bash
tail -f logs/train43_standard_grid.out
```

The automation repeatedly resumes each run until the final metric file exists.  To run three seeds:

```bash
SEEDS="42 43 44" ... bash train43_train32_aux_downstream_package/scripts/run_train43_standard_grid.sh
```

## 6. Strict LOSO grid

A complete 5 variants × 6 surfaces grid is expensive.  Start with one seed and the most informative
four variants:

```bash
cd ~/projects/peptides
mkdir -p logs

CODE_ROOT=~/projects/peptides \
CHECKPOINT_ENV=./train43_train32_aux_downstream_package/configs/checkpoints.env \
OUT_ROOT=./seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream \
VARIANTS="train32_baseline train32_full_v2 train32_tier_ab_v2 train32_random_capacity" \
SURFACES="PE PP PET PVC NYLON PMMA" \
SEEDS="42" \
EPOCHS=60 \
MAX_EPOCHS_PER_RUN=10 \
FREEZE_EPOCHS=5 \
nohup bash train43_train32_aux_downstream_package/scripts/run_train43_loso_grid.sh \
  > logs/train43_loso_grid.out 2>&1 &
```

Then add legacy v1 and additional seeds if v2 shows a credible effect.

## 7. Manual single run

```bash
cd ~/projects/peptides
source train43_train32_aux_downstream_package/configs/checkpoints.env
export PYTHONPATH=~/projects/peptides:~/projects/peptides/train43_train32_aux_downstream_package/src:$PYTHONPATH

python3.8 train43_train32_aux_downstream_package/src/train43_train32_aux_downstream.py \
  --mode standard \
  --variant train32_full_v2 \
  --seed 42 \
  --out_root ./seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream \
  --train32_root "$TRAIN32_ROOT" \
  --legacy_v1_checkpoint "$LEGACY_V1_CHECKPOINT" \
  --full_v2_checkpoint "$FULL_V2_CHECKPOINT" \
  --tier_ab_v2_checkpoint "$TIER_AB_V2_CHECKPOINT" \
  --surface_atlas_v2 "$SURFACE_ATLAS_V2" \
  --epochs 40 \
  --max_epochs_per_run 10 \
  --freeze_epochs 5
```

Rerun the same command to resume.

## Outputs

Per standard run:

```text
<OUT_ROOT>/<variant>/seed_<seed>/standard/
  aux_transfer_report.json
  train43_config.json
  train43_history.csv
  best_train43_model.pt
  last_train43_model.pt
  best_train43_model_calibrated.pt
  full_test_overall_metrics_calibrated.csv
  full_test_surface_metrics_calibrated.csv
  full_test_score_bin_diagnostics_calibrated.csv
  full_test_predictions_calibrated.csv
  train43_standard_aggregate.csv
```

Per LOSO run:

```text
<OUT_ROOT>/<variant>/seed_<seed>/LOSO_<surface>/
  heldout_test_metrics_calibrated.csv
  seen_test_metrics_calibrated.csv
  predicted_scores_LOSO_<surface>.csv
  best_train43_model_calibrated.pt
```

Automatic summaries:

```text
<OUT_ROOT>/summary/
  train43_standard_by_run.csv
  train43_standard_summary.csv
  train43_standard_surface_summary.csv
  train43_loso_by_surface_run.csv
  train43_loso_by_seed.csv
  train43_loso_summary.csv
  train43_compact_comparison.csv
```

Figures are written to `<OUT_ROOT>/figures/` as PDF, SVG, and PNG.

## Primary evaluation hierarchy

### Known-surface preservation

The first requirement is that auxiliary transfer does not materially degrade the strong Train32
known-surface model.  Compare:

```text
Overall R² / RMSE
Macro surface R²
Worst-surface R²
Tail RMSE
PVC, PET, and NYLON surface metrics
```

A useful decision rule is:

```text
known-surface ΔR² versus baseline >= -0.002
```

before claiming transfer benefits.

### Knowledge transfer beyond capacity

The central contrast is:

```text
full v2  versus random capacity
```

A full-v2 gain that is not reproduced by random capacity supports learned auxiliary knowledge rather
than added parameter count.

### Evidence quality

Compare:

```text
full v2 versus Tier A/B-only v2
```

Interpretation:

- both improve: robust material prior;
- full v2 > Tier A/B: lower-confidence additions may add useful coverage, but require cautious claims;
- Tier A/B > full v2: patent/Tier D rows likely introduce noise;
- neither beats random capacity: current gains are architectural rather than pretraining-specific.

### Legacy versus hierarchical representation

Compare:

```text
legacy v1 versus full v2
```

The expected v2 advantage should appear most clearly in weak-surface or LOSO metrics, because v2 adds
synthetic-polymer data, descriptors, superfamily hierarchy, and more material families.

### Strict LOSO

Prioritize:

```text
Mean held-out R²
Worst held-out R²
Mean held-out RMSE
Mean absolute residual
Seen-surface R²
```

A scientifically strong result is improved held-out performance without a meaningful decline in
seen-surface accuracy.

## Recommended statistical protocol

1. Run at least three downstream seeds for the final comparison.
2. Report mean ± standard deviation.
3. Use paired comparisons by seed and, for LOSO, by `(seed, heldout_surface)`.
4. Prefer bootstrap confidence intervals or a paired permutation test over unpaired tests.
5. Do not select the best variant using test or held-out metrics; use the predeclared comparison and
   validation-selected checkpoint from each run.

## Important interpretation caveats

- Auxiliary binary labels are heterogeneous and include pseudo-negatives; downstream transfer is the
  decisive test.
- Full v2 contains auxiliary data for PP and nylon.  This is valid external pretraining, but it is not
  a material-identity-unseen auxiliary test for those LOSO folds.
- Surface Atlas v2 descriptors are proxies.  Improvements should be revisited as measured surface
  descriptors become available.
- If full v2 and random capacity perform similarly, do not claim a pretraining effect.
