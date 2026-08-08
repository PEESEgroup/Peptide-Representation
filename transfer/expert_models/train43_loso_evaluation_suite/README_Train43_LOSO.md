# Train43 strict LOSO evaluation suite

This package runs, monitors, summarizes, and plots strict leave-one-surface-out (LOSO)
experiments for the existing `train43_train32_aux_downstream_package`.

## Scientific protocols

- `core_unseen`: baseline/full-v2/Tier-A/B/random-capacity on PE, PET, PVC, PMMA.
  These four target materials are not represented as positive surfaces in auxiliary v2.
- `all6_one_seed`: the same core variants on all six surfaces for one seed.
- `full_multiseed`: all five variants, all six surfaces, seeds 42/43/44.
- `external_transfer`: PP and NYLON only. These surfaces have auxiliary-v2 pretraining
  exposure and must be reported as external-pretraining transfer, not fully material-unseen.
- `custom`: user-specified variants/surfaces/seeds.

Strict LOSO is implemented by the existing Train43 training program: it does not load the
all-surface Train32 checkpoint, initializes through the Train25B route, disables the
surface-ID shortcut, selects checkpoints on seen-surface validation only, and evaluates the
held-out surface only at final evaluation.

## Installation

```bash
cd ~/projects/peptides
python3.8 -m zipfile -e train43_loso_evaluation_suite.zip .
chmod +x train43_loso_evaluation_suite/scripts/*.sh
```

## Preflight

```bash
python3.8 train43_loso_evaluation_suite/src/preflight_train43_loso.py \
  --code_root ~/projects/peptides \
  --train43_package ~/projects/peptides/train43_train32_aux_downstream_package \
  --checkpoint_env ~/projects/peptides/train43_train32_aux_downstream_package/configs/checkpoints.env \
  --out ~/projects/peptides/train43_loso_preflight.json
```

## Recommended staged execution

### Stage 1: clean material-unseen screen

```bash
cd ~/projects/peptides
mkdir -p logs

PROTOCOL=core_unseen \
CODE_ROOT=~/projects/peptides \
CHECKPOINT_ENV=~/projects/peptides/train43_train32_aux_downstream_package/configs/checkpoints.env \
OUT_ROOT=~/projects/peptides/seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream \
EPOCHS=60 MAX_EPOCHS_PER_RUN=10 FREEZE_EPOCHS=5 \
BATCH_SIZE=128 EVAL_BATCH_SIZE=1024 \
nohup bash train43_loso_evaluation_suite/scripts/run_train43_loso_grid_v2.sh \
  > logs/train43_loso_core_unseen.out 2>&1 &
```

### Stage 2: all six surfaces, one seed

```bash
PROTOCOL=all6_one_seed ... \
nohup bash train43_loso_evaluation_suite/scripts/run_train43_loso_grid_v2.sh \
  > logs/train43_loso_all6_seed42.out 2>&1 &
```

### Stage 3: full multiseed

```bash
PROTOCOL=full_multiseed ... \
nohup bash train43_loso_evaluation_suite/scripts/run_train43_loso_grid_v2.sh \
  > logs/train43_loso_full_multiseed.out 2>&1 &
```

## Monitor

```bash
python3.8 train43_loso_evaluation_suite/src/monitor_train43_loso.py \
  --root ./seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream \
  --variants train32_baseline,train32_full_v2,train32_tier_ab_v2,train32_random_capacity \
  --surfaces PE,PET,PVC,PMMA \
  --seeds 42
```

## Rebuild summaries and figures without training

```bash
OUT_ROOT=./seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream \
bash train43_loso_evaluation_suite/scripts/run_train43_loso_analysis.sh
```

## Primary contrasts

1. `full v2 - random capacity`: learned auxiliary knowledge beyond added capacity.
2. `full v2 - Tier A/B-only`: contribution/noise from lower-confidence coverage.
3. `full v2 - legacy v1`: value of hierarchical surface ontology and synthetic-polymer data.
4. `clean material-unseen` (PE/PET/PVC/PMMA) versus `external-pretraining transfer`
   (PP/NYLON).

## Main output files

- `summary_v2/train43_loso_by_run.csv`
- `summary_v2/train43_loso_by_seed.csv`
- `summary_v2/train43_loso_variant_summary.csv`
- `summary_v2/train43_loso_surface_summary.csv`
- `summary_v2/train43_loso_matched_deltas_vs_baseline.csv`
- `summary_v2/train43_loso_knowledge_vs_capacity.csv`
- `summary_v2/train43_loso_evidence_quality.csv`
- `summary_v2/train43_loso_clean_material_unseen_summary.csv`
- `figures_loso_v2/*.pdf|svg|png`
