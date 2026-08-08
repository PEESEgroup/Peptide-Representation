# Surface-Family Motif Adapter v2

## Purpose

This package rebuilds the auxiliary-pretrained surface-family motif adapter with a broader material atlas and a more transfer-oriented architecture. The auxiliary stage **does not regress heterogeneous literature/BDB measurements with MSE**. It learns a reusable sequence–material representation through:

1. weighted binder / pseudo-non-binder classification;
2. positive-surface versus hard-negative-surface ranking;
3. surface retrieval with InfoNCE;
4. family and superfamily auxiliary classification;
5. descriptor reconstruction and hierarchical routing regularization.

The exported checkpoint is intended to initialize a downstream SC-MTP / Train32–Train36 motif branch. Surface-ID embeddings and pretraining-only heads are excluded from the exported checkpoint by default.

## What changed from v1

| Item | v1 | v2 |
|---|---:|---:|
| Positive sequence–surface pairs | 432 | 501 |
| Pretraining surfaces | 11 | 22 |
| Surface families | 4 | 9 |
| Unique peptide sequences | 425 | 492 |
| Binary training pairs | 4,675 in the earlier package | 2,142 evidence-weighted pairs in v2 |
| Contrastive pairs | 4,304 in the earlier package | 1,641 stratified hard-negative pairs in v2 |

The v2 additions provide fast domain expansion into:

- **synthetic polymers:** polystyrene, polypropylene, polycarbonate, polyurethane, polyglycolic acid, nylon;
- **semiconductors:** GaAs(100), InP(001), InP(111);
- **engineering metal:** stainless steel;
- **carbon / 2D:** graphene.

Downstream-only descriptor entries are also included for PE, PET, PVC and PMMA. They are available to the descriptor encoder at transfer time but are not trained as positive auxiliary surfaces.

## Evidence policy

- **Tier A:** direct peer-reviewed binding evidence; highest weight.
- **Tier B:** BDB or literature-curated evidence; standard weight.
- **Tier C:** enrichment-only evidence; reduced weight when present.
- **Tier D:** patent-listed material-binding sequences; low-confidence auxiliary seeds with weight 0.30.

Tier D rows are deliberately prevented from dominating the model. Unobserved sequence–surface combinations are treated as **pseudo-negatives**, not verified non-binders, and are downweighted.

## Surface hierarchy

The adapter uses three superfamilies and nine families:

```text
inorganic
  metal
  oxide_mineral
  biomineral
  engineering_metal
  semiconductor
  carbon_2d

organic_biopolymer
  polysaccharide
  protein_fiber

organic_synthetic
  synthetic_polymer
```

The model contains:

- one shared motif expert;
- one expert per superfamily;
- one expert per surface family;
- a descriptor-conditioned hierarchical router;
- surface-conditioned motif pooling;
- global and N/C-tail pooling;
- pair and surface projections for contrastive learning.

## Important data caveats

1. The material descriptor vectors are **proxy priors**, not measured surface-state descriptors. Replace them with contact angle, surface energy, zeta potential, roughness, crystallinity, oxidation/aging state and assay-condition measurements when available.
2. Patent-derived sequences are useful for low-cost representation expansion, but they are not equivalent to independently validated binding measurements.
3. Pseudo-negatives may contain undiscovered binders. Their loss weights are intentionally small.
4. Train/validation/test splitting uses sequence clusters defined by same-length Hamming distance <= 1, reducing exact and one-mutant leakage across splits.

## Directory structure

```text
surface_family_aux_adapter_v2/
  data/
    base_positive_pairs_v1.csv
    fast_additions_verified.csv
    positive_pairs_v2.csv
    surface_atlas_v2.csv
    aux_binary_pairs_v2.csv
    aux_contrastive_pairs_v2.csv
    artifact_sequences_v2.csv
    source_manifest_fast_additions.csv
    dataset_surface_summary_v2.csv
    dataset_build_report_v2.json
    aux_adapter_v2_config.json
  src/
    rebuild_positive_pairs_v2.py
    build_aux_tasks_v2.py
    build_esm2_cache_v2.py
    models_hierarchical_surface_adapter.py
    train_aux_adapter_v2.py
    export_aux_adapter_v2.py
    select_multiseed_v2.py
    safe_transfer_to_downstream_v2.py
  scripts/
    rebuild_data_v2.sh
    test_cpu_dry_run_v2.sh
    run_aux_adapter_v2.sh
    run_aux_adapter_v2_multiseed.sh
  requirements.txt
```

## Python 3.8 installation

Keep the existing PyTorch installation if CUDA already works. Install only the non-Torch dependencies:

```bash
cd ~/projects/peptides/surface_family_aux_adapter_v2
python3.8 -m pip install --user -r requirements.txt
```

A tested user-site combination is PyTorch 2.4.1 + cu121, Transformers 4.44.2 and NumPy 1.23.5.

## Rebuild data tables

The package already contains generated tables. To rebuild them:

```bash
bash scripts/rebuild_data_v2.sh
```

## CPU dry run

```bash
PY=python3.8 bash scripts/test_cpu_dry_run_v2.sh
```

This uses amino-acid one-hot token vectors and a very small subset. It validates data loading, model forward/backward, checkpointing and export; it is not a meaningful scientific training run.

## Single-seed GPU training

```bash
cd ~/projects/peptides/surface_family_aux_adapter_v2

DEVICE=cuda \
MODEL_NAME=facebook/esm2_t12_35M_UR50D \
EPOCHS=80 \
BATCH_SIZE=64 \
LR=8e-4 \
SEED=42 \
RUN_DIR=./runs/aux_v2_seed42 \
bash scripts/run_aux_adapter_v2.sh
```

Background execution:

```bash
mkdir -p logs
DEVICE=cuda SEED=42 RUN_DIR=./runs/aux_v2_seed42 \
nohup bash scripts/run_aux_adapter_v2.sh > logs/aux_v2_seed42.out 2>&1 &

tail -f logs/aux_v2_seed42.out
```

## Multi-seed automatic training

```bash
cd ~/projects/peptides/surface_family_aux_adapter_v2

DEVICE=cuda \
SEEDS="11 22 33 44 55" \
BASE_RUN_DIR=./runs/multiseed_v2 \
nohup bash scripts/run_aux_adapter_v2_multiseed.sh \
  > logs/aux_v2_multiseed.out 2>&1 &
```

The selector produces:

```text
runs/multiseed_v2/selected/
  multiseed_summary.csv
  selected_runs.csv
  best_aux_adapter_v2.pt
  topk_averaged_aux_adapter_v2.pt
```

## Primary evaluation metrics

Do not use binary accuracy alone because pseudo-negatives are noisy. Prioritize:

- validation/test AUPRC and AUROC;
- surface retrieval MRR;
- Recall@1 and Recall@3;
- family accuracy;
- downstream known-surface and LOSO transfer after initialization.

The decisive downstream test is whether v2 improves new-surface or weak-surface behavior without materially degrading Train32 known-surface performance.

## Export and downstream transfer

A single run automatically exports:

```text
surface_family_motif_adapter_v2_for_downstream.pt
```

The export retains:

```text
family_emb
superfamily_emb
descriptor_encoder
experts
router
global_proj
tail_proj
fusion
pair_proj
surface_proj
```

It excludes surface-ID embeddings and pretraining-only classification heads.

Generic loading pattern:

```python
from safe_transfer_to_downstream_v2 import load_aux_adapter_v2

report = load_aux_adapter_v2(
    model,
    "best_aux_adapter_v2.pt",
    freeze=True,
    report_path="aux_v2_transfer_report.json",
)
print(report["n_loaded_tensors"])
```

For downstream fine-tuning, a practical schedule is:

1. freeze transferred modules for 3–5 epochs;
2. train new regression and downstream-surface heads;
3. unfreeze transferred modules with an LR multiplier of 0.05–0.10;
4. compare full v2, peer-reviewed-only v2 and random-adapter controls.

## Recommended scientific ablations

1. v1 11-surface adapter versus v2 22-surface adapter;
2. full v2 versus Tier A/B only, excluding patent Tier D;
3. full v2 versus no synthetic-polymer additions;
4. descriptor-conditioned hierarchy versus surface-ID-heavy routing;
5. best single seed versus top-3 averaged adapter;
6. downstream Train32/Train34B known-surface and LOSO comparison.

## Expected interpretation

The synthetic-polymer, semiconductor, engineering-metal and carbon additions are intended to broaden the material-binding prior. Because the new dataset is still small and heterogeneous, a gain should be claimed only if it survives evidence-tier ablation and downstream transfer evaluation. A strong result would be improved LOSO/new-surface behavior, especially on chemically distinct polymers, while retaining the strong known-surface performance of the Train32 backbone.

## Automatic evidence/domain ablation

To test whether the added materials help rather than merely increasing capacity:

```bash
DEVICE=cuda SEED=42 \
VARIANTS="full_v2 tier_ab no_synthetic legacy_v1" \
nohup bash scripts/run_aux_adapter_v2_evidence_ablation.sh \
  > logs/aux_v2_evidence_ablation.out 2>&1 &
```

This compares the full atlas against peer-reviewed/BDB-only evidence, a no-synthetic-polymer variant, and the legacy v1 material set. The resulting `evidence_ablation_summary.csv` is the first evidence that should be inspected before claiming a benefit from fast patent/literature additions.
