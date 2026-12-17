# SC-MTP prediction paths

Use one row per peptide–polymer pair with columns `Sequence,surface`. The surface
names are PE, PP, PET, PVC, NYLON and PMMA. Both paths use the same nominal
five descriptors and six chemistry indicators by default. A lower source score
denotes a more favourable value within its source protocol.

## Primary predictor

Run from the repository root with NumPy, pandas, PyTorch and
`fair-esm==2.0.0`. The CPU inference path was tested with PyTorch 2.6.
Supply the two external files below. The executable checks both SHA-256
digests, the feature contract and all parameter shapes before scoring.

| File | SHA-256 |
|---|---|
| `stage1_best_adapter.pt` | `73a37a6d39da911abc66a70346ad9712800bd6f7f923145746af1846e5328f92` |
| `best_train32_model_calibrated.pt` | `a52652f1f08c69a619d4b1fa74c93d1fdeefe5e9245b2e9bf89002c217ad3d93` |

```sh
python models/score_frozen.py --input pairs.csv --output primary.csv --encoder stage1_best_adapter.pt --head best_train32_model_calibrated.pt
```

The input must contain 12-residue sequences drawn from the training alphabet
(the canonical residues except Cys and Pro). Preserve all records in the original
order, including repeated pairs. The code recomputes Train17 embeddings from the
frozen eight-layer encoder and residual adapter, then applies the Train32
`k1_default` head selected at epoch 106. It requires neither the atlas nor an
embedding cache. Floating-point differences between fresh CPU inference and
archived cached predictions can affect comparisons near zero.

| Column | Meaning |
|---|---|
| `predicted_score_norm_uncalibrated` | Normalised head output z |
| `predicted_score_uncalibrated` | Within-polymer training mean + training SD × z |
| `predicted_score_norm` | Polymer-specific validation scale × z + validation bias |
| `predicted_score` | Within-polymer training mean + training SD × calibrated z |

These are point predictions. The validation fit is already stored in the head.
The script performs no fitting on the supplied pairs.

## Historical exploratory search scorer

```sh
python models/infer_scmtp_candidates.py --input pairs.csv --output search.csv --checkpoint best_train32_model_calibrated.pt --strict_sequences --prediction_transform identity --device cpu
```

Use `transformers` with `facebook/esm2_t6_8M_UR50D`. For an offline run provide
a local model directory with `--esm_model` and `--local_files_only`, or a complete
matching `--embedding_cache` saved by this wrapper. Use a new cache filename
when changing the encoder. Older NumPy pickle caches should be regenerated.
Supply only the pair columns, since additional named descriptor columns override
the default values in the historical wrapper. Use explicit checkpoint paths.
The historical search used 8–18 residues and the full canonical alphabet. The
wrapper accepts lengths up to `--max_len` (default 32).

The following differences are preserved to reproduce previously scored libraries.

| Input or output | Primary predictor | Search wrapper |
|---|---|---|
| Global embedding | Train17 with adapter | Public ESM-2 t6 residue mean |
| Residue IDs, padding | 0–19, pad 20 | 1–20, pad 0 |
| Polymer family IDs in the surface order above | 0, 0, 1, 2, 3, 1 | 0 for every polymer |
| First six sequence features | Five class fractions and net charge density | Zero under historical feature-name lookup |
| Length feature | min(L / 50, 1) | min(L / 64, 1) |
| Remaining 20 features | Residue fractions | Residue fractions |
| `predicted_score` | Calibrated source scale | Uncalibrated `z_pred` with identity transform |

The one-based search IDs map Tyr to the primary embedding's padding row. These
differences mean that performance measured for one path cannot be assigned to
the other. The search wrapper sorts by polymer and score. Join records by
sequence and polymer when comparing the two paths.

## Training and comparison scripts

`train_surface_conditioned_motif_tail_pooling.py` and
`train_architecture_ablations.py` describe separate comparison fits.
The global-vector ablation used the multi-residue configuration.
`train_descriptor_aware_scmtp.py` defines the final head and its training
procedure. These scripts expect external files.

* `SCMTP_ATLAS` points to a six-polymer CSV in original row order with
  `Sequence`, `surface`, `Score` and the five columns listed in
  `REAL5D_COLUMNS_DEFAULT`. The default is `sequence_surface_dataset_real5d_6surface.csv`.
  Unique sequences are shuffled with seed 42 before a 70/15/15 split.
* `SCMTP_CACHE_DIR` defaults to `sequence_cache`. Supply
  `sequence_embeddings_shape.npz` (n_sequences, emb_dim),
  `sequence_embeddings.float32.dat` and `sequence_index.csv`
  (Sequence, seq_id). The index must match the binary row order. When the index
  is missing, the loader reconstructs Train17's sorted, unique sequence order
  in memory only for the checksum-verified original binary and atlas.
* Historical initialisation can load a Train25B checkpoint from the location
  configured in each script. Verify its availability before a reproduction run.
  The optional Train28 ensemble requires additional external code and artifacts.

The tests in `tests/test_scorer_contracts.py` exercise the feature layouts,
shape checks, domain restrictions and score transforms on synthetic inputs.
They run without model downloads or training.
