# Data and checkpoint availability

Large or access-controlled scientific artifacts are deliberately not stored in Git. Publish them in an archival data repository (for example Zenodo, Figshare, or an institutional repository) and replace the placeholders below with permanent URLs and checksums.

## Required external artifacts

| Artifact | Expected role | Git status |
|---|---|---|
| `sequence_surface_dataset_real5d_6surface.csv` | Frozen six-surface atlas (2,077,353 rows) | Excluded: large source dataset |
| `best_scmtp_model_calibrated.pt` | Frozen descriptor-aware SC-MTP checkpoint | Excluded: model weight |
| Frozen ESM-2 model snapshot/token cache | Sequence embedding inference | Excluded: third-party/model cache |
| Full held-out prediction exports | Prediction-level figure/statistical reconstruction | Excluded when too large; compact summaries included |
| Auxiliary-pretraining pairs and checkpoints | Expert/pretraining experiments | Excluded: large derived data and weights |
| CARGO-Flow policy checkpoints/full candidate pools | Generator reconstruction | Excluded: weights and large pools; selected data included |
| MD topologies, coordinates, trajectories, and CHARMM-GUI archives | Molecular simulation audit | Excluded: large and/or blinded-study artifacts |

The original atlas SHA-256 recorded by the frozen audit is:

`dbb95ec4537e716e4e24df8a242f26095c84588e2e8473c1a5d5e4b573f343ac`

Before model inference, set `SCMTP_CHECKPOINT` and, if needed, `HF_HOME`. Before formal fixed-length MD-panel generation, set `PEPTIDE_MD_ROOT` to the separately released frozen Gate-0 artifact tree. The formal workflow intentionally fails if those frozen dependencies are absent; it must not silently substitute new parameters.

## Recommended public layout

```text
external_artifacts/
  atlas/sequence_surface_dataset_real5d_6surface.csv
  checkpoints/best_scmtp_model_calibrated.pt
  predictions/
  generator/
  md/
```

Document every deposited file with SHA-256, byte size, license/access condition, and the code version that consumes it.

