# Supplementary Fig. 10 audit report

## Verified corpus

- Positive peptide-material pairs: **501**
- Unique peptide sequences: **492**
- Same-length Hamming-distance <=1 connected sequence groups: **482**
- Materials with positive records: **22**
- Binary task pairs: **2,142**
- Positive binary pairs: **501**
- Pseudo-negative pairs: **1,641**
- Negative composition: **690** same-family, **450** same-superfamily and
  **501** cross-superfamily.

The positive material list contains silver but no copper. Copper is not added to the
figure. All counts come from the post-filter v2 manifests.

The builder concatenates 432 base curated pairs and 80 verified additions. All 512
merged rows pass its length/alphabet check and sequence-material consolidation retains
501 rows. No separate raw-download row manifest exists, and the builder does not
perform downstream-overlap filtering. Those unavailable stages are not inferred.

## Model and optimization

The frozen peptide backbone is `facebook/esm2_t12_35M_UR50D`; the cached residue
dimension is 480. The adapter uses 26 material descriptors, a 168-dimensional
material context, hidden dimension 256, 13 hierarchical experts and four queries per
expert. The public encoder is frozen and represented by a token cache.

Active losses and coefficients are binder BCE (1.00), margin ranking (0.60),
retrieval InfoNCE (0.50), family classification (0.12), superfamily classification
(0.08), descriptor reconstruction (0.08), route supervision (0.03), expert
orthogonality (0.01) and routing entropy floor (0.01). The ranking margin is 0.25 and
InfoNCE temperature is 0.10.

Optimization uses AdamW, learning rate 8e-4, weight decay 1e-4, batch size 64,
maximum 80 epochs, early-stopping patience 15 and gradient clipping 2.0, without a
learning-rate scheduler or automatic mixed precision. Seeds 11, 22, 33, 44 and 55
ran for 37, 37, 23, 39 and 37 epochs, respectively.

## Checkpoint averaging

Validation selection uses AUPRC + 0.5 x retrieval MRR + 0.15 x family accuracy.
Seeds 22, 11 and 44 rank first to third; their selected epochs are 22, 22 and 24.
The selected averaged export contains 188 shared tensors. Surface-ID embeddings and
auxiliary task heads are excluded by design. The averaged file therefore supports
representation diagnostics and downstream initialization, but cannot be evaluated
as an auxiliary classifier without reintroducing a head. It is not an ensemble and
does not estimate uncertainty.

## Held-out diagnostics

The fixed auxiliary test split contains 218 binary pairs and 50 positive retrieval
queries. The best single checkpoint has AUROC 0.7585, AUPRC 0.5334, MRR 0.3712,
Recall@1 0.22 and Recall@3 0.38. Recall@5 was not implemented or stored.

On the identical 50 held-out positive observations, family silhouette changes from
-0.0842 for mean-pooled frozen ESM-2 to 0.2695 after auxiliary pretraining;
superfamily silhouette changes from 0.0200 to 0.1411. Cross-validated family kNN
balanced accuracy changes from 0.2074 to 0.6593 and family linear-probe balanced
accuracy from 0.3102 to 0.9815. The corresponding superfamily values change from
0.4725 to 0.5556 and from 0.5205 to 0.8426. These small-audit-set diagnostics are
descriptive and do not establish uniform downstream improvement.

## Overlap and exposure

No exact auxiliary sequence occurs in the frozen six-surface atlas or in the
sequence-disjoint test prediction file. Exact train/validation overlap is not
independently auditable because the frozen atlas has no split column and stored
train/validation manifests were not found. PP and nylon have 2 and 10 auxiliary
positive records. Strict PP- or nylon-held-out interpretation with the common
checkpoint therefore includes external-pretraining exposure unless a target-filtered
auxiliary checkpoint is used.

## Assertions

All 15 programmatic assertions in `Supplementary_Fig10_provenance.json` pass,
including corpus reconciliation, negative composition, five-dimensional model
metadata checks, top-3 membership, 188-tensor averaging, 480-dimensional ESM cache,
13 experts, four queries, 26 descriptors, 168-dimensional context and identical
held-out observations in the before/after projection.

Unavailable diagnostics are listed in
`Supplementary_Fig10_missing_diagnostics.csv`; none are filled with historical
anchors.

## Export and visual quality control

- Two consecutive revised-figure builds produced an identical 600-dpi PNG SHA256:
  `3252F8367E53A7F65389E51F6B45037A13E474BE36A997992BAA6DA927605733`.
- PDF page size is 510.236 x 708.661 pt (180 x 250 mm), one page; Poppler
  reopened and rendered it successfully.
- The final PNG is 4,251 x 5,905 pixels at 599.9988 dpi.
- The SVG parses as XML and contains 225 editable text elements.
- Independent SVG and PDF renders show all panel labels, axes and legends within
  the canvas; the in-panel exposure strip was removed after visual review to avoid
  crowding and remains available in Source Data.
- The source workbook contains 13 styled sheets. Every sheet was rendered and
  inspected; no formula cells are used.