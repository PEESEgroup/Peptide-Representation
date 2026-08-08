# Supplementary Fig. 4 normalization audit

## Decision

**Implementation A is verified:** raw physical descriptors are divided by fixed reference values `[40, 15, 25, 20, 20]`, rounded to three decimals by the dataset builder, and passed directly to the five-input surface descriptor encoder.

No descriptor-wise StandardScaler, training-material mean, or training-material standard deviation is applied in the frozen-model training or inference path. The checkpoint stores target-score statistics, not descriptor-normalization statistics. Neural-network LayerNorm operates after a learned descriptor projection and is not descriptor preprocessing.

Strict LOSO scripts retain the same fixed-scaled descriptor columns. Their reported global or surface mean/std values normalize the interaction-score target, not the Real-5D inputs.

## Manuscript implication

The sentence “Descriptor values were fixed before model fitting and standardised using statistics from the training materials only” is inconsistent with the frozen implementation. Recommended replacement:

> Descriptor values were scaled by fixed reference values before model fitting.

## Family/routing boundary

The displayed polymer classes are predefined chemical annotations. Existing learned routing outputs use checkpoint-native expert indices; chemical family names were not independently validated as expert identities. No material is assigned to a learned expert in the Supplementary Fig. 4 source data.

## Provenance limitation

The builder labels the values as literature-informed representative constants but does not encode per-value literature citations. The numerical pipeline is verified; the external bibliographic provenance remains unresolved.

## Assertions

- PASS — descriptor order agrees across builder, inference and checkpoint
- PASS — six surfaces have one raw descriptor vector each
- PASS — all raw descriptors are finite
- PASS — all fixed-scaled descriptors are finite
- PASS — fixed scaling reconstructs project values within 1e-3
- PASS — inference defaults equal frozen-atlas descriptors
- PASS — checkpoint descriptor encoder accepts five inputs
- PASS — checkpoint surface mapping is canonical
- PASS — final atlas contains exactly one descriptor vector per surface
- PASS — no fold-specific descriptor z-standardization is implemented
- PASS — PCA scores are reproducible from centered inputs and loadings
- PASS — PCA explained variance is dimensionally valid
- PASS — diagnostic LOSO uses five training surfaces
- PASS — routing labels are not assigned as chemical families

PCA explained variance: PC1=0.812418, PC2=0.113406, cumulative=0.925824.

Frozen-atlas rows checked: 2,077,353.
