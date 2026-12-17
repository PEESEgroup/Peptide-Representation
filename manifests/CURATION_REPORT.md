# Historical GitHub release curation report

This record covers the earlier manuscript. For the current analysis use the [v5 code map](../docs/MANUSCRIPT_CODE_MAP.md) and current manifest.

## Scope basis

The release scope was determined from the main manuscript dated 2026-08-05 and its Supplementary Information. Code was retained only when it directly supports a reported method, analysis, main figure, supplementary figure, or frozen-model inference path.

## Included

- Six-surface atlas construction and descriptor tables.
- Surface-conditioned motif–tail pooling, descriptor-aware prediction, and architecture ablations.
- Strict held-out-material evaluation, anchor-based adaptation, expert routing, and auxiliary pretraining.
- CARGO-Flow generation, fixed-length candidate acceptance, scoring, and final advantage analyses.
- Counterfactual sensitivity, substitution contrasts, and conditional-grammar analyses.
- Non-destructive molecular-dynamics preparation/analysis utilities.
- Final Figure 1–5 and manuscript-relevant Supplementary Figure scripts, captions, provenance, and compact source data.

## Excluded

See `excluded_artifacts.md`. In particular, the release does not contain raw manuscripts, third-party reference papers, large model/data artifacts, molecular trajectories, blinded identity maps, browser job records, or superseded development branches.

## Audit outcomes

- No checkpoint or trajectory file extensions are included.
- No file exceeds 50 MiB; the complete source package is small enough for a normal Git repository.
- Personal absolute paths in copied provenance text were replaced by portable placeholders.
- Machine-specific runtime paths were replaced by command/environment-variable configuration.
- No API key, password, access token, or private-key block was found by the release scan.
- Python sources passed bytecode compilation with the local validation runtime.
- Compact CSV files are non-empty and the release manifest records SHA-256 and byte size for each included file.

## Author actions still required

The authors must choose a software license, complete citation metadata, and publish the external data/checkpoint archive before the repository is made public.

