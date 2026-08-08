# Excluded artifacts

The curated release intentionally excludes:

- superseded training attempts, temporary debugging scripts, and directories explicitly marked old, legacy, wrong, failed, or backup;
- raw surface CSVs and the 123+ MB assembled atlas (to be deposited separately);
- checkpoints, cached embeddings, optimizer states, prediction exports too large for a normal source repository, and local package caches;
- generated PNG/PDF/SVG copies when the plotting code and source data are retained;
- CHARMM-GUI job archives, force-field bundles, molecular structures, and MD trajectories;
- blinded peptide identity mappings, private method keys, technical reserves, and study outcome expectations;
- browser records, local absolute paths, machine-specific runtimes, credentials, and API keys;
- manuscript drafts and third-party reference PDFs/DOCX files.

This exclusion does not imply that omitted scientific artifacts are dispensable for full reproduction. Required external items are listed in `docs/DATA_AND_CHECKPOINTS.md`.

