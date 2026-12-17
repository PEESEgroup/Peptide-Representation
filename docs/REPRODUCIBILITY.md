# Reproducibility

The [analysis map](MANUSCRIPT_CODE_MAP.md) specifies the required model and data for each endpoint. Start with a clean checkout and the environment in the [README](../README.md). Install the environment outside this working tree. Use a new output directory for each analysis. Retain the exact input identities, including sequence order, calibration metadata, score orientation and the checkpoint hash.

## Checks

```sh
python tests/syntax_check.py
python tests/test_release_integrity.py
python tools/build_release_manifest.py --check
python -m pytest -q tests
```

On Windows, `run_release_checks.ps1` runs the three standard-library checks. The pytest suite covers synthetic inputs and failure cases. GitHub's lightweight workflow checks syntax and release integrity. Independent reanalysis requires the [external inputs](DATA_AND_CHECKPOINTS.md).

## Updating an inventory

Stage only the intended release files. Then run the following from the repository root.

```sh
python tools/build_release_manifest.py
git add manifests/source_file_manifest.csv
python tools/build_release_manifest.py --check
git diff --cached --check
```

The builder hashes staged Git blobs, skipping the inventory itself. This excludes untracked files, generated caches and external datasets. Verification checks the inventory against the index in a clone and checks file contents in both clones and archives, allowing text line-ending conversion. Keep large simulation outputs, raw scientific data and model weights separate.

## Scope

The fixed predictors and policies condition most sequence, parent and anchor resampling intervals. Independent fit uncertainty and observation-level predictive intervals require additional information. Source scores follow their original protocols. A relative score difference can reflect a change on either polymer. Report both changes, the score transform and whether a conclusion depends on the relative scale.

