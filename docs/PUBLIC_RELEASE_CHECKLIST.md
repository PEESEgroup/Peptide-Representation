# Public release checklist

- [ ] Confirm software authorship and publication metadata in `CITATION.cff.template` before activating it as `CITATION.cff`.
- [ ] Choose an appropriate software license and add `LICENSE` (author decision required).
- [ ] Add the final manuscript DOI/preprint URL.
- [x] Verify public access to [the Zenodo record (v5.13)](https://doi.org/10.5281/zenodo.25846329) and the ZIP checksum in [the data inventory](DATA_AND_CHECKPOINTS.md).
- [ ] Document access to trained checkpoints separately.
- [ ] Confirm redistribution rights for pretrained model snapshots and force-field files; link upstream assets when redistribution is not permitted.
- [ ] Run `run_release_checks.ps1` from a clean clone.
- [ ] Check the numerical figure inputs against the companion data package.
- [ ] Confirm no blinded-study mapping, private candidate identity, credential, local absolute path, or patient/personal data is present.
- [ ] Enable GitHub branch protection and archive a tagged release.
