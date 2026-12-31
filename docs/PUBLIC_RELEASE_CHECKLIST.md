# Public release checklist

- [ ] Confirm software authorship and publication metadata in `CITATION.cff.template` before activating it as `CITATION.cff`.
- [ ] Choose an appropriate software license and add `LICENSE` (author decision required).
- [ ] Add the final manuscript DOI/preprint URL.
- [ ] When the data record becomes public, add its persistent URL and verify the version and checksums against `docs/DATA_AND_CHECKPOINTS.md`. Document checkpoint access separately.
- [ ] Confirm redistribution rights for pretrained model snapshots and force-field files; link upstream assets when redistribution is not permitted.
- [ ] Run `run_release_checks.ps1` from a clean clone.
- [ ] Check the numerical figure inputs against the companion data package.
- [ ] Confirm no blinded-study mapping, private candidate identity, credential, local absolute path, or patient/personal data is present.
- [ ] Enable GitHub branch protection and archive a tagged release.
