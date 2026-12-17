# Public release checklist

- [ ] Confirm software authorship and publication metadata in `CITATION.cff.template` before activating it as `CITATION.cff`.
- [ ] Choose an appropriate software license and add `LICENSE` (author decision required).
- [ ] Add the final manuscript DOI/preprint URL.
- [ ] Deposit large data/checkpoints and update `docs/DATA_AND_CHECKPOINTS.md` with persistent links and SHA-256 values.
- [ ] Confirm redistribution rights for pretrained model snapshots and force-field files; link upstream assets when redistribution is not permitted.
- [ ] Run `run_release_checks.ps1` from a clean clone.
- [ ] Rebuild representative figures using deposited artifacts.
- [ ] Confirm no blinded-study mapping, private candidate identity, credential, local absolute path, or patient/personal data is present.
- [ ] Enable GitHub branch protection and archive a tagged release.

