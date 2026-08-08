# Supplementary Fig. 5 model selection

Selected checkpoint: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\best_train32_model_calibrated.pt`

Configuration: `<ORIGINAL_PROJECT_ROOT>\seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp\k1_default\train32_config.json`

Training implementation: `<ORIGINAL_PROJECT_ROOT>\train_sequence_surface_baseline32_descriptor_aware_scmtp.py`

Final training log: `<ORIGINAL_PROJECT_ROOT>\train32_logs\train32_k1_default_round11_from_epoch100.log`

Calibrated held-out metrics: n = 311,603, R虏 = 0.946408, RMSE = 2.897798, MAE = 2.067439.

This candidate uniquely matches the manuscript-scale sequence-disjoint evaluation
specified for the figure. The calibrated checkpoint was selected because the quoted
performance values match its formal metrics file. Post-hoc surface affine calibration
changes the reported score but adds no neural-network parameters.

Checkpoint SHA256: `a52652f1f08c69a619d4b1fa74c93d1fdeefe5e9245b2e9bf89002c217ad3d93`

Configuration SHA256: `6f6f2f1085a5644a18d7ae1e4b6dc8fb46337724cb26b798d0b6f8b6c05a1286`
