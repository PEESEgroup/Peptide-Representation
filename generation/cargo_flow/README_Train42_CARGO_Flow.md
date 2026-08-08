# Train42: CARGO-Flow — Calibration-aware Response-profile GFlowNet Editor

Train42 combines the strongest elements observed in Train38–Train41:

- Train32 as a frozen surface-aware response-profile scorer.
- K-shot bias calibration from Train37C to correct target-surface score offsets.
- Multi-surface response reward: target affinity + off-target selectivity.
- GFlowNet-style sequence policy trained from terminal rewards.
- Optional PLM-guided elite editing for sequence-plausible proposals.
- Pareto archive over affinity, selectivity, novelty, and diversity.

The main script is `scripts/train42_cargo_flow_generator.py`.

## Expected Train32 scorer interface

The scorer command must accept:

```bash
python3.8 infer_train32_candidates.py --input candidates.csv --output scored.csv
```

Input CSV:

```csv
Sequence,surface
ACFWKLLK,PET
ACFWKLLK,PE
```

Output CSV:

```csv
Sequence,surface,predicted_score
ACFWKLLK,PET,-35.2
ACFWKLLK,PE,-28.4
```

Lower predicted score is assumed to indicate stronger binding.

## Quick smoke test

```bash
SCORER_CMD='python3.8 train42_scripts/toy_train32_scorer.py --input {input} --output {output}' \
COMMON_SCORER_CMD='python3.8 train42_scripts/toy_train32_scorer.py --input {input} --output {output}' \
SEED_CSV=./train42_cargo_flow_package/sample_data/sample_seed_peptides.csv \
TARGET_SURFACE=PET \
OUT_ROOT=./debug_train42_cargo_flow_toy_PET \
ROUNDS=5 \
SAMPLES_PER_ROUND=64 \
UPDATES_PER_ROUND=25 \
FINAL_SAMPLES=512 \
bash train42_scripts/run_train42_cargo_flow_ablation.sh
```

## Real Train32 run

```bash
SCORER_CMD='python3.8 train32_inference_wrapper_package/scripts/infer_train32_candidates.py --input {input} --output {output} --code_root ~/projects/peptides --train32_root ./seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp --embedding_cache ./debug_train32_inference/esm2_t6_cache.pt --device cuda' \
COMMON_SCORER_CMD='python3.8 train32_inference_wrapper_package/scripts/infer_train32_candidates.py --input {input} --output {output} --code_root ~/projects/peptides --train32_root ./seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp --embedding_cache ./debug_train32_inference/esm2_t6_cache.pt --device cuda' \
SEED_CSV=./train38_generation_continued_package/sample_data/sample_seed_peptides.csv \
CALIBRATION_JSON=./seq2surface_runs_transf_6suf_real5d_train37C_kshot_bias_formal/train37C_bias_calibration_K32.json \
TARGET_SURFACE=PET \
OUT_ROOT=./seq2surface_runs_transf_6suf_real5d_train42_cargo_flow_PET \
ROUNDS=50 \
SAMPLES_PER_ROUND=128 \
UPDATES_PER_ROUND=50 \
FINAL_SAMPLES=5000 \
nohup bash train42_scripts/run_train42_cargo_flow_ablation.sh > logs/train42_cargo_flow_PET.out 2>&1 &
```

## Methods in the default ablation

- `T42A_random_control`: same generator, random reward.
- `T42B_train32_target_only`: Train32 target-surface affinity reward.
- `T42C_response_profile`: Train32 target affinity + off-target selectivity.
- `T42D_calibrated_response_profile`: same as C but with K-shot bias calibration.
- `T42E_cargo_flow`: calibrated response-profile reward + novelty/diversity + optional PLM elite editor.
- `T42F_heuristic_hac`: hydrophobic/aromatic/charge heuristic control.

## Outputs

Each method directory contains:

- `train42_replay_buffer.csv`
- `train42_top_candidates.csv`
- `train42_pareto_archive.csv`
- `train42_training_history.csv`
- `train42_method_summary.csv`
- `train42_policy.pt`

The run root contains:

- `train42_cargo_flow_ablation_summary.csv`
- `figures/fig1_train42_cargo_common_validation.*`
- `figures/fig2_train42_cargo_lift.*`
- `figures/fig3_train42_cargo_pareto.*`
