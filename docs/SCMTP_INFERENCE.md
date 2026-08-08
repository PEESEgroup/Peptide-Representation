# Train32 inference wrapper

This package provides:

```bash
python3.8 infer_train32_candidates.py --input candidates.csv --output scored.csv
```

Input:

```csv
Sequence,surface
WLPYMPPWS,PET
TMGANLGLKWPV,PVC
```

Output:

```csv
Sequence,surface,z_pred,predicted_score,scorer
...
```

The wrapper imports the existing Train19/Train32 code from `--code_root`, loads a Train32 k1_default checkpoint, computes ESM-2 t6 embeddings for new candidate sequences, builds the Train32 token/descriptor tensors, and writes scores in the format required by the Train38 generator.

## Quick start

```bash
cd ~/projects/peptides
python3.8 -m zipfile -e train32_inference_wrapper_package.zip .
chmod +x train32_inference_wrapper_package/scripts/*.py train32_inference_wrapper_package/scripts/*.sh

CODE_ROOT=~/projects/peptides \
TRAIN32_ROOT=./seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp \
INPUT=./train32_inference_wrapper_package/sample_data/sample_candidates.csv \
OUTPUT=./debug_train32_inference/scored_candidates.csv \
bash train32_inference_wrapper_package/scripts/run_infer_train32_example.sh
```

If checkpoint search fails, pass it explicitly:

```bash
CHECKPOINT=/path/to/best_train32_model.pt bash train32_inference_wrapper_package/scripts/run_infer_train32_example.sh
```

For generator use:

```bash
SCORER_CMD='python3.8 train32_inference_wrapper_package/scripts/infer_train32_candidates.py --input {input} --output {output} --code_root ~/projects/peptides --train32_root ./seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp --embedding_cache ./train32_esm2_t6_cache.pt'
```
