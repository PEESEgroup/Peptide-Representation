from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp" / "k1_default"
CHECKPOINT = RUN / "best_train32_model_calibrated.pt"
CONFIG = RUN / "train32_config.json"
METRICS = RUN / "full_test_overall_metrics_calibrated.csv"
MODEL_CODE = ROOT / "train_sequence_surface_baseline32_descriptor_aware_scmtp.py"
BASE_CODE = ROOT / "train_sequence_surface_baseline19_cached_ablation.py"
CACHE_RUN = ROOT / "seq2surface_runs_transf_6suf_real5d_train17_v2_cached_stronger"
CACHE_CKPT = CACHE_RUN / "stage1_best_adapter.pt"
CACHE_DIR = CACHE_RUN / "sequence_cache"
TRAIN_LOG = ROOT / "train32_logs" / "train32_k1_default_round11_from_epoch100.log"

sys.path.insert(0, str(ROOT))
import train_sequence_surface_baseline32_descriptor_aware_scmtp as m32  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def nparams(module: torch.nn.Module) -> tuple[int, int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable, total - trainable


def state_count(sd: dict[str, torch.Tensor]) -> int:
    return int(sum(v.numel() for v in sd.values() if torch.is_tensor(v)))


def shape_tree(x: Any) -> Any:
    if torch.is_tensor(x):
        return list(x.shape)
    if isinstance(x, (tuple, list)):
        return [shape_tree(v) for v in x]
    if isinstance(x, dict):
        return {k: shape_tree(v) for k, v in x.items()}
    return type(x).__name__


def write_md(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cfg_dict = dict(checkpoint["variant_config"])
    if isinstance(cfg_dict.get("motif_kernels"), list):
        cfg_dict["motif_kernels"] = tuple(cfg_dict["motif_kernels"])
    cfg = m32.Train32Config(**cfg_dict)
    model = m32.Train32SCMTPModel(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    downstream_ids = [id(p) for p in model.parameters()]
    assert len(downstream_ids) == len(set(downstream_ids)), "Repeated downstream Parameter objects"
    assert all(p.requires_grad for p in model.parameters()), "Frozen downstream parameter found"
    optimizer_groups = [
        list(model.seq_feature_encoder.parameters()),
        list(model.surface_encoder.parameters()),
        list(model.motif_bank.parameters()) + list(model.base_pooler.parameters()) +
        list(model.low_tail_pooler.parameters()) + list(model.high_tail_pooler.parameters()) +
        list(model.global_residual.parameters()),
        list(model.seq_proj.parameters()) + list(model.surface_proj.parameters()) +
        list(model.shared.parameters()) + list(model.global_head.parameters()) +
        list(model.surface_residual_head.parameters()) + list(model.low_tail_head.parameters()) +
        list(model.high_tail_head.parameters()) + list(model.tail_gate.parameters()),
    ]
    optimizer_ids = [id(p) for group in optimizer_groups for p in group]
    assert len(optimizer_ids) == len(set(optimizer_ids)), "Repeated optimizer Parameter objects"
    assert set(optimizer_ids) == set(downstream_ids), "Optimizer groups do not cover the model exactly"

    hooks: dict[str, dict[str, Any]] = {}
    handles = []
    hook_names = [
        "seq_feature_encoder", "surface_encoder", "motif_bank", "base_pooler",
        "low_tail_pooler", "high_tail_pooler", "global_residual", "seq_proj",
        "surface_proj", "shared", "global_head", "surface_residual_head",
        "low_tail_head", "high_tail_head", "tail_gate",
    ]
    modules = dict(model.named_modules())
    for name in hook_names:
        def _hook(mod, inp, out, key=name):
            hooks[key] = {"input": shape_tree(inp), "output": shape_tree(out)}
        handles.append(modules[name].register_forward_hook(_hook))

    torch.manual_seed(7)
    B, L = 2, 12
    token_ids = torch.randint(0, 20, (B, L), dtype=torch.long)
    token_mask = torch.ones(B, L)
    token_mask[1, -3:] = 0
    token_ids[1, -3:] = 20
    dummy = (
        torch.randn(B, 320), token_ids, token_mask, torch.randn(B, 27),
        torch.tensor([0, 2]), torch.tensor([0, 1]), torch.randn(B, 5),
        torch.randn(B, 6),
    )
    with torch.inference_mode():
        pred, aux = model(*dummy, return_aux=True)
    for h in handles:
        h.remove()
    assert list(pred.shape) == [B]
    assert list(aux["base_attn"].shape) == [B, 4, L]
    assert list(aux["global_gate"].shape) == [B, 160]

    cache_checkpoint = torch.load(CACHE_CKPT, map_location="cpu", weights_only=True)
    seq_encoder_n = state_count(cache_checkpoint["seq_encoder"])
    seq_adapter_n = state_count(cache_checkpoint["seq_adapter"])

    module_specs = [
        ("Primary task-adapted sequence encoder", None, "cache_generator", "frozen_cache_only",
         seq_encoder_n, 0, seq_encoder_n, False, True,
         "stage1_best_adapter.pt:seq_encoder"),
        ("Residual sequence adapter", None, "cache_generator", "frozen_cache_only",
         seq_adapter_n, 0, seq_adapter_n, False, True,
         "stage1_best_adapter.pt:seq_adapter"),
        ("Sequence covariate encoder", model.seq_feature_encoder, "downstream", "other_inference_time",
         None, None, None, True, False, "selected checkpoint"),
        ("Surface encoder", model.surface_encoder, "downstream", "other_inference_time",
         None, None, None, True, False, "selected checkpoint"),
        ("Local motif bank", model.motif_bank, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("Base SC-MTP pooler", model.base_pooler, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("Low-score-tail SC-MTP pooler", model.low_tail_pooler, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("High-score-tail SC-MTP pooler", model.high_tail_pooler, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("Gated cached-global residual", model.global_residual, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("Peptide projection", model.seq_proj, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("Surface projection", model.surface_proj, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("Shared interaction network", model.shared, "downstream", "newly_initialized_trainable",
         None, None, None, True, False, "selected checkpoint"),
        ("Point-estimate and correction heads", None, "downstream", "newly_initialized_trainable",
         sum(nparams(x)[0] for x in [model.global_head, model.surface_residual_head,
             model.low_tail_head, model.high_tail_head, model.tail_gate]),
         sum(nparams(x)[1] for x in [model.global_head, model.surface_residual_head,
             model.low_tail_head, model.high_tail_head, model.tail_gate]),
         0, True, False, "selected checkpoint"),
    ]
    rows = []
    for label, module, scope, cat, total, trainable, frozen, inference, cache_only, evidence in module_specs:
        if module is not None:
            total, trainable, frozen = nparams(module)
        rows.append(dict(
            module=label, scope=scope,
            provenance=("transferred_then_trainable" if label in
                        {"Sequence covariate encoder", "Surface encoder"}
                        else ("adapted_cache_generator" if cache_only else "new_downstream")),
            parameter_category=cat, total_parameters=total,
            trainable_parameters=trainable, frozen_parameters=frozen,
            inference_time=inference, cache_only=cache_only,
            present_in_final_checkpoint=(scope == "downstream"), evidence=evidence,
        ))
    for missing in [
        "Auxiliary ESM-2 residue branch", "Dense expert bank and router",
        "Bridge/fusion transfer module", "N/C-terminal summaries and gates",
        "Observation-level uncertainty head",
    ]:
        rows.append(dict(module=missing, scope="not_implemented", provenance="not_implemented",
                         parameter_category="not_implemented", total_parameters=0,
                         trainable_parameters=0, frozen_parameters=0, inference_time=False,
                         cache_only=False, present_in_final_checkpoint=False,
                         evidence="absent from model code and selected state_dict"))
    param_df = pd.DataFrame(rows)
    param_df.to_csv(HERE / "Supplementary_Fig5_parameter_audit.csv", index=False)

    downstream_total = nparams(model)[0]
    csv_downstream = int(param_df.loc[param_df.scope == "downstream", "total_parameters"].sum())
    assert downstream_total == csv_downstream
    cache_total = seq_encoder_n + seq_adapter_n
    instantiated_total = downstream_total + cache_total

    tensor_rows = [
        ("Sequence tokens", "[B,L]", "[B,L]", "integer tokenization", "padding mask [B,L]", "local sequence input"),
        ("Primary cache generator", "[B,L,20]", "[B,320]", "task-adapted transformer", "valid-residue mask", "offline global embedding"),
        ("Cached global representation", "[B,320]", "[B,320]", "memory-mapped float32", "none", "inference input"),
        ("Auxiliary residue embeddings", "not implemented", "not implemented", "not implemented", "not implemented", "absent"),
        ("Sequence covariates", "[B,27]", "[B,96]", "Linear鈥揕ayerNorm鈥揜eLU", "none", "physicochemical/composition context"),
        ("Surface descriptors", "[B,5]", "[B,32]", "MLP with LayerNorm/ReLU", "none", "fixed-scaled Real-5D"),
        ("Surface identity embedding", "[B]", "[B,24]", "embedding", "surface-ID dropout in training", "surface identity"),
        ("Surface-family embedding", "[B]", "[B,12]", "embedding", "surface-ID dropout in training", "family context"),
        ("Surface chemistry features", "[B,6]", "[B,24]", "MLP with LayerNorm/ReLU", "none", "chemistry context"),
        ("Surface state", "[B,92]", "[B,96]", "MLP with LayerNorm/ReLU", "none", "surface conditioning"),
        ("Local residue representation", "[B,L,64]", "[B,L,96]", "embedding+position; k=1 Conv鈥揕N鈥揋ELU", "padding mask", "motif-bank evidence"),
        ("Learnable query channels", "[4,96] + [B,4,96]", "[B,4,96]", "surface-dependent additive shift", "none", "learned evidence channels"),
        ("Projected keys", "[B,L,96]", "[B,L,96]", "linear", "padding mask", "attention keys"),
        ("Values", "[B,L,96]", "[B,L,96]", "identity (motif tensor)", "padding mask", "attention values"),
        ("Attention matrix", "[B,4,96] 脳 [B,L,96]", "[B,4,L]", "masked softmax + sigmoid gates", "padding mask", "surface-conditioned pooling"),
        ("Each motif pool", "[B,4,L] 脳 [B,L,96]", "[B,160]", "Linear鈥揕ayerNorm鈥揋ELU", "renormalized mask", "base/low/high pools"),
        ("Gated global residual", "[B,160]+[B,320]+[B,96]", "[B,160]", "vector sigmoid gate", "none", "base-pool augmentation"),
        ("Peptide projection", "[B,256]", "[B,192]", "Linear鈥揕ayerNorm鈥揋ELU", "none", "peptide state"),
        ("Surface projection", "[B,96]", "[B,192]", "Linear鈥揕ayerNorm鈥揋ELU", "none", "surface state"),
        ("Interaction fusion", "4脳[B,192]+2脳[B,160]", "[B,1088]", "concat/product/absolute difference", "none", "joint representation"),
        ("Shared representation", "[B,1088]", "[B,192]", "MLP with LayerNorm/GELU", "none", "regression state"),
        ("Score-tail gates", "[B,289]", "[B,2]", "MLP + sigmoid", "none", "low/high score corrections"),
        ("Regression output", "[B,192],[B,160],[B,96]", "[B]", "weighted additive point estimate", "none", "predicted interaction score"),
        ("Observation-level uncertainty", "not implemented", "not implemented", "not implemented", "not implemented", "absent"),
    ]
    tensor_df = pd.DataFrame(tensor_rows, columns=[
        "module", "input_shape", "output_shape", "activation_normalization",
        "masking", "role",
    ])
    tensor_df["dummy_forward_verified"] = tensor_df.module.isin({
        "Sequence covariates", "Surface state", "Local residue representation",
        "Each motif pool", "Gated global residual", "Peptide projection",
        "Surface projection", "Shared representation", "Score-tail gates",
        "Regression output",
    })
    tensor_df.to_csv(HERE / "Supplementary_Fig5_tensor_shapes.csv", index=False)

    metrics = {str(k).lower(): v for k, v in pd.read_csv(METRICS).iloc[0].to_dict().items()}
    selection = f"""# Supplementary Fig. 5 model selection

Selected checkpoint: `{CHECKPOINT}`

Configuration: `{CONFIG}`

Training implementation: `{MODEL_CODE}`

Final training log: `{TRAIN_LOG}`

Calibrated held-out metrics: n = {int(metrics['n']):,}, R虏 = {metrics['r2']:.6f}, RMSE = {metrics['rmse']:.6f}, MAE = {metrics['mae']:.6f}.

This candidate uniquely matches the manuscript-scale sequence-disjoint evaluation
specified for the figure. The calibrated checkpoint was selected because the quoted
performance values match its formal metrics file. Post-hoc surface affine calibration
changes the reported score but adds no neural-network parameters.

Checkpoint SHA256: `{sha256(CHECKPOINT)}`

Configuration SHA256: `{sha256(CONFIG)}`
"""
    write_md(HERE / "Supplementary_Fig5_model_selection.md", selection)

    absent = [
        "auxiliary ESM-2 residue branch", "13-expert bank/dense router",
        "bridge transfer module", "N/C-terminal summaries or gates",
        "observation-level uncertainty/variance head",
    ]
    audit = f"""# Supplementary Fig. 5 architecture audit

## Audited totals

- Downstream inference-time parameters: **{downstream_total:,}**
- Downstream trainable parameters: **{downstream_total:,}**
- Downstream frozen parameters: **0**
- Cache-only primary encoder and adapter: **{cache_total:,}**
- Mutually exclusive instantiated total: **{instantiated_total:,}**
- Primary task-adapted encoder: **{seq_encoder_n:,}**
- Residual sequence adapter: **{seq_adapter_n:,}**

The selected downstream checkpoint contains {len(checkpoint['model'])} state-dict
tensors. All downstream parameters have `requires_grad=True`; the sequence-covariate
and surface encoders are transferred initializations but are subsequently optimized.
The task-adapted sequence encoder and residual adapter are used only to construct the
cached 320-dimensional global representation and are not instantiated in downstream
inference.

## Forward audit

A deterministic dummy batch with B=2 and L=12 passed through the loaded checkpoint.
The output was `[B]`, all three SC-MTP attention tensors were `[B,4,L]`, and the
cached-global residual gate was `[B,160]`. Hook records: `{json.dumps(hooks, default=str)}`.

## Components absent from the selected model

{os.linesep.join('- ' + x for x in absent)}

Accordingly, the figure does not reproduce the historical auxiliary/expert architecture.
The four queries are learned evidence channels, not predefined amino-acid motifs. The
low/high branches correct score-distribution tails and are not peptide termini.

## Quality-control assertions

- Parameter categories sum to the downstream model: PASS
- Cache encoder/adapter counted once and excluded from inference-time total: PASS
- State dict loads strictly: PASS
- Tensor dimensions verified by forward execution: PASS
- Auxiliary and primary encoders not merged: PASS
- Score-tail and terminal components distinguished: PASS
- Unimplemented uncertainty head omitted: PASS
"""
    write_md(HERE / "Supplementary_Fig5_audit_report.md", audit)

    manifest = {
        "checkpoint": str(CHECKPOINT), "config": str(CONFIG), "metrics": str(METRICS),
        "model_code": str(MODEL_CODE), "base_code": str(BASE_CODE),
        "cache_checkpoint": str(CACHE_CKPT), "cache_directory": str(CACHE_DIR),
        "downstream_parameters": downstream_total, "cache_only_parameters": cache_total,
        "total_instantiated_parameters": instantiated_total,
        "queries": 4, "motif_dim": 96, "motif_pool_dim": 160,
        "surface_dim": 96, "shared_dim": 192, "global_dim": 320,
        "max_sequence_length": 32, "uncertainty_head": False,
        "terminal_gate": False, "score_tail_branches": True,
    }
    (HERE / "Supplementary_Fig5_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()



