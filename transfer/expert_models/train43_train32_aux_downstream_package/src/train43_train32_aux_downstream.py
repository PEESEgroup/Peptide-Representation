#!/usr/bin/env python3
"""Train43: controlled downstream comparison of auxiliary motif adapters on Train32.

Compared variants
-----------------
1. train32_baseline
2. train32_legacy_v1
3. train32_full_v2
4. train32_tier_ab_v2
5. train32_random_capacity

Design principles
-----------------
* Every standard known-surface variant starts from exactly the same Train32 k1_default
  checkpoint.
* The adapter is attached as a bounded, zero-initialized residual, so all variants
  initially reproduce the same Train32 prediction.
* Random capacity has the same hierarchical v2 architecture and schedule but no
  pretrained weights.
* Transferred modules are frozen for a short warm-up, then unfrozen at a lower LR.
* Strict LOSO never initializes from the all-surface Train32 checkpoint; it uses the
  Train25B initialization route inherited by Train33.
* Checkpoint selection uses validation metrics only. Held-out LOSO data are evaluated
  only after training completes.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Make both package src and project code root importable.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
code_root_env = os.environ.get("TRAIN43_CODE_ROOT", "")
for candidate in [Path.cwd(), Path(code_root_env).expanduser() if code_root_env else None]:
    if candidate is not None and candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import train_sequence_surface_baseline19_cached_ablation as t19
import train_sequence_surface_baseline32_descriptor_aware_scmtp as t32
import train_sequence_surface_baseline33_loso_descriptor_scmtp as t33

from aux_transfer_branches import (
    HierarchicalV2TransferBranch,
    LegacyV1TransferBranch,
    write_json_report,
)
from train43_model import Train43Train32AuxModel, VARIANTS


SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False) -> torch.device:
    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    print("Using device:", device, flush=True)
    if device.type == "cuda":
        print("CUDA device:", torch.cuda.get_device_name(0), flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
    return device


def resolve_train32_checkpoint(root: Path, variant: str = "k1_default") -> Path:
    d = root / variant
    for p in [
        d / "best_train32_model_calibrated.pt",
        d / "best_train32_model.pt",
        d / "last_train32_model.pt",
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find Train32 checkpoint under %s" % d)


def config_from_train32_checkpoint(ckpt: dict) -> t32.Train32Config:
    cfg_dict = ckpt.get("variant_config")
    if cfg_dict:
        cfg_dict = dict(cfg_dict)
        if "motif_kernels" in cfg_dict:
            cfg_dict["motif_kernels"] = tuple(cfg_dict["motif_kernels"])
        return t32.Train32Config(**cfg_dict)
    return t32.VARIANTS["k1_default"]


def build_aux_branch(args, variant: str):
    report: dict = {"variant": variant, "adapter": "none"}
    if variant == "train32_baseline":
        return None, report
    if variant == "train32_legacy_v1":
        if not args.legacy_v1_checkpoint:
            raise ValueError("--legacy_v1_checkpoint is required for train32_legacy_v1")
        branch, report = LegacyV1TransferBranch.from_checkpoint(
            args.legacy_v1_checkpoint,
            downstream_surface_dim=t32.SURFACE_HIDDEN_DIM,
        )
        report["adapter"] = "legacy_v1_soft_family_context"
        return branch, report
    if variant in ("train32_full_v2", "train32_tier_ab_v2", "train32_random_capacity"):
        if variant == "train32_full_v2":
            checkpoint = args.full_v2_checkpoint
            load_pretrained = True
        elif variant == "train32_tier_ab_v2":
            checkpoint = args.tier_ab_v2_checkpoint
            load_pretrained = True
        else:
            checkpoint = args.full_v2_checkpoint
            load_pretrained = False
        if not checkpoint:
            raise ValueError("The selected v2/random variant requires a v2 checkpoint path.")
        if not args.surface_atlas_v2:
            raise ValueError("--surface_atlas_v2 is required for v2 variants.")
        branch, report = HierarchicalV2TransferBranch.build_from_checkpoint(
            checkpoint,
            atlas_csv=args.surface_atlas_v2,
            downstream_surface_dim=t32.SURFACE_HIDDEN_DIM,
            load_pretrained=load_pretrained,
        )
        report["adapter"] = (
            "hierarchical_v2_pretrained" if load_pretrained else "hierarchical_v2_random_capacity"
        )
        return branch, report
    raise ValueError("Unsupported variant: %s" % variant)


def build_model(args, mode: str, device: torch.device):
    strict_loso = mode == "loso"
    if strict_loso:
        cfg = t32.Train32Config(
            name="train43_loso_descriptor_only",
            description="Train43 strict LOSO descriptor-only k=1 SC-MTP.",
            use_multik_gating=False,
            motif_kernels=(1,),
            use_low_tail_branch=True,
            use_high_tail_branch=True,
            use_gated_global_residual=True,
            use_global_context_in_motif_bank=False,
            descriptor_only_main_prob=1.0,
            descriptor_only_aux_weight=0.0,
            descriptor_consistency_weight=0.0,
            descriptor_noise_std=float(args.descriptor_noise_std),
            surface_id_dropout=1.0,
        )
        core = t32.Train32SCMTPModel(cfg).to(device)
        t32.initialize_from_train25b(core, device)
        train32_checkpoint = "Train25B initialization through Train32 helper; no all-surface Train32 checkpoint"
        surface_residual_weight = 0.0
    else:
        train32_path = resolve_train32_checkpoint(Path(args.train32_root), args.train32_variant)
        ckpt = torch.load(train32_path, map_location=device)
        cfg = config_from_train32_checkpoint(ckpt)
        core = t32.Train32SCMTPModel(cfg).to(device)
        state = ckpt.get("model", ckpt)
        missing, unexpected = core.load_state_dict(state, strict=False)
        if missing:
            print("[Train43][WARN] Train32 missing keys:", len(missing), missing[:8], flush=True)
        if unexpected:
            print("[Train43][WARN] Train32 unexpected keys:", len(unexpected), unexpected[:8], flush=True)
        train32_checkpoint = str(train32_path)
        surface_residual_weight = float(t32.SURFACE_RESIDUAL_WEIGHT)

    aux_branch, aux_report = build_aux_branch(args, args.variant)
    if aux_branch is not None:
        aux_branch = aux_branch.to(device)
    model = Train43Train32AuxModel(
        core=core,
        variant=args.variant,
        aux_branch=aux_branch,
        delta_bound=float(args.aux_delta_bound),
        surface_residual_weight=surface_residual_weight,
        tail_residual_weight=float(t32.TAIL_RESIDUAL_WEIGHT),
    ).to(device)
    aux_report["train32_checkpoint"] = train32_checkpoint
    aux_report["strict_loso"] = strict_loso
    aux_report["variant"] = args.variant
    return model, cfg, aux_report


def patch_runtime(args, mode: str) -> None:
    # Standard Train32 loader settings.
    t32.SEED = int(args.seed)
    t32.BATCH_SIZE = int(args.batch_size)
    t32.EVAL_BATCH_SIZE = int(args.eval_batch_size)
    t32.TRAIN_SAMPLES_PER_EPOCH = int(args.train_samples_per_epoch)
    t32.NUM_WORKERS = int(args.num_workers)
    t32.PIN_MEMORY = bool(args.pin_memory)

    # Strict LOSO loader settings.
    t33.SEED = int(args.seed)
    t33.BATCH_SIZE = int(args.batch_size)
    t33.EVAL_BATCH_SIZE = int(args.eval_batch_size)
    t33.TRAIN_SAMPLES_PER_EPOCH = int(args.train_samples_per_epoch_loso)
    t33.NUM_WORKERS = int(args.num_workers)
    t33.PIN_MEMORY = bool(args.pin_memory)
    t33.DESCRIPTOR_NOISE_STD = float(args.descriptor_noise_std)


def create_data(args, mode: str, heldout_surface: Optional[str]):
    patch_runtime(args, mode)
    if mode == "standard":
        train_df, val_df, test_df, surface_stats, train_loader, val_loader, test_loader = t32.create_loaders()
        return {
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "heldout_df": None,
            "surface_stats": surface_stats,
            "global_stats": None,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "test_loader": test_loader,
            "heldout_loader": None,
        }
    train_df, val_df, seen_test_df, heldout_df, global_stats, train_loader, val_loader, seen_test_loader, heldout_loader = t33.create_loso_loaders(heldout_surface)
    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": seen_test_df,
        "heldout_df": heldout_df,
        "surface_stats": None,
        "global_stats": global_stats,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": seen_test_loader,
        "heldout_loader": heldout_loader,
    }


def _nonempty(module) -> List[torch.nn.Parameter]:
    if module is None:
        return []
    return list(module.parameters())


def make_optimizer(model: Train43Train32AuxModel, args):
    core = model.core
    motif_params = []
    for m in [core.motif_bank, core.base_pooler, core.low_tail_pooler, core.high_tail_pooler, core.global_residual]:
        motif_params += _nonempty(m)
    predictor_params = []
    for m in [
        core.seq_proj, core.surface_proj, core.shared, core.global_head,
        core.surface_residual_head, core.low_tail_head, core.high_tail_head, core.tail_gate,
    ]:
        predictor_params += _nonempty(m)

    groups = [
        {"name": "core_seq_feature", "params": list(core.seq_feature_encoder.parameters()),
         "lr": args.lr_core_seq, "base_lr": args.lr_core_seq, "weight_decay": args.weight_decay},
        {"name": "core_surface", "params": list(core.surface_encoder.parameters()),
         "lr": args.lr_core_surface, "base_lr": args.lr_core_surface, "weight_decay": args.weight_decay},
        {"name": "core_motif", "params": motif_params,
         "lr": args.lr_core_motif, "base_lr": args.lr_core_motif, "weight_decay": args.weight_decay},
        {"name": "core_predictor", "params": predictor_params,
         "lr": args.lr_core_predictor, "base_lr": args.lr_core_predictor, "weight_decay": args.weight_decay},
    ]
    loaded, new = model.adapter_parameter_groups()
    if loaded:
        groups.append({
            "name": "aux_transferred", "params": loaded,
            "lr": args.lr_aux_transferred, "base_lr": args.lr_aux_transferred,
            "weight_decay": args.weight_decay,
        })
    if new:
        groups.append({
            "name": "aux_new", "params": new,
            "lr": args.lr_aux_new, "base_lr": args.lr_aux_new,
            "weight_decay": args.weight_decay,
        })
    return t32.make_adamw_optimizer(groups)


def set_optimizer_lrs(optimizer, phase) -> None:
    factor = float(phase.get("lr_factor", 1.0))
    for group in optimizer.param_groups:
        group["lr"] = float(group.get("base_lr", group["lr"])) * factor


def batch_to_device(batch, device):
    (
        h_seq, token_ids, token_mask, seq_feats, surface_idx, surface_family_idx,
        surface_expert_idx, surface_feats, surface_chem_feats, score_norm, score_raw,
    ) = batch
    return {
        "h_seq": h_seq.to(device),
        "token_ids": token_ids.to(device),
        "token_mask": token_mask.to(device),
        "seq_feats": seq_feats.to(device),
        "surface_idx": surface_idx.to(device),
        "surface_family_idx": surface_family_idx.to(device),
        "surface_feats": surface_feats.to(device),
        "surface_chem_feats": surface_chem_feats.to(device),
        "score_norm": score_norm.to(device),
        "score_raw": score_raw.to(device),
    }


def train43_loss(model, batch_inputs, target, surface_idx, phase, cfg, args, force_descriptor_only=False):
    disable_main = force_descriptor_only or (random.random() < float(cfg.descriptor_only_main_prob))
    pred, aux = model(
        batch_inputs["h_seq"], batch_inputs["token_ids"], batch_inputs["token_mask"],
        batch_inputs["seq_feats"], batch_inputs["surface_idx"],
        batch_inputs["surface_family_idx"], batch_inputs["surface_feats"],
        batch_inputs["surface_chem_feats"], disable_surface_id=disable_main, return_aux=True,
    )
    loss, parts = t32.base_supervised_loss(pred, target, surface_idx, phase)

    desc_loss = pred.new_tensor(0.0)
    consistency = pred.new_tensor(0.0)
    if not force_descriptor_only and (
        float(cfg.descriptor_only_aux_weight) > 0 or float(cfg.descriptor_consistency_weight) > 0
    ):
        pred_desc = model(
            batch_inputs["h_seq"], batch_inputs["token_ids"], batch_inputs["token_mask"],
            batch_inputs["seq_feats"], batch_inputs["surface_idx"],
            batch_inputs["surface_family_idx"], batch_inputs["surface_feats"],
            batch_inputs["surface_chem_feats"], disable_surface_id=True, return_aux=False,
        )
        desc_loss = F.mse_loss(pred_desc, target)
        consistency = F.mse_loss(pred_desc, pred.detach())
        loss = loss + float(cfg.descriptor_only_aux_weight) * desc_loss
        loss = loss + float(cfg.descriptor_consistency_weight) * consistency

    delta_l2 = aux["aux_delta"].pow(2).mean()
    gate_mean = aux["aux_gate"].mean()
    entropy = aux["aux_route_entropy"]
    orth = aux["aux_expert_orthogonality"]
    if model.has_aux:
        entropy_floor = F.relu(pred.new_tensor(float(args.route_entropy_floor)) - entropy)
        loss = (
            loss
            + float(args.aux_delta_l2) * delta_l2
            + float(args.route_entropy_weight) * entropy_floor
            + float(args.expert_orthogonality_weight) * orth
        )
    parts = dict(parts)
    parts.update({
        "descriptor_aux": desc_loss.detach(),
        "descriptor_consistency": consistency.detach(),
        "aux_delta_l2": delta_l2.detach(),
        "aux_gate_mean": gate_mean.detach(),
        "route_entropy": entropy.detach(),
        "expert_orthogonality": orth.detach(),
        "main_descriptor_only": pred.new_tensor(float(disable_main)),
    })
    return loss, parts, pred, aux


@torch.no_grad()
def evaluate_standard(model, loader, surface_stats, device, calibration=None):
    return t32.evaluate_model(model, loader, surface_stats, device, calibration=calibration)


@torch.no_grad()
def evaluate_loso(model, loader, global_stats, device, affine=None):
    return t33.evaluate(model, loader, global_stats, device, affine=affine)


def prediction_df_standard(base_df, pred, pred_raw):
    cols = ["Sequence", "surface", "Score"] + [c for c in t19.base.SURFACE_FEATURE_COLUMNS if c in base_df.columns]
    out = base_df[cols].copy().reset_index(drop=True)
    out["predicted_score"] = pred_raw
    out["predicted_score_norm"] = pred["pred_norm"]
    return out


def prediction_df_loso(base_df, pred, pred_raw):
    cols = ["Sequence", "surface", "Score"] + [c for c in t19.base.SURFACE_FEATURE_COLUMNS if c in base_df.columns]
    out = base_df[cols].copy().reset_index(drop=True)
    out["predicted_score"] = pred_raw
    out["predicted_score_norm"] = pred["pred_norm"]
    return out


def run_dir(args, mode: str, heldout_surface: Optional[str]) -> Path:
    root = Path(args.out_root) / args.variant / ("seed_%d" % args.seed)
    return root / ("standard" if mode == "standard" else "LOSO_%s" % heldout_surface)


def final_file(mode: str) -> str:
    return "full_test_overall_metrics_calibrated.csv" if mode == "standard" else "heldout_test_metrics_calibrated.csv"


def phase_params(epoch: int, epochs: int):
    # Continue a strong Train32 checkpoint gently; later epochs emphasize tail stability.
    if epoch <= int(epochs * 0.55):
        return {"phase": "adapter_warm_transfer", "lr_factor": 1.0,
                "tail_alpha": 0.0, "tail_max": 1.0, "bin_weight": 0.0,
                "high_tail_weight": 0.0, "selection_tail_weight": 0.0}
    if epoch <= int(epochs * 0.85):
        return {"phase": "joint_finetune", "lr_factor": 0.55,
                "tail_alpha": 0.05, "tail_max": 1.30, "bin_weight": 0.015,
                "high_tail_weight": 0.003, "selection_tail_weight": 0.010}
    return {"phase": "stabilization", "lr_factor": 0.25,
            "tail_alpha": 0.015, "tail_max": 1.12, "bin_weight": 0.004,
            "high_tail_weight": 0.0, "selection_tail_weight": 0.006}


def train_one(args, mode: str, heldout_surface: Optional[str] = None):
    set_seed(int(args.seed) + (SURFACES.index(heldout_surface) * 100 if heldout_surface in SURFACES else 0))
    device = get_device(args.force_cpu)
    out_dir = run_dir(args, mode, heldout_surface)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / final_file(mode)
    if done.exists() and not args.force:
        print("[Train43] Complete output exists; skipping:", done, flush=True)
        return "complete"

    data = create_data(args, mode, heldout_surface)
    model, cfg, aux_report = build_model(args, mode, device)
    write_json_report(aux_report, out_dir / "aux_transfer_report.json")

    if int(args.freeze_epochs) > 0:
        frozen_count = model.set_loaded_adapter_trainable(False)
    else:
        frozen_count = model.set_loaded_adapter_trainable(True)
    aux_report["initial_frozen_parameter_count"] = int(frozen_count)
    write_json_report(aux_report, out_dir / "aux_transfer_report.json")

    optimizer = make_optimizer(model, args)
    use_amp = bool(device.type == "cuda" and not args.no_amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_path = out_dir / "best_train43_model.pt"
    last_path = out_dir / "last_train43_model.pt"
    history_path = out_dir / "train43_history.csv"

    start_epoch = 1
    best_score = -float("inf")
    history = []
    if last_path.exists() and not args.force:
        last = torch.load(last_path, map_location=device)
        model.load_state_dict(last["model"], strict=True)
        optimizer.load_state_dict(last["optimizer"])
        if last.get("scaler") is not None:
            try:
                scaler.load_state_dict(last["scaler"])
            except Exception as exc:
                print("[Train43][WARN] could not restore AMP scaler:", exc, flush=True)
        start_epoch = int(last.get("epoch", 0)) + 1
        best_score = float(last.get("best_selection_score", best_score))
        history = list(last.get("history", []))
        print("[Train43] Resuming from epoch", start_epoch, flush=True)

    config_payload = vars(args).copy()
    config_payload.update({
        "mode": mode,
        "heldout_surface": heldout_surface,
        "train32_config": asdict(cfg),
        "selection_uses_heldout": False,
        "adapter_function_at_initialization": "exact Train32 due zero-initialized bounded residual",
    })
    (out_dir / "train43_config.json").write_text(json.dumps(config_payload, indent=2, default=str))

    end_epoch = min(int(args.epochs), start_epoch + int(args.max_epochs_per_run) - 1)
    print("\n===== Train43 %s %s epochs %d-%d/%d =====" % (
        args.variant, mode if mode == "standard" else "LOSO_%s" % heldout_surface,
        start_epoch, end_epoch, args.epochs), flush=True)

    for epoch in range(start_epoch, end_epoch + 1):
        transferred_trainable = epoch > int(args.freeze_epochs)
        model.set_loaded_adapter_trainable(transferred_trainable)
        phase = phase_params(epoch, int(args.epochs))
        set_optimizer_lrs(optimizer, phase)
        model.train()
        total_loss = 0.0
        seen = 0
        part_sums: Dict[str, float] = {}

        for batch_idx, batch in enumerate(data["train_loader"]):
            bi = batch_to_device(batch, device)
            # Apply the same descriptor perturbation across all variants.
            if mode == "standard":
                sf, sc = t32.perturb_surface_descriptors(
                    bi["surface_feats"], bi["surface_chem_feats"], cfg, training=True
                )
            else:
                sf, sc = t33.perturb_descriptors(bi["surface_feats"], bi["surface_chem_feats"])
            bi["surface_feats"] = sf
            bi["surface_chem_feats"] = sc

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss, parts, _, _ = train43_loss(
                    model,
                    bi,
                    bi["score_norm"],
                    bi["surface_idx"],
                    phase,
                    cfg,
                    args,
                    force_descriptor_only=(mode == "loso"),
                )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss at epoch=%d batch=%d" % (epoch, batch_idx))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()

            n = int(bi["h_seq"].size(0))
            total_loss += float(loss.detach().cpu()) * n
            seen += n
            for key, value in parts.items():
                try:
                    part_sums[key] = part_sums.get(key, 0.0) + float(value.detach().cpu()) * n
                except Exception:
                    pass
            if (batch_idx + 1) % int(args.log_every) == 0:
                print(
                    "[%s] epoch=%03d batch=%05d loss=%.5f delta=%.5f gate=%.4f routeH=%.4f" % (
                        args.variant, epoch, batch_idx + 1, float(loss.detach().cpu()),
                        float(parts["aux_delta_l2"]), float(parts["aux_gate_mean"]),
                        float(parts["route_entropy"])), flush=True,
                )
            if int(args.max_train_batches) > 0 and (batch_idx + 1) >= int(args.max_train_batches):
                break

        train_loss = total_loss / max(seen, 1)
        if mode == "standard":
            val_overall, val_surface, val_bins, _, _ = evaluate_standard(
                model, data["val_loader"], data["surface_stats"], device
            )
            score = t32.selection_score(val_overall, val_surface, val_bins, phase)
            val_r2 = float(val_overall["R2"])
            val_rmse = float(val_overall["RMSE"])
            val_macro = float(val_surface["R2"].mean())
            val_tail = float(t32.tail_rmse(val_bins))
        else:
            val_metrics, val_bins, _, _ = evaluate_loso(
                model, data["val_loader"], data["global_stats"], device
            )
            score = t33.selection_score(val_metrics, val_bins)
            val_r2 = float(val_metrics["R2"])
            val_rmse = float(val_metrics["RMSE"])
            val_macro = float("nan")
            val_tail = float(t33.tail_rmse(val_bins))

        row = {
            "epoch": epoch,
            "phase": phase["phase"],
            "transferred_adapter_trainable": bool(transferred_trainable),
            "train_loss": train_loss,
            "val_R2": val_r2,
            "val_RMSE": val_rmse,
            "val_macro_surface_R2": val_macro,
            "val_tail_RMSE": val_tail,
            "selection_score": float(score),
        }
        for key, total in part_sums.items():
            row[key] = total / max(seen, 1)
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(pd.DataFrame([row]).round(6).to_string(index=False), flush=True)

        if score > best_score:
            best_score = float(score)
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "variant": args.variant,
                "mode": mode,
                "heldout_surface": heldout_surface,
                "best_selection_score": best_score,
                "train32_config": asdict(cfg),
                "args": vars(args),
                "aux_transfer_report": aux_report,
                "val_metrics": row,
            }, best_path)
            print("[Train43] Saved new best checkpoint; score=%.6f" % best_score, flush=True)

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if use_amp else None,
            "history": history,
            "best_selection_score": best_score,
            "variant": args.variant,
            "mode": mode,
            "heldout_surface": heldout_surface,
            "train32_config": asdict(cfg),
            "args": vars(args),
            "aux_transfer_report": aux_report,
        }, last_path)

    if end_epoch < int(args.epochs):
        print("[Train43] Clean pause at epoch %d; rerun to continue." % end_epoch, flush=True)
        return "partial"

    final_evaluate(args, mode, heldout_surface, model, cfg, best_path, data, device, out_dir)
    return "complete"


def final_evaluate(args, mode, heldout_surface, model, cfg, best_path, data, device, out_dir):
    best = torch.load(best_path, map_location=device)
    model.load_state_dict(best["model"], strict=True)
    model.eval()

    if mode == "standard":
        val_overall, val_surface, val_bins, val_pred, val_raw = evaluate_standard(
            model, data["val_loader"], data["surface_stats"], device
        )
        calibration = t32.fit_surface_affine_calibration(
            val_pred["pred_norm"], val_pred["score_norm"], val_pred["surface_idx"]
        )
        test_uncal, surf_uncal, bins_uncal, test_pred, raw_uncal = evaluate_standard(
            model, data["test_loader"], data["surface_stats"], device
        )
        test_cal, surf_cal, bins_cal, test_pred2, raw_cal = evaluate_standard(
            model, data["test_loader"], data["surface_stats"], device, calibration=calibration
        )
        pd.DataFrame([val_overall]).to_csv(out_dir / "val_overall_metrics_uncalibrated.csv", index=False)
        pd.DataFrame([test_uncal]).to_csv(out_dir / "full_test_overall_metrics_uncalibrated.csv", index=False)
        pd.DataFrame([test_cal]).to_csv(out_dir / "full_test_overall_metrics_calibrated.csv", index=False)
        surf_uncal.to_csv(out_dir / "full_test_surface_metrics_uncalibrated.csv", index=False)
        surf_cal.to_csv(out_dir / "full_test_surface_metrics_calibrated.csv", index=False)
        bins_uncal.to_csv(out_dir / "full_test_score_bin_diagnostics_uncalibrated.csv", index=False)
        bins_cal.to_csv(out_dir / "full_test_score_bin_diagnostics_calibrated.csv", index=False)
        pd.DataFrame([{"surface_idx": k, **v} for k, v in calibration.items()]).to_csv(
            out_dir / "surface_affine_calibration.csv", index=False
        )
        prediction_df_standard(data["test_df"], test_pred2, raw_cal).to_csv(
            out_dir / "full_test_predictions_calibrated.csv", index=False
        )
        tail_rmse = t32.tail_rmse(bins_cal)
        aggregate = {
            **test_cal,
            "macro_surface_R2": float(surf_cal["R2"].mean()),
            "worst_surface_R2": float(surf_cal["R2"].min()),
            "tail_RMSE": float(tail_rmse),
        }
        pd.DataFrame([aggregate]).to_csv(out_dir / "train43_standard_aggregate.csv", index=False)
        best["surface_affine_calibration"] = calibration
        best["test_metrics_calibrated"] = aggregate
    else:
        val_metrics, val_bins, val_pred, val_raw = evaluate_loso(
            model, data["val_loader"], data["global_stats"], device
        )
        affine = t33.fit_global_affine(val_pred["pred_norm"], val_pred["score_norm"])
        seen_uncal, seen_bins_u, seen_pred, seen_raw_u = evaluate_loso(
            model, data["test_loader"], data["global_stats"], device
        )
        seen_cal, seen_bins_c, seen_pred2, seen_raw_c = evaluate_loso(
            model, data["test_loader"], data["global_stats"], device, affine=affine
        )
        held_uncal, held_bins_u, held_pred, held_raw_u = evaluate_loso(
            model, data["heldout_loader"], data["global_stats"], device
        )
        held_cal, held_bins_c, held_pred2, held_raw_c = evaluate_loso(
            model, data["heldout_loader"], data["global_stats"], device, affine=affine
        )
        pd.DataFrame([seen_uncal]).to_csv(out_dir / "seen_test_metrics_uncalibrated.csv", index=False)
        pd.DataFrame([seen_cal]).to_csv(out_dir / "seen_test_metrics_calibrated.csv", index=False)
        pd.DataFrame([held_uncal]).to_csv(out_dir / "heldout_test_metrics_uncalibrated.csv", index=False)
        pd.DataFrame([held_cal]).to_csv(out_dir / "heldout_test_metrics_calibrated.csv", index=False)
        held_bins_c.to_csv(out_dir / "heldout_score_bins_calibrated.csv", index=False)
        pd.DataFrame([affine]).to_csv(out_dir / "global_affine_calibration.csv", index=False)
        prediction_df_loso(data["heldout_df"], held_pred2, held_raw_c).to_csv(
            out_dir / ("predicted_scores_LOSO_%s.csv" % heldout_surface), index=False
        )
        best["global_affine_calibration"] = affine
        best["seen_metrics_calibrated"] = seen_cal
        best["heldout_metrics_calibrated"] = held_cal

    torch.save(best, out_dir / "best_train43_model_calibrated.pt")
    print("[Train43] Final evaluation complete:", out_dir, flush=True)


def inspect_only(args):
    device = get_device(True)
    model, cfg, report = build_model(args, "standard", device)
    report["total_model_parameters"] = int(sum(p.numel() for p in model.parameters()))
    report["trainable_model_parameters"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(json.dumps(report, indent=2, default=str))
    if args.inspect_report:
        write_json_report(report, args.inspect_report)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, default="train32_baseline")
    p.add_argument("--mode", choices=["standard", "loso", "all_loso"], default="standard")
    p.add_argument("--heldout_surface", choices=SURFACES, default="PVC")
    p.add_argument("--out_root", default="seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream")
    p.add_argument("--train32_root", default="seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp")
    p.add_argument("--train32_variant", default="k1_default")
    p.add_argument("--legacy_v1_checkpoint", default="")
    p.add_argument("--full_v2_checkpoint", default="")
    p.add_argument("--tier_ab_v2_checkpoint", default="")
    p.add_argument("--surface_atlas_v2", default=str(THIS_DIR.parent / "data" / "surface_atlas_v2.csv"))

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--max_epochs_per_run", type=int, default=10)
    p.add_argument("--freeze_epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--eval_batch_size", type=int, default=1024)
    p.add_argument("--train_samples_per_epoch", type=int, default=900000)
    p.add_argument("--train_samples_per_epoch_loso", type=int, default=700000)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--pin_memory", action="store_true")
    p.add_argument("--log_every", type=int, default=300)
    p.add_argument("--max_train_batches", type=int, default=0)

    p.add_argument("--lr_core_seq", type=float, default=1.5e-5)
    p.add_argument("--lr_core_surface", type=float, default=1.5e-5)
    p.add_argument("--lr_core_motif", type=float, default=2.5e-5)
    p.add_argument("--lr_core_predictor", type=float, default=2.5e-5)
    p.add_argument("--lr_aux_transferred", type=float, default=4.0e-6)
    p.add_argument("--lr_aux_new", type=float, default=4.0e-5)
    p.add_argument("--weight_decay", type=float, default=5e-5)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--descriptor_noise_std", type=float, default=0.02)

    p.add_argument("--aux_delta_bound", type=float, default=0.30)
    p.add_argument("--aux_delta_l2", type=float, default=0.010)
    p.add_argument("--route_entropy_weight", type=float, default=0.001)
    p.add_argument("--route_entropy_floor", type=float, default=1.20)
    p.add_argument("--expert_orthogonality_weight", type=float, default=0.0005)

    p.add_argument("--no_amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    p.add_argument("--force_cpu", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--inspect_only", action="store_true")
    p.add_argument("--inspect_report", default="")
    return p


def main():
    args = parser().parse_args()
    if args.inspect_only:
        inspect_only(args)
        return
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    if args.mode == "standard":
        train_one(args, "standard", None)
    elif args.mode == "loso":
        train_one(args, "loso", args.heldout_surface)
    else:
        for surface in SURFACES:
            status = train_one(args, "loso", surface)
            if status != "complete":
                print("[Train43] LOSO %s paused; rerun to continue before next surface." % surface)
                return


if __name__ == "__main__":
    main()
