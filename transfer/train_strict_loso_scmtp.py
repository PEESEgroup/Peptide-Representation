"""
Train33: Leave-one-surface-out (LOSO) descriptor-only SC-MTP.

Purpose
-------
Train32 improved current known-surface performance, but sanity controls showed that surface
descriptors and surface identity are nearly redundant for the six known surfaces. Train33 tests
target withholding at the downstream stage. The upstream encoder has seen all six polymers.
See evaluate_downstream.py for the separate Train34B/35A analyses.

Key design choices
------------------
1. Hold out one surface entirely from training.
2. Train on the remaining five surfaces.
3. Use global score normalization from the training surfaces, not held-out surface statistics.
4. Disable surface ID and family embeddings during training and inference, forcing the model
   to use Real-5D + polymer chemistry descriptors.
5. Use the Train32 k=1 SC-MTP architecture with gated global residual and low/high-tail branches.

Run
---
Train one held-out surface:
    python train_sequence_surface_baseline33_loso_descriptor_scmtp.py --heldout_surface PVC

Train all six LOSO folds:
    python train_sequence_surface_baseline33_loso_descriptor_scmtp.py --heldout_surface all

Summarize:
    python train_sequence_surface_baseline33_loso_descriptor_scmtp.py --summary
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import train_sequence_surface_baseline19_cached_ablation as t19
import train_sequence_surface_baseline30_sc_motif_tail_pooling as t30
import train_sequence_surface_baseline32_descriptor_aware_scmtp as t32

# Strict LOSO: disable surface-specific residual shortcuts. Held-out surfaces should
# be predicted from descriptors and sequence, not from learned surface-ID residual rows.
t32.SURFACE_RESIDUAL_WEIGHT = 0.0


SAVE_ROOT = Path("seq2surface_runs_transf_6suf_real5d_train33_loso_descriptor_scmtp")
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]

SEED = 42
FORCE_CPU = False
NUM_WORKERS = 0
PIN_MEMORY = False

MAX_SEQ_LEN = 32
EPOCHS = 90
MAX_EPOCHS_PER_RUN = 10

BATCH_SIZE = 512
EVAL_BATCH_SIZE = 4096
TRAIN_SAMPLES_PER_EPOCH = 700_000
SURFACE_SAMPLER_ALPHA = 0.10

LOG_EVERY = 300
EVAL_EVERY = 2
TEST_EVERY = 10

WEIGHT_DECAY = 5e-5
GRAD_CLIP_NORM = 1.0

LR_SEQ_FEATURE = 4e-5
LR_SURFACE = 5e-5
LR_MOTIF = 7e-5
LR_PREDICTOR = 7e-5

MACRO_SURFACE_LOSS_WEIGHT = 0.04
TAIL_RESIDUAL_WEIGHT = t32.TAIL_RESIDUAL_WEIGHT

# Descriptor-only LOSO: force descriptor path.
DESCRIPTOR_NOISE_STD = 0.020
CHEM_DESCRIPTOR_DROPOUT = 0.05


# =========================
# Utilities
# =========================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    device = torch.device("cpu" if FORCE_CPU or not torch.cuda.is_available() else "cuda")
    print("Using device:", device)
    if device.type == "cuda":
        print("CUDA device:", torch.cuda.get_device_name(0))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
    return device


def make_adamw_optimizer(param_groups):
    try:
        return torch.optim.AdamW(param_groups, foreach=False, fused=False)
    except TypeError:
        try:
            return torch.optim.AdamW(param_groups, foreach=False)
        except TypeError:
            return torch.optim.AdamW(param_groups)


def fold_dir(surface: str) -> Path:
    return SAVE_ROOT / f"LOSO_{surface}"


def phase_params(epoch: int):
    if epoch <= int(EPOCHS * 0.60):
        return {
            "phase": "descriptor_transfer_learning",
            "lr_factor": 1.00,
            "tail_alpha": 0.00,
            "tail_max": 1.00,
            "bin_weight": 0.000,
            "high_tail_weight": 0.000,
            "selection_tail_weight": 0.000,
        }
    if epoch <= int(EPOCHS * 0.88):
        return {
            "phase": "tail_tuning",
            "lr_factor": 0.65,
            "tail_alpha": 0.06,
            "tail_max": 1.35,
            "bin_weight": 0.020,
            "high_tail_weight": 0.004,
            "selection_tail_weight": 0.015,
        }
    return {
        "phase": "final_stabilization",
        "lr_factor": 0.35,
        "tail_alpha": 0.020,
        "tail_max": 1.15,
        "bin_weight": 0.005,
        "high_tail_weight": 0.000,
        "selection_tail_weight": 0.010,
    }


def set_optimizer_lrs(optimizer, phase):
    for group in optimizer.param_groups:
        group["lr"] = float(group.get("base_lr", group["lr"])) * float(phase["lr_factor"])


def load_full_dataframe():
    data_path = t19.base.resolve_data_path()
    print("Using data:", data_path)
    df = pd.read_csv(
        data_path,
        usecols=["Sequence", "surface", "Score"] + t19.base.SURFACE_FEATURE_COLUMNS,
        dtype={col: "float32" for col in ["Score"] + t19.base.SURFACE_FEATURE_COLUMNS},
    )
    df = t19.base.clean_dataframe(df)
    df["Sequence"] = df["Sequence"].astype(str).str.upper()
    df["surface"] = df["surface"].astype(str).str.upper()
    return df


def add_global_normalized_score(df: pd.DataFrame, mean: float, std: float):
    out = df.copy()
    out["Score_norm"] = ((out["Score"].astype(float) - float(mean)) / float(std)).astype(np.float32)
    return out


def prepare_loso_data(heldout_surface: str):
    df = load_full_dataframe()
    heldout_surface = heldout_surface.upper()
    trainval_df = df[df["surface"] != heldout_surface].copy().reset_index(drop=True)
    heldout_df = df[df["surface"] == heldout_surface].copy().reset_index(drop=True)

    if len(heldout_df) == 0:
        raise ValueError(f"No rows found for held-out surface {heldout_surface}")

    # Sequence-disjoint split among the training surfaces only.
    train_df, val_df, seen_test_df, train_seqs, val_seqs, seen_test_seqs = t19.base.grouped_split_by_sequence(trainval_df, SEED)

    global_mean = float(train_df["Score"].mean())
    global_std = float(train_df["Score"].std())
    if global_std < 1e-8:
        global_std = 1.0
    global_stats = {"mean": global_mean, "std": global_std}

    train_df = add_global_normalized_score(train_df, global_mean, global_std)
    val_df = add_global_normalized_score(val_df, global_mean, global_std)
    seen_test_df = add_global_normalized_score(seen_test_df, global_mean, global_std)
    heldout_df = add_global_normalized_score(heldout_df, global_mean, global_std)

    print(f"[LOSO {heldout_surface}] rows train/val/seen_test/heldout:", len(train_df), len(val_df), len(seen_test_df), len(heldout_df))
    print(f"[LOSO {heldout_surface}] global train mean/std:", global_mean, global_std)
    print("[LOSO] train surface counts:")
    print(train_df.groupby("surface").size())

    del df, trainval_df, train_seqs, val_seqs, seen_test_seqs
    gc.collect()
    return train_df, val_df, seen_test_df, heldout_df, global_stats


def create_loso_loaders(heldout_surface: str):
    train_df, val_df, seen_test_df, heldout_df, global_stats = prepare_loso_data(heldout_surface)
    _, seq_to_id, embeddings = t19.load_cache(t19.CACHE_DIR)

    train_dataset = t30.CachedMotifSurfaceDataset(train_df, seq_to_id, embeddings, max_len=MAX_SEQ_LEN)
    val_dataset = t30.CachedMotifSurfaceDataset(val_df, seq_to_id, embeddings, max_len=MAX_SEQ_LEN)
    seen_test_dataset = t30.CachedMotifSurfaceDataset(seen_test_df, seq_to_id, embeddings, max_len=MAX_SEQ_LEN)
    heldout_dataset = t30.CachedMotifSurfaceDataset(heldout_df, seq_to_id, embeddings, max_len=MAX_SEQ_LEN)

    train_sampler = t19.build_surface_sampler(train_df, SURFACE_SAMPLER_ALPHA, TRAIN_SAMPLES_PER_EPOCH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    seen_test_loader = DataLoader(seen_test_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    heldout_loader = DataLoader(heldout_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    return train_df, val_df, seen_test_df, heldout_df, global_stats, train_loader, val_loader, seen_test_loader, heldout_loader


def denorm_global(pred_norm: np.ndarray, global_stats: dict):
    return pred_norm.astype(np.float32) * float(global_stats["std"]) + float(global_stats["mean"])


def compute_metrics(pred_norm, score_norm, score_raw, global_stats):
    pred_raw = denorm_global(pred_norm, global_stats)
    err = pred_raw - score_raw
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((score_raw - score_raw.mean()) ** 2))
    return {
        "N": int(len(score_raw)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "Mean_Residual": float(np.mean(err)),
        "Median_Abs_Error": float(np.median(np.abs(err))),
    }, pred_raw


def score_bin_diagnostics(score_raw, pred_raw, out_path: Optional[Path] = None):
    df = pd.DataFrame({"score_raw": score_raw, "pred_raw": pred_raw})
    df["residual"] = df["pred_raw"] - df["score_raw"]
    df["abs_error"] = np.abs(df["residual"])
    df["score_bin"] = pd.qcut(df["score_raw"], q=10, duplicates="drop")
    rows = []
    for i, (b, sub) in enumerate(df.groupby("score_bin", observed=True)):
        rows.append({
            "bin_id": int(i + 1),
            "score_bin": str(b),
            "N": int(len(sub)),
            "true_mean": float(sub["score_raw"].mean()),
            "pred_mean": float(sub["pred_raw"].mean()),
            "mean_residual": float(sub["residual"].mean()),
            "mae": float(sub["abs_error"].mean()),
            "rmse": float(np.sqrt(np.mean(sub["residual"].to_numpy(dtype=np.float64) ** 2))),
        })
    out = pd.DataFrame(rows)
    if out_path is not None:
        out.to_csv(out_path, index=False)
    return out


def tail_rmse(bin_df: pd.DataFrame):
    if bin_df is None or len(bin_df) < 2:
        return float("nan")
    return float(np.mean([bin_df.iloc[0]["rmse"], bin_df.iloc[-1]["rmse"]]))


def macro_surface_loss(per_loss: torch.Tensor, surface_idx: torch.Tensor):
    losses = []
    for s in torch.unique(surface_idx):
        mask = surface_idx == s
        if mask.any():
            losses.append(per_loss[mask].mean())
    if len(losses) == 0:
        return per_loss.mean()
    return torch.stack(losses).mean()


def training_loss(pred, target, surface_idx, phase):
    per = (pred - target) ** 2
    if phase["tail_alpha"] > 0:
        w = 1.0 + float(phase["tail_alpha"]) * torch.abs(target)
        w = torch.clamp(w, 1.0, float(phase["tail_max"]))
    else:
        w = torch.ones_like(target)

    global_loss = (per * w).sum() / w.sum().clamp_min(1e-8)
    macro_loss = macro_surface_loss(per * w, surface_idx)
    loss = global_loss + MACRO_SURFACE_LOSS_WEIGHT * macro_loss

    if phase["bin_weight"] > 0:
        # simple bin macro in normalized space
        edges = torch.tensor([-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3], dtype=target.dtype, device=target.device)
        bin_ids = torch.bucketize(target.detach(), edges)
        bl = []
        for b in torch.unique(bin_ids):
            m = bin_ids == b
            if m.any():
                bl.append((per[m] * w[m]).mean())
        if bl:
            bin_loss = torch.stack(bl).mean()
            loss = (1.0 - float(phase["bin_weight"])) * loss + float(phase["bin_weight"]) * bin_loss

    high_loss = pred.new_tensor(0.0)
    if phase["high_tail_weight"] > 0:
        high_mask = target > 1.0
        if high_mask.any():
            high_loss = torch.mean(F.relu(target[high_mask] - pred[high_mask]) ** 2)
            loss = loss + float(phase["high_tail_weight"]) * high_loss

    return loss, {
        "global": global_loss.detach(),
        "macro": macro_loss.detach(),
        "high_tail": high_loss.detach(),
    }


def perturb_descriptors(surface_feats, surface_chem_feats):
    out_feats = surface_feats + torch.randn_like(surface_feats) * DESCRIPTOR_NOISE_STD
    out_feats = torch.clamp(out_feats, -0.25, 1.25)
    if CHEM_DESCRIPTOR_DROPOUT > 0:
        keep = (torch.rand_like(surface_chem_feats) > CHEM_DESCRIPTOR_DROPOUT).float()
        out_chem = surface_chem_feats * keep
    else:
        out_chem = surface_chem_feats
    return out_feats, out_chem


def create_model(device):
    cfg = t32.Train32Config(
        name="loso_descriptor_only",
        description="Train33 LOSO descriptor-only k=1 SC-MTP with global normalization.",
        use_multik_gating=False,
        motif_kernels=(1,),
        use_gated_global_residual=True,
        use_global_context_in_motif_bank=False,
        descriptor_only_main_prob=1.0,
        descriptor_only_aux_weight=0.0,
        descriptor_consistency_weight=0.0,
        descriptor_noise_std=DESCRIPTOR_NOISE_STD,
        surface_id_dropout=1.0,
    )
    model = t32.Train32SCMTPModel(cfg).to(device)
    t32.initialize_from_train25b(model, device)
    return model, cfg


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    pred_list, score_norm_list, score_raw_list, surface_idx_list = [], [], [], []
    for batch in loader:
        (
            h_seq, token_ids, token_mask, seq_feats, surface_idx, surface_family_idx,
            surface_expert_idx, surface_feats, surface_chem_feats, score_norm, score_raw
        ) = batch

        h_seq = h_seq.to(device)
        token_ids = token_ids.to(device)
        token_mask = token_mask.to(device)
        seq_feats = seq_feats.to(device)
        surface_idx_t = surface_idx.to(device)
        surface_family_idx_t = surface_family_idx.to(device)
        surface_feats = surface_feats.to(device)
        surface_chem_feats = surface_chem_feats.to(device)

        pred = model(
            h_seq,
            token_ids,
            token_mask,
            seq_feats,
            surface_idx_t,
            surface_family_idx_t,
            surface_feats,
            surface_chem_feats,
            disable_surface_id=True,
            return_aux=False,
        )

        pred_list.append(pred.detach().cpu().numpy().astype(np.float32))
        score_norm_list.append(score_norm.numpy().astype(np.float32))
        score_raw_list.append(score_raw.numpy().astype(np.float32))
        surface_idx_list.append(surface_idx.numpy().astype(np.int64))
    return {
        "pred_norm": np.concatenate(pred_list),
        "score_norm": np.concatenate(score_norm_list),
        "score_raw": np.concatenate(score_raw_list),
        "surface_idx": np.concatenate(surface_idx_list),
    }


def evaluate(model, loader, global_stats, device, affine=None):
    pred = collect_predictions(model, loader, device)
    pred_norm = pred["pred_norm"]
    if affine is not None:
        pred_norm = pred_norm * float(affine["scale"]) + float(affine["bias"])
    metrics, pred_raw = compute_metrics(pred_norm, pred["score_norm"], pred["score_raw"], global_stats)
    bins = score_bin_diagnostics(pred["score_raw"], pred_raw)
    return metrics, bins, pred, pred_raw


def fit_global_affine(pred_norm, target_norm):
    x = pred_norm.astype(np.float64)
    y = target_norm.astype(np.float64)
    xm, ym = x.mean(), y.mean()
    var = np.mean((x - xm) ** 2)
    cov = np.mean((x - xm) * (y - ym))
    scale = cov / (var + 1e-3)
    bias = ym - scale * xm
    return {"scale": float(np.clip(scale, 0.85, 1.15)), "bias": float(np.clip(bias, -0.30, 0.30))}


def selection_score(metrics, bins):
    return float(metrics["R2"]) - 0.015 * tail_rmse(bins) / 10.0


def train_loso_fold(heldout_surface: str):
    heldout_surface = heldout_surface.upper()
    if heldout_surface not in SURFACES:
        raise ValueError(f"Unknown heldout_surface={heldout_surface}")

    set_seed(SEED + SURFACES.index(heldout_surface) * 100)
    device = get_device()
    out_dir = fold_dir(heldout_surface)
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "heldout_test_metrics_calibrated.csv").exists():
        print(f"[Train33 LOSO {heldout_surface}] Final metrics already exist. Skipping.")
        return "complete"

    train_df, val_df, seen_test_df, heldout_df, global_stats, train_loader, val_loader, seen_test_loader, heldout_loader = create_loso_loaders(heldout_surface)
    model, cfg = create_model(device)

    optimizer = make_adamw_optimizer([
        {"params": list(model.seq_feature_encoder.parameters()), "lr": t32.LR_SEQ_FEATURE if hasattr(t32, "LR_SEQ_FEATURE") else LR_SEQ_FEATURE, "base_lr": LR_SEQ_FEATURE, "weight_decay": WEIGHT_DECAY},
        {"params": list(model.surface_encoder.parameters()), "lr": LR_SURFACE, "base_lr": LR_SURFACE, "weight_decay": WEIGHT_DECAY},
        {"params": list(model.motif_bank.parameters()) + list(model.base_pooler.parameters()) +
                   list(model.low_tail_pooler.parameters()) + list(model.high_tail_pooler.parameters()) +
                   list(model.global_residual.parameters()),
         "lr": LR_MOTIF, "base_lr": LR_MOTIF, "weight_decay": WEIGHT_DECAY},
        {"params": list(model.seq_proj.parameters()) + list(model.surface_proj.parameters()) + list(model.shared.parameters()) +
                   list(model.global_head.parameters()) + list(model.surface_residual_head.parameters()) +
                   list(model.low_tail_head.parameters()) + list(model.high_tail_head.parameters()) +
                   list(model.tail_gate.parameters()),
         "lr": LR_PREDICTOR, "base_lr": LR_PREDICTOR, "weight_decay": WEIGHT_DECAY},
    ])

    best_path = out_dir / "best_loso_model.pt"
    best_cal_path = out_dir / "best_loso_model_calibrated.pt"
    last_path = out_dir / "last_loso_model.pt"

    start_epoch = 1
    best_score = -float("inf")
    history = {
        "epoch": [],
        "phase": [],
        "train_loss": [],
        "val_R2": [],
        "val_RMSE": [],
        "seen_test_R2": [],
        "heldout_R2": [],
        "heldout_RMSE": [],
        "selection_score": [],
    }

    if last_path.exists():
        print(f"[Train33 LOSO {heldout_surface}] Resuming {last_path}")
        last = torch.load(last_path, map_location=device)
        model.load_state_dict(last["model"])
        if last.get("optimizer") is not None:
            optimizer.load_state_dict(last["optimizer"])
        start_epoch = int(last.get("epoch", 0)) + 1
        best_score = float(last.get("best_selection_score", best_score))
        history = last.get("history", history)

    with open(out_dir / "loso_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "heldout_surface": heldout_surface,
            "global_stats": global_stats,
            "train32_config": asdict(cfg),
            "epochs": EPOCHS,
            "max_epochs_per_run": MAX_EPOCHS_PER_RUN,
            "normalization": "global_train_mean_std_from_training_surfaces",
            "surface_id_usage": "disabled_for_training_and_inference",
        }, f, indent=2)

    end_epoch = min(EPOCHS, start_epoch + MAX_EPOCHS_PER_RUN - 1)
    print(f"\n===== Train33 LOSO {heldout_surface}: epochs {start_epoch}-{end_epoch}/{EPOCHS} =====")

    for epoch in range(start_epoch, end_epoch + 1):
        phase = phase_params(epoch)
        set_optimizer_lrs(optimizer, phase)
        model.train()
        running, seen = 0.0, 0

        for batch_idx, batch in enumerate(train_loader):
            (
                h_seq, token_ids, token_mask, seq_feats, surface_idx, surface_family_idx,
                surface_expert_idx, surface_feats, surface_chem_feats, score_norm, score_raw
            ) = batch

            h_seq = h_seq.to(device)
            token_ids = token_ids.to(device)
            token_mask = token_mask.to(device)
            seq_feats = seq_feats.to(device)
            surface_idx = surface_idx.to(device)
            surface_family_idx = surface_family_idx.to(device)
            surface_feats = surface_feats.to(device)
            surface_chem_feats = surface_chem_feats.to(device)
            score_norm = score_norm.to(device)

            surface_feats_aug, surface_chem_aug = perturb_descriptors(surface_feats, surface_chem_feats)

            optimizer.zero_grad(set_to_none=True)
            pred = model(
                h_seq,
                token_ids,
                token_mask,
                seq_feats,
                surface_idx,
                surface_family_idx,
                surface_feats_aug,
                surface_chem_aug,
                disable_surface_id=True,
                return_aux=False,
            )
            loss, parts = training_loss(pred, score_norm, surface_idx, phase)
            if not torch.isfinite(loss):
                print(f"[Train33 LOSO {heldout_surface}][NaN] epoch={epoch}, batch={batch_idx}")
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            running += float(loss.detach().cpu().item()) * h_seq.size(0)
            seen += h_seq.size(0)

            if (batch_idx + 1) % LOG_EVERY == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"[Train33 LOSO {heldout_surface}] Epoch {epoch:03d} | Batch {batch_idx+1:05d}/{len(train_loader):05d} "
                    f"| phase {phase['phase']} | loss {float(loss.detach().cpu().item()):.5f} "
                    f"| global {float(parts['global']):.5f} | macro {float(parts['macro']):.5f}"
                )

        train_loss = running / max(seen, 1)
        val_R2 = val_RMSE = seen_R2 = held_R2 = held_RMSE = score = float("nan")

        if epoch == 1 or epoch == EPOCHS or epoch % EVAL_EVERY == 0:
            val_metrics, val_bins, val_pred, _ = evaluate(model, val_loader, global_stats, device)
            val_R2 = val_metrics["R2"]
            val_RMSE = val_metrics["RMSE"]
            score = selection_score(val_metrics, val_bins)

            need_test = epoch == 1 or epoch == EPOCHS or epoch % TEST_EVERY == 0 or score > best_score
            seen_metrics = None
            held_metrics = None
            if need_test:
                seen_metrics, _, _, _ = evaluate(model, seen_test_loader, global_stats, device)
                held_metrics, held_bins, _, _ = evaluate(model, heldout_loader, global_stats, device)
                seen_R2 = seen_metrics["R2"]
                held_R2 = held_metrics["R2"]
                held_RMSE = held_metrics["RMSE"]
                print(
                    f"[Train33 LOSO {heldout_surface}][Eval] epoch {epoch:03d} | "
                    f"val_R2 {val_R2:.5f} | seen_R2 {seen_R2:.5f} | heldout_R2 {held_R2:.5f} | heldout_RMSE {held_RMSE:.4f}"
                )

            if score > best_score:
                best_score = score
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "heldout_surface": heldout_surface,
                    "train32_config": asdict(cfg),
                    "global_stats": global_stats,
                    "best_selection_score": best_score,
                    "val_metrics": val_metrics,
                    "seen_test_metrics": seen_metrics,
                    "heldout_metrics": held_metrics,
                    "model_type": "train33_loso_descriptor_scmtp",
                }, best_path)
                print(f"[Train33 LOSO {heldout_surface}] Saved new best. score={best_score:.6f}")

        history["epoch"].append(epoch)
        history["phase"].append(phase["phase"])
        history["train_loss"].append(train_loss)
        history["val_R2"].append(val_R2)
        history["val_RMSE"].append(val_RMSE)
        history["seen_test_R2"].append(seen_R2)
        history["heldout_R2"].append(held_R2)
        history["heldout_RMSE"].append(held_RMSE)
        history["selection_score"].append(score)

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "heldout_surface": heldout_surface,
            "train32_config": asdict(cfg),
            "global_stats": global_stats,
            "best_selection_score": best_score,
            "model_type": "train33_loso_descriptor_scmtp",
        }, last_path)
        pd.DataFrame(history).to_csv(out_dir / "loso_loss_history.csv", index=False)

    if end_epoch < EPOCHS:
        print(f"[Train33 LOSO {heldout_surface}] Clean pause at epoch {end_epoch}. Re-run to continue.")
        summarize_loso_results()
        return "partial"

    final_evaluate_loso(heldout_surface, cfg, out_dir, best_path, best_cal_path, val_loader, seen_test_loader, heldout_loader, val_df, seen_test_df, heldout_df, global_stats, device)
    summarize_loso_results()
    return "complete"


def final_evaluate_loso(heldout_surface, cfg, out_dir, best_path, best_cal_path, val_loader, seen_test_loader, heldout_loader, val_df, seen_test_df, heldout_df, global_stats, device):
    best = torch.load(best_path, map_location=device)
    model = t32.Train32SCMTPModel(cfg).to(device)
    model.load_state_dict(best["model"])
    model.eval()

    val_metrics, val_bins, val_pred, _ = evaluate(model, val_loader, global_stats, device)
    affine = fit_global_affine(val_pred["pred_norm"], val_pred["score_norm"])

    # Uncalibrated and calibrated for seen and heldout
    seen_uncal, seen_bins_uncal, seen_pred, seen_raw_uncal = evaluate(model, seen_test_loader, global_stats, device)
    held_uncal, held_bins_uncal, held_pred, held_raw_uncal = evaluate(model, heldout_loader, global_stats, device)

    seen_cal, seen_bins_cal, seen_pred2, seen_raw_cal = evaluate(model, seen_test_loader, global_stats, device, affine=affine)
    held_cal, held_bins_cal, held_pred2, held_raw_cal = evaluate(model, heldout_loader, global_stats, device, affine=affine)

    pd.DataFrame([val_metrics]).to_csv(out_dir / "val_metrics_uncalibrated.csv", index=False)
    pd.DataFrame([seen_uncal]).to_csv(out_dir / "seen_test_metrics_uncalibrated.csv", index=False)
    pd.DataFrame([held_uncal]).to_csv(out_dir / "heldout_test_metrics_uncalibrated.csv", index=False)
    seen_bins_uncal.to_csv(out_dir / "seen_test_score_bins_uncalibrated.csv", index=False)
    held_bins_uncal.to_csv(out_dir / "heldout_test_score_bins_uncalibrated.csv", index=False)

    pd.DataFrame([seen_cal]).to_csv(out_dir / "seen_test_metrics_calibrated.csv", index=False)
    pd.DataFrame([held_cal]).to_csv(out_dir / "heldout_test_metrics_calibrated.csv", index=False)
    seen_bins_cal.to_csv(out_dir / "seen_test_score_bins_calibrated.csv", index=False)
    held_bins_cal.to_csv(out_dir / "heldout_test_score_bins_calibrated.csv", index=False)
    pd.DataFrame([affine]).to_csv(out_dir / "global_affine_calibration.csv", index=False)

    seen_out = seen_test_df[["Sequence", "surface", "Score"] + t19.base.SURFACE_FEATURE_COLUMNS].copy()
    seen_out["predicted_score_uncalibrated"] = seen_raw_uncal
    seen_out["predicted_score"] = seen_raw_cal
    seen_out.to_csv(out_dir / "predicted_scores_seen_surfaces.csv", index=False)

    held_out = heldout_df[["Sequence", "surface", "Score"] + t19.base.SURFACE_FEATURE_COLUMNS].copy()
    held_out["predicted_score_uncalibrated"] = held_raw_uncal
    held_out["predicted_score"] = held_raw_cal
    held_out.to_csv(out_dir / f"predicted_scores_LOSO_{heldout_surface}.csv", index=False)

    best["global_affine_calibration"] = affine
    best["seen_test_metrics_calibrated"] = seen_cal
    best["heldout_test_metrics_calibrated"] = held_cal
    torch.save(best, best_cal_path)

    print(f"\n[Train33 LOSO {heldout_surface}] Final heldout metrics:")
    print(pd.DataFrame([held_cal]).round(6).to_string(index=False))


def summarize_loso_results():
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for surf in SURFACES:
        d = fold_dir(surf)
        hp = d / "heldout_test_metrics_calibrated.csv"
        sp = d / "seen_test_metrics_calibrated.csv"
        histp = d / "loso_loss_history.csv"

        if hp.exists():
            held = pd.read_csv(hp).iloc[0].to_dict()
            seen = pd.read_csv(sp).iloc[0].to_dict() if sp.exists() else {}
            rows.append({
                "heldout_surface": surf,
                "status": "complete",
                "heldout_RMSE": float(held.get("RMSE", np.nan)),
                "heldout_MAE": float(held.get("MAE", np.nan)),
                "heldout_R2": float(held.get("R2", np.nan)),
                "heldout_Mean_Residual": float(held.get("Mean_Residual", np.nan)),
                "seen_RMSE": float(seen.get("RMSE", np.nan)) if seen else np.nan,
                "seen_R2": float(seen.get("R2", np.nan)) if seen else np.nan,
            })
        elif histp.exists():
            hist = pd.read_csv(histp)
            last = hist.iloc[-1].to_dict() if len(hist) else {}
            rows.append({
                "heldout_surface": surf,
                "status": "partial",
                "last_epoch": int(last.get("epoch", 0)) if last else 0,
                "last_val_R2": float(last.get("val_R2", np.nan)) if last else np.nan,
                "last_heldout_R2": float(last.get("heldout_R2", np.nan)) if last else np.nan,
            })
        else:
            rows.append({"heldout_surface": surf, "status": "not_started"})

    df = pd.DataFrame(rows)
    df.to_csv(SAVE_ROOT / "train33_loso_summary.csv", index=False)

    complete = df[df["status"] == "complete"].copy()
    if len(complete):
        agg = {
            "n_complete": int(len(complete)),
            "mean_heldout_R2": float(complete["heldout_R2"].mean()),
            "median_heldout_R2": float(complete["heldout_R2"].median()),
            "worst_heldout_R2": float(complete["heldout_R2"].min()),
            "mean_heldout_RMSE": float(complete["heldout_RMSE"].mean()),
        }
        pd.DataFrame([agg]).to_csv(SAVE_ROOT / "train33_loso_aggregate_metrics.csv", index=False)

    print("\n===== Train33 LOSO Summary =====")
    cols = [c for c in ["heldout_surface", "status", "heldout_RMSE", "heldout_MAE", "heldout_R2", "seen_R2", "last_epoch", "last_heldout_R2"] if c in df.columns]
    print(df[cols].round(6).to_string(index=False))
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout_surface", type=str, default="all", choices=SURFACES + ["all"])
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    if args.summary:
        summarize_loso_results()
        return

    surfaces = SURFACES if args.heldout_surface == "all" else [args.heldout_surface]
    for surf in surfaces:
        status = train_loso_fold(surf)
        summarize_loso_results()
        if status != "complete":
            print(f"[Train33 LOSO] Fold {surf} not complete. Stop here; rerun to continue.")
            return


if __name__ == "__main__":
    main()
