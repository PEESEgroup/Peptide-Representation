"""
Train30: Surface-conditioned Motif–Tail Pooling (SC-MTP)

Motivation
----------
Train28 diversified ensemble achieved strong known-surface performance, but residual
diagnostics still show score-range compression, especially in the high-score weak-binding
tail. Train28 also relies mainly on cached global sequence embeddings, which can dilute
short local motifs such as aromatic clusters, charged patches, terminal patterns, and
surface-specific k-mer signatures.

Train30 introduces a task-specific readout that is not a direct copy of generic GQP:
    Surface-conditioned Motif–Tail Pooling (SC-MTP)

Key ideas
---------
1. Keep the stable Train17/18/19 cached global sequence embeddings.
2. Add a lightweight token/k-mer motif branch from the raw peptide sequence.
3. Use surface-conditioned queries to select motifs that matter for the current surface.
4. Use separate low-tail and high-tail motif branches to reduce score-tail compression.
5. Train this model as a new diverse candidate and optionally stack it with Train28.

The token branch uses learnable residue embeddings + k-mer convolutional windows. This
avoids rebuilding an expensive token-level ESM cache and is safer for current servers.
If a future modifyESM2 token cache becomes available, the MotifConvBank can be replaced
by cached token embeddings with the same pooling head.

Run
---
Train SC-MTP model:
    python train_sequence_surface_baseline30_sc_motif_tail_pooling.py --mode train

Build ensemble with Train28 + Train30:
    python train_sequence_surface_baseline30_sc_motif_tail_pooling.py --mode ensemble

Run train then ensemble:
    python train_sequence_surface_baseline30_sc_motif_tail_pooling.py --mode all
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import train_sequence_surface_baseline19_cached_ablation as t19


# Optional Train28 import for ensemble mode.
try:
    import train_sequence_surface_baseline28_diversified_ensemble as t28
except Exception:
    t28 = None


# =========================
# Paths
# =========================
SAVE_ROOT = Path("seq2surface_runs_transf_6suf_real5d_train30_sc_motif_tail_pooling")
MODEL_DIR = SAVE_ROOT / "scmtp_model"
ENSEMBLE_DIR = SAVE_ROOT / "train30_plus_train28_ensemble"

TRAIN25B_DIR = Path("seq2surface_runs_transf_6suf_real5d_train25_curriculum") / "train25B_finetune_from_train21"


# =========================
# Runtime controls
# =========================
SEED = 42
FORCE_CPU = False
NUM_WORKERS = 0
PIN_MEMORY = False

MAX_SEQ_LEN = 32
PAD_IDX = 20

EPOCHS = 120
MAX_EPOCHS_PER_RUN = 12
BATCH_SIZE = 512
EVAL_BATCH_SIZE = 4096
TRAIN_SAMPLES_PER_EPOCH = 1_250_000
SURFACE_SAMPLER_ALPHA = 0.08
LOG_EVERY = 250
EVAL_EVERY = 2
TEST_EVERY = 10

LR_SEQ_FEATURE = 4e-5
LR_SURFACE = 4e-5
LR_MOTIF = 7e-5
LR_PREDICTOR = 7e-5
WEIGHT_DECAY = 5e-5
GRAD_CLIP_NORM = 1.0

# Model dimensions
SEQ_FEATURE_HIDDEN_DIM = 96
SURFACE_HIDDEN_DIM = 96
AA_EMB_DIM = 64
MOTIF_DIM = 96
MOTIF_POOL_DIM = 160
N_MOTIF_QUERIES = 4
FUSION_DIM = 192
SHARED_HIDDEN_DIM = 512
SHARED_OUT_DIM = 192

SURFACE_ID_DROPOUT = 0.04
SURFACE_RESIDUAL_WEIGHT = 0.05
TAIL_RESIDUAL_WEIGHT = 0.12

# Loss and selection
MACRO_SURFACE_LOSS_WEIGHT = 0.03
HIGH_TAIL_ASYM_WEIGHT = 0.0
ATTN_ENTROPY_REG_WEIGHT = 0.0000

# Ensemble controls
RIDGE_LAMBDAS = [0.02, 0.05, 0.10, 0.30, 1.00]
FEATURE_MODES = ["linear", "quad", "quad_diff"]
VAL_HOLDOUT_FRACTION = 0.20


# =========================
# Utilities
# =========================
def set_seed(seed: int = SEED):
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


def set_optimizer_lrs(optimizer, phase: dict):
    for group in optimizer.param_groups:
        base_lr = float(group.get("base_lr", group["lr"]))
        group["lr"] = base_lr * float(phase["lr_factor"])


def phase_params(epoch: int):
    """
    Curriculum schedule. Train30 should not repeat Train24's mistake of strong
    tail loss from the first epoch.
    """
    if epoch <= 60:
        return {
            "phase": "global_motif_learning",
            "lr_factor": 1.0,
            "tail_alpha": 0.0,
            "tail_max": 1.0,
            "bin_weight": 0.0,
            "high_tail_weight": 0.0,
            "selection_tail_weight": 0.01,
        }
    if epoch <= 100:
        return {
            "phase": "weak_tail_motif_tuning",
            "lr_factor": 0.70,
            "tail_alpha": 0.08,
            "tail_max": 1.45,
            "bin_weight": 0.025,
            "high_tail_weight": 0.006,
            "selection_tail_weight": 0.03,
        }
    return {
        "phase": "final_stabilization",
        "lr_factor": 0.35,
        "tail_alpha": 0.025,
        "tail_max": 1.20,
        "bin_weight": 0.005,
        "high_tail_weight": 0.0,
        "selection_tail_weight": 0.015,
    }


def tokenize_sequence(seq: str, max_len: int = MAX_SEQ_LEN) -> Tuple[np.ndarray, np.ndarray]:
    tok2idx = t19.base.TOK2IDX
    seq = str(seq).strip().upper()
    arr = np.full(max_len, PAD_IDX, dtype=np.int64)
    mask = np.zeros(max_len, dtype=np.float32)
    use = seq[:max_len]
    for i, aa in enumerate(use):
        arr[i] = int(tok2idx.get(aa, PAD_IDX))
        mask[i] = 1.0
    return arr, mask


def denorm_predictions(pred_norm: np.ndarray, surface_idx: np.ndarray, surface_stats: dict) -> np.ndarray:
    means = np.zeros(len(t19.base.SURFACE2IDX), dtype=np.float32)
    stds = np.ones(len(t19.base.SURFACE2IDX), dtype=np.float32)
    for surf, idx in t19.base.SURFACE2IDX.items():
        means[idx] = float(surface_stats[surf]["mean"])
        stds[idx] = float(surface_stats[surf]["std"])
    return pred_norm.astype(np.float32) * stds[surface_idx] + means[surface_idx]


def compute_metrics_from_arrays(pred_norm, score_norm, score_raw, surface_idx, surface_stats):
    pred_raw = denorm_predictions(pred_norm, surface_idx, surface_stats)
    err = pred_raw - score_raw

    overall = {
        "N": int(len(score_raw)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "R2": 0.0,
        "Mean_Residual": float(np.mean(err)),
        "Median_Abs_Error": float(np.median(np.abs(err))),
    }
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((score_raw - score_raw.mean()) ** 2))
    overall["R2"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    rows = []
    for surf, idx in t19.base.SURFACE2IDX.items():
        mask = surface_idx == idx
        if not mask.any():
            continue
        y = score_raw[mask]
        p = pred_raw[mask]
        e = p - y
        ss_res_s = float(np.sum(e ** 2))
        ss_tot_s = float(np.sum((y - y.mean()) ** 2))
        rows.append({
            "surface": surf,
            "N": int(mask.sum()),
            "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAE": float(np.mean(np.abs(e))),
            "R2": 1.0 - ss_res_s / ss_tot_s if ss_tot_s > 0 else 0.0,
            "Mean_Residual": float(np.mean(e)),
            "Median_Abs_Error": float(np.median(np.abs(e))),
        })
    return overall, pd.DataFrame(rows).sort_values("surface").reset_index(drop=True)


def score_bin_diagnostics(score_raw, pred_raw, out_path: Optional[Path] = None, n_bins: int = 10):
    df = pd.DataFrame({"score_raw": score_raw, "pred_raw": pred_raw})
    df["residual"] = df["pred_raw"] - df["score_raw"]
    df["abs_error"] = np.abs(df["residual"])
    df["score_bin"] = pd.qcut(df["score_raw"], q=n_bins, duplicates="drop")

    rows = []
    for b, sub in df.groupby("score_bin", observed=True):
        rows.append({
            "score_bin": str(b),
            "N": len(sub),
            "true_mean": float(sub["score_raw"].mean()),
            "pred_mean": float(sub["pred_raw"].mean()),
            "mean_residual": float(sub["residual"].mean()),
            "mae": float(sub["abs_error"].mean()),
            "rmse": float(np.sqrt(np.mean(sub["residual"].values ** 2))),
        })
    out = pd.DataFrame(rows)
    if out_path is not None:
        out.to_csv(out_path, index=False)
    return out


def tail_rmse(bin_df: pd.DataFrame):
    if bin_df is None or len(bin_df) < 2:
        return float("nan")
    return float(np.mean([bin_df.iloc[0]["rmse"], bin_df.iloc[-1]["rmse"]]))


def selection_score(overall: dict, surface_df: pd.DataFrame, bin_df: pd.DataFrame, phase: dict):
    macro_r2 = float(surface_df["R2"].mean())
    trmse = tail_rmse(bin_df)
    tail_score = -trmse / 10.0 if np.isfinite(trmse) else 0.0
    tail_w = float(phase["selection_tail_weight"])
    return (0.92 - tail_w) * float(overall["R2"]) + 0.08 * macro_r2 + tail_w * tail_score


def fit_surface_affine_calibration(pred_dict, ridge=1e-3, clip_scale=(0.90, 1.10), clip_bias=(-0.20, 0.20)):
    pred = pred_dict["pred_norm"]
    y = pred_dict["score_norm"]
    sidx = pred_dict["surface_idx"]
    calibration = {}
    for surf, idx in t19.base.SURFACE2IDX.items():
        mask = sidx == idx
        if mask.sum() < 50:
            calibration[int(idx)] = {"surface": surf, "scale": 1.0, "bias": 0.0}
            continue
        x = pred[mask].astype(np.float64)
        yy = y[mask].astype(np.float64)
        xm, ym = x.mean(), yy.mean()
        var = np.mean((x - xm) ** 2)
        cov = np.mean((x - xm) * (yy - ym))
        scale = cov / (var + ridge)
        bias = ym - scale * xm
        calibration[int(idx)] = {
            "surface": surf,
            "scale": float(np.clip(scale, clip_scale[0], clip_scale[1])),
            "bias": float(np.clip(bias, clip_bias[0], clip_bias[1])),
        }
    return calibration


def apply_calibration(pred_norm, surface_idx, calibration):
    out = pred_norm.copy()
    for idx, params in calibration.items():
        mask = surface_idx == int(idx)
        out[mask] = out[mask] * float(params["scale"]) + float(params["bias"])
    return out


# =========================
# Dataset
# =========================
class CachedMotifSurfaceDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, seq_to_id: Dict[str, int], embeddings, max_len: int = MAX_SEQ_LEN):
        self.df = df.reset_index(drop=True)
        surface_names = self.df["surface"].astype(str).tolist()

        mapped = self.df["Sequence"].map(seq_to_id)
        if mapped.isna().any():
            missing = int(mapped.isna().sum())
            raise ValueError(f"{missing} sequences are missing from cache.")
        self.seq_ids = mapped.astype(np.int64).to_numpy()

        tokens, masks = [], []
        for seq in self.df["Sequence"].astype(str).tolist():
            t, m = tokenize_sequence(seq, max_len=max_len)
            tokens.append(t)
            masks.append(m)
        self.token_ids = np.vstack(tokens).astype(np.int64)
        self.token_mask = np.vstack(masks).astype(np.float32)

        self.seq_feats = np.vstack([
            t19.compute_extended_sequence_features(seq)
            for seq in self.df["Sequence"].astype(str).tolist()
        ]).astype(np.float32)

        self.surface_idx = self.df["surface"].map(t19.base.SURFACE2IDX).astype(np.int64).to_numpy()
        self.surface_family_idx = np.asarray([
            t19.base.SURFACE_FAMILY2IDX[t19.base.SURFACE_TO_FAMILY[s]]
            for s in surface_names
        ], dtype=np.int64)
        self.surface_expert_idx = np.asarray([
            t19.base.SURFACE_EXPERT2IDX[t19.base.SURFACE_TO_EXPERT[s]]
            for s in surface_names
        ], dtype=np.int64)

        self.surface_feats = self.df[t19.base.SURFACE_FEATURE_COLUMNS].astype(np.float32).to_numpy(copy=True)
        self.surface_chem_feats = np.vstack([
            np.asarray(t19.base.SURFACE_CHEMISTRY_FEATURES[s], dtype=np.float32)
            for s in surface_names
        ]).astype(np.float32)

        self.score_norm = self.df["Score_norm"].astype(np.float32).to_numpy(copy=True)
        self.score_raw = self.df["Score"].astype(np.float32).to_numpy(copy=True)
        self.embeddings = embeddings

    def __len__(self):
        return len(self.seq_ids)

    def __getitem__(self, idx):
        h_seq = torch.from_numpy(np.asarray(self.embeddings[self.seq_ids[idx]], dtype=np.float32).copy()).float()
        return (
            h_seq,
            torch.from_numpy(self.token_ids[idx]).long(),
            torch.from_numpy(self.token_mask[idx]).float(),
            torch.from_numpy(self.seq_feats[idx]).float(),
            torch.tensor(self.surface_idx[idx], dtype=torch.long),
            torch.tensor(self.surface_family_idx[idx], dtype=torch.long),
            torch.tensor(self.surface_expert_idx[idx], dtype=torch.long),
            torch.from_numpy(self.surface_feats[idx]).float(),
            torch.from_numpy(self.surface_chem_feats[idx]).float(),
            torch.tensor(float(self.score_norm[idx]), dtype=torch.float32),
            torch.tensor(float(self.score_raw[idx]), dtype=torch.float32),
        )


def create_loaders():
    train_df, val_df, test_df, surface_stats = t19.prepare_data()
    _, seq_to_id, embeddings = t19.load_cache(t19.CACHE_DIR)

    train_dataset = CachedMotifSurfaceDataset(train_df, seq_to_id, embeddings)
    val_dataset = CachedMotifSurfaceDataset(val_df, seq_to_id, embeddings)
    test_dataset = CachedMotifSurfaceDataset(test_df, seq_to_id, embeddings)

    train_sampler = t19.build_surface_sampler(train_df, SURFACE_SAMPLER_ALPHA, TRAIN_SAMPLES_PER_EPOCH)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    return train_df, val_df, test_df, surface_stats, train_loader, val_loader, test_loader


# =========================
# SC-MTP model
# =========================
class MotifConvBank(nn.Module):
    def __init__(
        self,
        aa_vocab_size: int = 21,
        aa_emb_dim: int = AA_EMB_DIM,
        motif_dim: int = MOTIF_DIM,
        max_len: int = MAX_SEQ_LEN,
        kernels: Tuple[int, ...] = (1, 2, 3, 4),
        global_dim: int = 320,
    ):
        super().__init__()
        self.max_len = int(max_len)
        self.kernels = tuple(kernels)
        self.aa_emb = nn.Embedding(aa_vocab_size, aa_emb_dim, padding_idx=PAD_IDX)
        self.pos_emb = nn.Embedding(max_len, aa_emb_dim)
        self.global_to_token = nn.Linear(global_dim, aa_emb_dim)
        self.convs = nn.ModuleList([
            nn.Conv1d(aa_emb_dim, motif_dim, kernel_size=k, padding=k // 2)
            for k in kernels
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(motif_dim) for _ in kernels])

    def forward(self, token_ids, token_mask, h_global):
        # token_ids: [B, L], token_mask: [B, L]
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, L)

        x = self.aa_emb(token_ids) + self.pos_emb(pos)
        x = x + self.global_to_token(h_global).unsqueeze(1)
        x = x * token_mask.unsqueeze(-1)

        x_ch = x.transpose(1, 2)  # [B, C, L]
        motif_list = []
        mask_list = []

        for conv, norm in zip(self.convs, self.norms):
            y = conv(x_ch).transpose(1, 2)  # [B, L', D]
            if y.size(1) > L:
                y = y[:, :L, :]
            elif y.size(1) < L:
                pad = torch.zeros(B, L - y.size(1), y.size(2), dtype=y.dtype, device=y.device)
                y = torch.cat([y, pad], dim=1)
            y = F.gelu(norm(y))
            y = y * token_mask.unsqueeze(-1)
            motif_list.append(y)
            mask_list.append(token_mask)

        motifs = torch.cat(motif_list, dim=1)       # [B, K*L, D]
        motif_mask = torch.cat(mask_list, dim=1)    # [B, K*L]
        return motifs, motif_mask


class SurfaceConditionedPooler(nn.Module):
    def __init__(
        self,
        motif_dim: int = MOTIF_DIM,
        surface_dim: int = SURFACE_HIDDEN_DIM,
        n_queries: int = N_MOTIF_QUERIES,
        out_dim: int = MOTIF_POOL_DIM,
    ):
        super().__init__()
        self.n_queries = int(n_queries)
        self.query_base = nn.Parameter(torch.randn(n_queries, motif_dim) * 0.02)
        self.surface_to_query = nn.Linear(surface_dim, n_queries * motif_dim)
        self.motif_proj = nn.Linear(motif_dim, motif_dim)
        self.gate = nn.Sequential(
            nn.Linear(motif_dim + surface_dim, motif_dim),
            nn.GELU(),
            nn.Linear(motif_dim, n_queries),
        )
        self.out = nn.Sequential(
            nn.Linear(n_queries * motif_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.04),
        )

    def forward(self, motifs, motif_mask, surface_emb):
        # motifs [B, N, D], surface_emb [B, S]
        B, N, D = motifs.shape
        q = self.query_base.unsqueeze(0) + self.surface_to_query(surface_emb).view(B, self.n_queries, D)
        m = self.motif_proj(motifs)

        logits = torch.einsum("bqd,bnd->bqn", q, m) / math.sqrt(D)
        logits = logits.masked_fill(motif_mask.unsqueeze(1) < 0.5, -1e9)

        attn = torch.softmax(logits, dim=-1)  # [B,Q,N]

        surface_exp = surface_emb.unsqueeze(1).expand(B, N, surface_emb.size(-1))
        gate_logits = self.gate(torch.cat([motifs, surface_exp], dim=-1)).transpose(1, 2)  # [B,Q,N]
        gates = torch.sigmoid(gate_logits)

        gated_attn = attn * gates
        gated_attn = gated_attn / gated_attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        pooled = torch.einsum("bqn,bnd->bqd", gated_attn, motifs).reshape(B, self.n_queries * D)
        out = self.out(pooled)

        # Return attention summary for optional diagnostics / regularization.
        return out, gated_attn


class SCMotifTailModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.seq_feature_encoder = t19.SequenceFeatureEncoderV19(
            hidden_dim=SEQ_FEATURE_HIDDEN_DIM,
            dropout=0.04,
        )
        self.surface_encoder = t19.SurfaceEncoderV19(
            num_surfaces=len(t19.base.SURFACE2IDX),
            num_families=len(t19.base.SURFACE_FAMILY2IDX),
            surface_emb_dim=24,
            family_emb_dim=12,
            descriptor_dim=32,
            chemistry_dim=24,
            hidden_dim=SURFACE_HIDDEN_DIM,
            surface_id_dropout=SURFACE_ID_DROPOUT,
        )

        self.motif_bank = MotifConvBank()
        self.base_pooler = SurfaceConditionedPooler()
        self.low_tail_pooler = SurfaceConditionedPooler()
        self.high_tail_pooler = SurfaceConditionedPooler()

        seq_input_dim = t19.base.CACHE_EMBED_DIM + SEQ_FEATURE_HIDDEN_DIM + MOTIF_POOL_DIM
        self.seq_proj = nn.Sequential(
            nn.Linear(seq_input_dim, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM),
            nn.GELU(),
            nn.Dropout(0.05),
        )
        self.surface_proj = nn.Sequential(
            nn.Linear(SURFACE_HIDDEN_DIM, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM),
            nn.GELU(),
            nn.Dropout(0.05),
        )

        interaction_dim = FUSION_DIM * 4 + MOTIF_POOL_DIM * 2
        self.shared = nn.Sequential(
            nn.Linear(interaction_dim, SHARED_HIDDEN_DIM),
            nn.LayerNorm(SHARED_HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(SHARED_HIDDEN_DIM, SHARED_OUT_DIM),
            nn.LayerNorm(SHARED_OUT_DIM),
            nn.GELU(),
            nn.Dropout(0.04),
        )

        self.global_head = nn.Linear(SHARED_OUT_DIM, 1)
        self.surface_residual_head = nn.Linear(SHARED_OUT_DIM, len(t19.base.SURFACE2IDX))
        self.low_tail_head = nn.Linear(MOTIF_POOL_DIM, 1)
        self.high_tail_head = nn.Linear(MOTIF_POOL_DIM, 1)

        self.tail_gate = nn.Sequential(
            nn.Linear(SHARED_OUT_DIM + SURFACE_HIDDEN_DIM + 1, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

        nn.init.zeros_(self.surface_residual_head.weight)
        nn.init.zeros_(self.surface_residual_head.bias)
        nn.init.zeros_(self.low_tail_head.weight)
        nn.init.zeros_(self.low_tail_head.bias)
        nn.init.zeros_(self.high_tail_head.weight)
        nn.init.zeros_(self.high_tail_head.bias)

    def forward(
        self,
        h_seq,
        token_ids,
        token_mask,
        seq_feats,
        surface_idx,
        surface_family_idx,
        surface_feats,
        surface_chem_feats,
        return_aux: bool = False,
    ):
        seq_feat_emb = self.seq_feature_encoder(seq_feats)
        surf_emb = self.surface_encoder(surface_idx, surface_family_idx, surface_feats, surface_chem_feats)

        motifs, motif_mask = self.motif_bank(token_ids, token_mask, h_seq)
        base_pool, base_attn = self.base_pooler(motifs, motif_mask, surf_emb)
        low_pool, low_attn = self.low_tail_pooler(motifs, motif_mask, surf_emb)
        high_pool, high_attn = self.high_tail_pooler(motifs, motif_mask, surf_emb)

        seq_repr = torch.cat([h_seq, seq_feat_emb, base_pool], dim=-1)
        hq = self.seq_proj(seq_repr)
        hs = self.surface_proj(surf_emb)

        prod = hq * hs
        diff = torch.abs(hq - hs)
        fusion = torch.cat([hq, hs, prod, diff, low_pool, high_pool], dim=-1)
        shared = self.shared(fusion)

        global_pred = self.global_head(shared).squeeze(-1)
        residual_all = self.surface_residual_head(shared)
        surface_residual = residual_all.gather(1, surface_idx.view(-1, 1)).squeeze(-1)

        gate_input = torch.cat([shared, surf_emb, global_pred.unsqueeze(-1)], dim=-1)
        tail_gates = torch.sigmoid(self.tail_gate(gate_input))
        low_gate = tail_gates[:, 0]
        high_gate = tail_gates[:, 1]

        low_res = self.low_tail_head(low_pool).squeeze(-1)
        high_res = self.high_tail_head(high_pool).squeeze(-1)

        pred = (
            global_pred
            + SURFACE_RESIDUAL_WEIGHT * surface_residual
            + TAIL_RESIDUAL_WEIGHT * low_gate * low_res
            + TAIL_RESIDUAL_WEIGHT * high_gate * high_res
        )

        if return_aux:
            return pred, {
                "global_pred": global_pred,
                "surface_residual": surface_residual,
                "low_gate": low_gate,
                "high_gate": high_gate,
                "base_attn": base_attn,
                "low_attn": low_attn,
                "high_attn": high_attn,
            }
        return pred


def initialize_from_train25b(model: SCMotifTailModel, device):
    ckpt_path = None
    for p in [
        TRAIN25B_DIR / "best_train25B_finetuned_model_calibrated.pt",
        TRAIN25B_DIR / "best_train25B_finetuned_model.pt",
        TRAIN25B_DIR / "last_train25B_finetuned_model.pt",
    ]:
        if p.exists():
            ckpt_path = p
            break
    if ckpt_path is None:
        print("[Init] Train25B checkpoint not found. SC-MTP uses fresh encoders.")
        return

    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        if "seq_feature_encoder" in ckpt:
            model.seq_feature_encoder.load_state_dict(ckpt["seq_feature_encoder"], strict=False)
            print("[Init] Loaded seq_feature_encoder from:", ckpt_path)
        if "surface_encoder" in ckpt:
            model.surface_encoder.load_state_dict(ckpt["surface_encoder"], strict=False)
            print("[Init] Loaded surface_encoder from:", ckpt_path)
    except Exception as exc:
        print("[Init][WARN] Could not initialize from Train25B:", exc)


# =========================
# Loss
# =========================
def score_bin_macro_loss(per_loss: torch.Tensor, target: torch.Tensor):
    edges = torch.tensor([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
                         dtype=target.dtype, device=target.device)
    bin_ids = torch.bucketize(target.detach(), edges)
    losses = []
    for b in torch.unique(bin_ids):
        mask = bin_ids == b
        if mask.any():
            losses.append(per_loss[mask].mean())
    if len(losses) == 0:
        return per_loss.mean()
    return torch.stack(losses).mean()


def macro_surface_loss(per_loss: torch.Tensor, surface_idx: torch.Tensor):
    losses = []
    for s in torch.unique(surface_idx):
        mask = surface_idx == s
        if mask.any():
            losses.append(per_loss[mask].mean())
    if len(losses) == 0:
        return per_loss.mean()
    return torch.stack(losses).mean()


def train30_loss(pred, target, surface_idx, phase: dict):
    per = (pred - target) ** 2

    if phase["tail_alpha"] > 0:
        w = 1.0 + float(phase["tail_alpha"]) * torch.abs(target)
        w = torch.clamp(w, 1.0, float(phase["tail_max"]))
    else:
        w = torch.ones_like(target)

    global_loss = (per * w).sum() / w.sum().clamp_min(1e-8)
    loss = global_loss

    macro_loss = macro_surface_loss(per * w, surface_idx)
    loss = loss + MACRO_SURFACE_LOSS_WEIGHT * macro_loss

    bin_loss = pred.new_tensor(0.0)
    if phase["bin_weight"] > 0:
        bin_loss = score_bin_macro_loss(per * w, target)
        loss = (1.0 - phase["bin_weight"]) * loss + phase["bin_weight"] * bin_loss

    high_loss = pred.new_tensor(0.0)
    if phase["high_tail_weight"] > 0:
        high_mask = target > 1.0
        if high_mask.any():
            high_loss = torch.mean(F.relu(target[high_mask] - pred[high_mask]) ** 2)
            loss = loss + float(phase["high_tail_weight"]) * high_loss

    return loss, {
        "global": global_loss.detach(),
        "macro": macro_loss.detach(),
        "bin": bin_loss.detach(),
        "high_tail": high_loss.detach(),
    }


# =========================
# Evaluation
# =========================
@torch.no_grad()
def collect_predictions(model: SCMotifTailModel, loader, device):
    model.eval()
    pred_list, norm_list, raw_list, sidx_list = [], [], [], []
    low_gate_list, high_gate_list = [], []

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
        surface_family_idx = surface_family_idx.to(device)
        surface_feats = surface_feats.to(device)
        surface_chem_feats = surface_chem_feats.to(device)

        pred, aux = model(
            h_seq, token_ids, token_mask, seq_feats,
            surface_idx_t, surface_family_idx, surface_feats, surface_chem_feats,
            return_aux=True,
        )

        pred_list.append(pred.detach().cpu().numpy().astype(np.float32))
        norm_list.append(score_norm.numpy().astype(np.float32))
        raw_list.append(score_raw.numpy().astype(np.float32))
        sidx_list.append(surface_idx.numpy().astype(np.int64))
        low_gate_list.append(aux["low_gate"].detach().cpu().numpy().astype(np.float32))
        high_gate_list.append(aux["high_gate"].detach().cpu().numpy().astype(np.float32))

    return {
        "pred_norm": np.concatenate(pred_list),
        "score_norm": np.concatenate(norm_list),
        "score_raw": np.concatenate(raw_list),
        "surface_idx": np.concatenate(sidx_list),
        "low_tail_gate": np.concatenate(low_gate_list),
        "high_tail_gate": np.concatenate(high_gate_list),
    }


def evaluate_scmtp(model, loader, surface_stats, device, calibration=None):
    pred_dict = collect_predictions(model, loader, device)
    pred_norm = pred_dict["pred_norm"]
    if calibration is not None:
        pred_norm = apply_calibration(pred_norm, pred_dict["surface_idx"], calibration)
    overall, surface_df = compute_metrics_from_arrays(
        pred_norm,
        pred_dict["score_norm"],
        pred_dict["score_raw"],
        pred_dict["surface_idx"],
        surface_stats,
    )
    pred_raw = denorm_predictions(pred_norm, pred_dict["surface_idx"], surface_stats)
    bins = score_bin_diagnostics(pred_dict["score_raw"], pred_raw)
    return overall, surface_df, bins, pred_dict, pred_raw


# =========================
# Train SC-MTP
# =========================
def train_scmtp():
    set_seed(SEED)
    device = get_device()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, surface_stats, train_loader, val_loader, test_loader = create_loaders()

    with open(MODEL_DIR / "train30_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": "surface-conditioned motif-tail pooling",
            "epochs": EPOCHS,
            "max_epochs_per_run": MAX_EPOCHS_PER_RUN,
            "batch_size": BATCH_SIZE,
            "train_samples_per_epoch": TRAIN_SAMPLES_PER_EPOCH,
            "surface_sampler_alpha": SURFACE_SAMPLER_ALPHA,
            "motif_kernels": [1, 2, 3, 4],
            "n_motif_queries": N_MOTIF_QUERIES,
            "tail_residual_weight": TAIL_RESIDUAL_WEIGHT,
            "surface_residual_weight": SURFACE_RESIDUAL_WEIGHT,
            "notes": "SC-MTP is designed as a new diverse candidate to stack with Train28.",
        }, f, indent=2)

    model = SCMotifTailModel().to(device)
    initialize_from_train25b(model, device)

    optimizer = make_adamw_optimizer([
        {"params": list(model.seq_feature_encoder.parameters()), "lr": LR_SEQ_FEATURE, "base_lr": LR_SEQ_FEATURE, "weight_decay": WEIGHT_DECAY},
        {"params": list(model.surface_encoder.parameters()), "lr": LR_SURFACE, "base_lr": LR_SURFACE, "weight_decay": WEIGHT_DECAY},
        {"params": list(model.motif_bank.parameters()) + list(model.base_pooler.parameters()) + list(model.low_tail_pooler.parameters()) + list(model.high_tail_pooler.parameters()),
         "lr": LR_MOTIF, "base_lr": LR_MOTIF, "weight_decay": WEIGHT_DECAY},
        {"params": list(model.seq_proj.parameters()) + list(model.surface_proj.parameters()) + list(model.shared.parameters()) +
                   list(model.global_head.parameters()) + list(model.surface_residual_head.parameters()) +
                   list(model.low_tail_head.parameters()) + list(model.high_tail_head.parameters()) + list(model.tail_gate.parameters()),
         "lr": LR_PREDICTOR, "base_lr": LR_PREDICTOR, "weight_decay": WEIGHT_DECAY},
    ])

    best_path = MODEL_DIR / "best_train30_scmtp_model.pt"
    best_cal_path = MODEL_DIR / "best_train30_scmtp_model_calibrated.pt"
    last_path = MODEL_DIR / "last_train30_scmtp_model.pt"

    start_epoch = 1
    best_score = -float("inf")
    best_val_r2 = -float("inf")
    history = {
        "epoch": [],
        "phase": [],
        "train_loss": [],
        "val_R2": [],
        "val_RMSE": [],
        "test_R2": [],
        "test_RMSE": [],
        "selection_score": [],
        "tail_RMSE": [],
    }

    if last_path.exists():
        print("[Train30] Resuming:", last_path)
        last = torch.load(last_path, map_location=device)
        model.load_state_dict(last["model"])
        if last.get("optimizer") is not None:
            optimizer.load_state_dict(last["optimizer"])
        start_epoch = int(last.get("epoch", 0)) + 1
        best_score = float(last.get("best_selection_score", best_score))
        best_val_r2 = float(last.get("best_val_r2", best_val_r2))
        history = last.get("history", history)

    end_epoch = min(EPOCHS, start_epoch + MAX_EPOCHS_PER_RUN - 1)
    print(f"[Train30] epochs {start_epoch} to {end_epoch} / {EPOCHS}")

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

            optimizer.zero_grad(set_to_none=True)

            pred, aux = model(
                h_seq, token_ids, token_mask, seq_feats,
                surface_idx, surface_family_idx, surface_feats, surface_chem_feats,
                return_aux=True,
            )

            loss, parts = train30_loss(pred, score_norm, surface_idx, phase)

            if not torch.isfinite(loss):
                print(f"[Train30][NaN] epoch={epoch}, batch={batch_idx}")
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            running += float(loss.detach().cpu().item()) * h_seq.size(0)
            seen += h_seq.size(0)

            if (batch_idx + 1) % LOG_EVERY == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"[Train30] Epoch {epoch:03d} | Batch {batch_idx+1:05d}/{len(train_loader):05d} "
                    f"| phase {phase['phase']} | loss {float(loss.detach().cpu().item()):.5f} "
                    f"| global {float(parts['global']):.5f} | macro {float(parts['macro']):.5f} "
                    f"| bin {float(parts['bin']):.5f} | high {float(parts['high_tail']):.5f}"
                )

        train_loss = running / max(seen, 1)
        val_R2 = test_R2 = float("nan")
        val_RMSE = test_RMSE = float("nan")
        score = trmse = float("nan")

        if epoch == 1 or epoch == EPOCHS or epoch % EVAL_EVERY == 0:
            val_overall, val_surface, val_bins, val_pred_dict, _ = evaluate_scmtp(model, val_loader, surface_stats, device)
            val_R2 = val_overall["R2"]
            val_RMSE = val_overall["RMSE"]
            trmse = tail_rmse(val_bins)
            score = selection_score(val_overall, val_surface, val_bins, phase)

            print(
                f"[Train30][Eval] Epoch {epoch:03d} | val_R2 {val_R2:.6f} | val_RMSE {val_RMSE:.4f} "
                f"| macro_R2 {val_surface['R2'].mean():.6f} | tail_RMSE {trmse:.4f} | score {score:.6f}"
            )

            need_test = epoch == 1 or epoch == EPOCHS or epoch % TEST_EVERY == 0 or score > best_score
            if need_test:
                test_overall, test_surface, test_bins, test_pred_dict, _ = evaluate_scmtp(model, test_loader, surface_stats, device)
                test_R2 = test_overall["R2"]
                test_RMSE = test_overall["RMSE"]
                print(f"[Train30][Test] Epoch {epoch:03d} | test_R2 {test_R2:.6f} | test_RMSE {test_RMSE:.4f}")
                print(test_surface[["surface", "N", "RMSE", "R2"]].round(4).to_string(index=False))

            if score > best_score:
                best_score = score
                best_val_r2 = val_R2
                payload = {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "surface_target_stats": surface_stats,
                    "surface_feature_columns": t19.base.SURFACE_FEATURE_COLUMNS,
                    "seq_feature_columns": t19.EXT_SEQ_FEATURE_COLUMNS,
                    "surface2idx": t19.base.SURFACE2IDX,
                    "surface_family2idx": t19.base.SURFACE_FAMILY2IDX,
                    "surface_to_family": t19.base.SURFACE_TO_FAMILY,
                    "polymer_chemistry_feature_columns": t19.base.POLYMER_CHEMISTRY_FEATURE_COLUMNS,
                    "surface_chemistry_features": t19.base.SURFACE_CHEMISTRY_FEATURES,
                    "model_type": "train30_surface_conditioned_motif_tail_pooling",
                    "cache_dir": str(t19.CACHE_DIR),
                    "best_selection_score": best_score,
                    "best_val_r2": best_val_r2,
                    "val_metrics": val_overall,
                    "test_metrics": test_overall if need_test else None,
                    "config": {
                        "max_seq_len": MAX_SEQ_LEN,
                        "aa_emb_dim": AA_EMB_DIM,
                        "motif_dim": MOTIF_DIM,
                        "motif_pool_dim": MOTIF_POOL_DIM,
                        "n_motif_queries": N_MOTIF_QUERIES,
                        "tail_residual_weight": TAIL_RESIDUAL_WEIGHT,
                        "surface_residual_weight": SURFACE_RESIDUAL_WEIGHT,
                    },
                }
                torch.save(payload, best_path)
                val_bins.to_csv(MODEL_DIR / f"best_val_score_bin_diagnostics_epoch_{epoch:03d}.csv", index=False)
                print(f"[Train30] Saved new best. selection_score={best_score:.6f}")

        history["epoch"].append(epoch)
        history["phase"].append(phase["phase"])
        history["train_loss"].append(train_loss)
        history["val_R2"].append(val_R2)
        history["val_RMSE"].append(val_RMSE)
        history["test_R2"].append(test_R2)
        history["test_RMSE"].append(test_RMSE)
        history["selection_score"].append(score)
        history["tail_RMSE"].append(trmse)

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "surface_target_stats": surface_stats,
            "best_selection_score": best_score,
            "best_val_r2": best_val_r2,
            "model_type": "train30_surface_conditioned_motif_tail_pooling",
        }, last_path)

        pd.DataFrame(history).to_csv(MODEL_DIR / "train30_loss_history.csv", index=False)
        print(f"[Train30][Epoch] {epoch:03d} | train_loss {train_loss:.6f} | val_R2 {val_R2:.6f} | test_R2 {test_R2:.6f}")

    if end_epoch < EPOCHS:
        print(f"[Train30] Clean pause at epoch {end_epoch}. Re-run to continue.")
        return "partial"

    final_evaluate_scmtp(best_path, best_cal_path, val_loader, test_loader, test_df, surface_stats, device)
    return "complete"


def final_evaluate_scmtp(best_path, best_cal_path, val_loader, test_loader, test_df, surface_stats, device):
    print("\n========== Train30 final full test ==========")

    best = torch.load(best_path, map_location=device)
    model = SCMotifTailModel().to(device)
    model.load_state_dict(best["model"])
    model.eval()

    val_overall, val_surface, val_bins, val_pred, _ = evaluate_scmtp(model, val_loader, surface_stats, device)
    calibration = fit_surface_affine_calibration(val_pred)

    uncal_overall, uncal_surface, uncal_bins, test_pred, uncal_raw = evaluate_scmtp(model, test_loader, surface_stats, device)
    cal_overall, cal_surface, cal_bins, test_pred2, cal_raw = evaluate_scmtp(model, test_loader, surface_stats, device, calibration=calibration)

    pd.DataFrame([uncal_overall]).to_csv(MODEL_DIR / "full_test_overall_metrics_uncalibrated.csv", index=False)
    uncal_surface.to_csv(MODEL_DIR / "full_test_surface_metrics_uncalibrated.csv", index=False)
    uncal_bins.to_csv(MODEL_DIR / "full_test_score_bin_diagnostics_uncalibrated.csv", index=False)

    pd.DataFrame([cal_overall]).to_csv(MODEL_DIR / "full_test_overall_metrics_calibrated.csv", index=False)
    cal_surface.to_csv(MODEL_DIR / "full_test_surface_metrics_calibrated.csv", index=False)
    cal_bins.to_csv(MODEL_DIR / "full_test_score_bin_diagnostics_calibrated.csv", index=False)

    pd.DataFrame([{"surface_idx": k, **v} for k, v in calibration.items()]).to_csv(
        MODEL_DIR / "surface_affine_calibration.csv", index=False
    )

    out_df = test_df[["Sequence", "surface", "Score"] + t19.base.SURFACE_FEATURE_COLUMNS].copy()
    out_df["predicted_score_norm_uncalibrated"] = test_pred["pred_norm"]
    out_df["predicted_score_uncalibrated"] = uncal_raw
    out_df["predicted_score_norm"] = apply_calibration(test_pred["pred_norm"], test_pred["surface_idx"], calibration)
    out_df["predicted_score"] = cal_raw
    out_df["low_tail_gate"] = test_pred["low_tail_gate"]
    out_df["high_tail_gate"] = test_pred["high_tail_gate"]
    out_df.to_csv(MODEL_DIR / "predicted_scores_train30_scmtp.csv", index=False)

    best["surface_affine_calibration"] = calibration
    best["calibrated_test_metrics"] = cal_overall
    best["calibrated_surface_metrics"] = cal_surface.to_dict("records")
    torch.save(best, best_cal_path)

    print("[Train30] Uncalibrated:", uncal_overall)
    print("[Train30] Calibrated:", cal_overall)
    print(cal_surface.round(4).to_string(index=False))


# =========================
# Train28 + Train30 ensemble
# =========================
def load_train30_model_info(device):
    ckpt_path = MODEL_DIR / "best_train30_scmtp_model_calibrated.pt"
    if not ckpt_path.exists():
        ckpt_path = MODEL_DIR / "best_train30_scmtp_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError("Cannot find Train30 checkpoint. Train SC-MTP first.")

    ckpt = torch.load(ckpt_path, map_location=device)
    model = SCMotifTailModel().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    calibration = ckpt.get("surface_affine_calibration", None)
    if calibration is not None:
        calibration = {int(k): v for k, v in calibration.items()}
    return {
        "name": "train30_scmtp",
        "kind": "train30_scmtp",
        "checkpoint": str(ckpt_path),
        "model": model,
        "calibration": calibration,
    }


def build_feature_matrix(pred_matrix: np.ndarray, mode: str):
    feats = [pred_matrix.astype(np.float64)]
    if pred_matrix.shape[1] > 1:
        feats.extend([
            pred_matrix.mean(axis=1, keepdims=True),
            pred_matrix.std(axis=1, keepdims=True),
            pred_matrix.min(axis=1, keepdims=True),
            pred_matrix.max(axis=1, keepdims=True),
        ])
    if mode in ["quad", "quad_diff"]:
        feats.append(pred_matrix.astype(np.float64) ** 2)
    if mode == "quad_diff" and pred_matrix.shape[1] > 1:
        diffs = []
        for i in range(pred_matrix.shape[1]):
            for j in range(i + 1, pred_matrix.shape[1]):
                diffs.append((pred_matrix[:, i] - pred_matrix[:, j]).reshape(-1, 1))
        feats.append(np.concatenate(diffs, axis=1))
    return np.concatenate(feats, axis=1).astype(np.float64)


def stratified_val_split(surface_idx, holdout_fraction=VAL_HOLDOUT_FRACTION, seed=3030):
    rng = np.random.default_rng(seed)
    fit_parts, hold_parts = [], []
    for s in sorted(np.unique(surface_idx).tolist()):
        idx = np.where(surface_idx == s)[0]
        rng.shuffle(idx)
        n_hold = max(1, int(len(idx) * holdout_fraction))
        hold_parts.append(idx[:n_hold])
        fit_parts.append(idx[n_hold:])
    fit_idx = np.concatenate(fit_parts)
    hold_idx = np.concatenate(hold_parts)
    rng.shuffle(fit_idx)
    rng.shuffle(hold_idx)
    return fit_idx, hold_idx


def fit_surface_stackers(pred_matrix, target, surface_idx, indices, mode, ridge):
    X_all = build_feature_matrix(pred_matrix, mode)
    stackers = {}
    all_idx = np.arange(len(surface_idx))
    index_mask = np.isin(all_idx, indices)

    for sidx in sorted(np.unique(surface_idx).tolist()):
        mask = (surface_idx == int(sidx)) & index_mask
        if mask.sum() < 20:
            continue
        X0 = X_all[mask]
        y = target[mask].astype(np.float64)
        X = np.concatenate([np.ones((X0.shape[0], 1), dtype=np.float64), X0], axis=1)
        reg = np.eye(X.shape[1], dtype=np.float64) * ridge
        reg[0, 0] = 0.0
        beta = np.linalg.solve(X.T @ X + reg, X.T @ y)
        stackers[int(sidx)] = {
            "surface": t19.base.IDX2SURFACE[int(sidx)],
            "coef": beta.tolist(),
            "feature_dim": int(X0.shape[1]),
            "n_fit": int(mask.sum()),
        }
    return stackers


def apply_surface_stackers(pred_matrix, surface_idx, stackers, mode):
    X_all = build_feature_matrix(pred_matrix, mode)
    out = np.zeros(len(surface_idx), dtype=np.float64)
    for sidx, info in stackers.items():
        mask = surface_idx == int(sidx)
        if not mask.any():
            continue
        beta = np.asarray(info["coef"], dtype=np.float64)
        X0 = X_all[mask]
        X = np.concatenate([np.ones((X0.shape[0], 1), dtype=np.float64), X0], axis=1)
        out[mask] = X @ beta
    return out.astype(np.float32)


def collect_train30_predictions_for_ensemble(model_info, loader, surface_stats, device):
    pred = collect_predictions(model_info["model"], loader, device)
    if model_info.get("calibration", None) is not None:
        pred["pred_norm"] = apply_calibration(pred["pred_norm"], pred["surface_idx"], model_info["calibration"])
    return pred


def run_train30_ensemble():
    if t28 is None:
        raise ImportError("train_sequence_surface_baseline28_diversified_ensemble.py is required for ensemble mode.")

    set_seed(SEED)
    device = get_device()
    ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)

    # Load data twice: Train28 base loaders and Train30 motif loaders share the same underlying split/order.
    dummy_cfg = t28.CANDIDATES["t28_c01_t25b_seed11_global"]
    _, val_df, test_df, surface_stats, _, val_loader_base, test_loader_base = t28.create_loaders(
        dummy_cfg,
        train_batch_size=BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
    )
    _, _, _, _, _, val_loader_motif, test_loader_motif = create_loaders()

    model_infos = t28.gather_ensemble_models(device)
    scmtp_info = load_train30_model_info(device)

    print("[Train30 Ensemble] Base models from Train28:")
    for m in model_infos:
        print("  ", m["name"], "=>", m["checkpoint"])
    print("[Train30 Ensemble] Adding:", scmtp_info["name"], "=>", scmtp_info["checkpoint"])

    val_pred_list, test_pred_list = [], []
    base_rows = []

    for model in model_infos:
        print(f"[Train30 Ensemble] Collecting {model['name']}")
        vp = t28.collect_model_prediction(model, val_loader_base, device)
        tp = t28.collect_model_prediction(model, test_loader_base, device)
        val_pred_list.append(vp["pred_norm"])
        test_pred_list.append(tp["pred_norm"])

        overall, surface_df = t19.compute_metrics_from_pred_dict(tp, surface_stats)
        base_rows.append({
            "model": model["name"],
            "checkpoint": model["checkpoint"],
            "RMSE": overall["RMSE"],
            "MAE": overall["MAE"],
            "R2": overall["R2"],
            "macro_surface_R2": float(surface_df["R2"].mean()),
            "worst_surface_R2": float(surface_df["R2"].min()),
        })

    vp30 = collect_train30_predictions_for_ensemble(scmtp_info, val_loader_motif, surface_stats, device)
    tp30 = collect_train30_predictions_for_ensemble(scmtp_info, test_loader_motif, surface_stats, device)
    val_pred_list.append(vp30["pred_norm"])
    test_pred_list.append(tp30["pred_norm"])
    overall30, surface30 = compute_metrics_from_arrays(
        tp30["pred_norm"], tp30["score_norm"], tp30["score_raw"], tp30["surface_idx"], surface_stats
    )
    base_rows.append({
        "model": scmtp_info["name"],
        "checkpoint": scmtp_info["checkpoint"],
        "RMSE": overall30["RMSE"],
        "MAE": overall30["MAE"],
        "R2": overall30["R2"],
        "macro_surface_R2": float(surface30["R2"].mean()),
        "worst_surface_R2": float(surface30["R2"].min()),
    })

    val_pred_matrix = np.vstack(val_pred_list).T.astype(np.float32)
    test_pred_matrix = np.vstack(test_pred_list).T.astype(np.float32)

    val_dataset = val_loader_motif.dataset
    test_dataset = test_loader_motif.dataset
    val_surface_idx = val_dataset.surface_idx.astype(np.int64)
    val_target_norm = val_dataset.score_norm.astype(np.float32)
    val_score_raw = val_dataset.score_raw.astype(np.float32)

    test_surface_idx = test_dataset.surface_idx.astype(np.int64)
    test_target_norm = test_dataset.score_norm.astype(np.float32)
    test_score_raw = test_dataset.score_raw.astype(np.float32)

    fit_idx, hold_idx = stratified_val_split(val_surface_idx)

    leaderboard_rows = []
    best = None

    for mode in FEATURE_MODES:
        for ridge in RIDGE_LAMBDAS:
            stackers = fit_surface_stackers(val_pred_matrix, val_target_norm, val_surface_idx, fit_idx, mode, ridge)
            hold_pred = apply_surface_stackers(val_pred_matrix, val_surface_idx, stackers, mode)
            hold_overall, hold_surface = compute_metrics_from_arrays(
                hold_pred[hold_idx],
                val_target_norm[hold_idx],
                val_score_raw[hold_idx],
                val_surface_idx[hold_idx],
                surface_stats,
            )
            hold_raw = denorm_predictions(hold_pred[hold_idx], val_surface_idx[hold_idx], surface_stats)
            hold_bins = score_bin_diagnostics(val_score_raw[hold_idx], hold_raw)
            hold_tail = tail_rmse(hold_bins)
            score = 0.92 * hold_overall["R2"] + 0.06 * float(hold_surface["R2"].mean()) - 0.02 * hold_tail / 10.0

            row = {
                "feature_mode": mode,
                "ridge_lambda": ridge,
                "holdout_R2": hold_overall["R2"],
                "holdout_RMSE": hold_overall["RMSE"],
                "holdout_macro_surface_R2": float(hold_surface["R2"].mean()),
                "holdout_worst_surface_R2": float(hold_surface["R2"].min()),
                "holdout_tail_RMSE": hold_tail,
                "selection_score": score,
            }
            leaderboard_rows.append(row)
            if best is None or score > best["selection_score"]:
                best = {**row, "stackers": stackers}

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("selection_score", ascending=False).reset_index(drop=True)
    leaderboard.to_csv(ENSEMBLE_DIR / "train30_validation_holdout_leaderboard.csv", index=False)

    if best is None:
        raise RuntimeError("No ensemble configuration selected.")

    # Refit best config on all validation data.
    final_stackers = fit_surface_stackers(
        val_pred_matrix,
        val_target_norm,
        val_surface_idx,
        np.arange(len(val_surface_idx)),
        best["feature_mode"],
        best["ridge_lambda"],
    )
    test_pred_norm = apply_surface_stackers(test_pred_matrix, test_surface_idx, final_stackers, best["feature_mode"])

    overall, surface_df = compute_metrics_from_arrays(
        test_pred_norm,
        test_target_norm,
        test_score_raw,
        test_surface_idx,
        surface_stats,
    )
    pred_raw = denorm_predictions(test_pred_norm, test_surface_idx, surface_stats)
    bins = score_bin_diagnostics(test_score_raw, pred_raw, ENSEMBLE_DIR / "train30_ensemble_score_bin_diagnostics.csv")

    pd.DataFrame(base_rows).to_csv(ENSEMBLE_DIR / "base_model_test_metrics.csv", index=False)
    pd.DataFrame([overall]).to_csv(ENSEMBLE_DIR / "train30_ensemble_overall_metrics.csv", index=False)
    surface_df.to_csv(ENSEMBLE_DIR / "train30_ensemble_surface_metrics.csv", index=False)

    with open(ENSEMBLE_DIR / "train30_ensemble_stacker_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "selected": {
                "feature_mode": best["feature_mode"],
                "ridge_lambda": best["ridge_lambda"],
                "holdout_R2": best["holdout_R2"],
                "holdout_RMSE": best["holdout_RMSE"],
                "holdout_tail_RMSE": best["holdout_tail_RMSE"],
                "selection_score": best["selection_score"],
            },
            "models": [{"name": m["name"], "checkpoint": m["checkpoint"]} for m in model_infos] + [
                {"name": scmtp_info["name"], "checkpoint": scmtp_info["checkpoint"]}
            ],
            "stackers": final_stackers,
        }, f, indent=2)

    out_df = test_df[["Sequence", "surface", "Score"] + t19.base.SURFACE_FEATURE_COLUMNS].copy()
    out_df["predicted_score_norm"] = test_pred_norm
    out_df["predicted_score"] = pred_raw
    model_names = [m["name"] for m in model_infos] + [scmtp_info["name"]]
    for i, name in enumerate(model_names):
        out_df[f"pred_norm_{name}"] = test_pred_matrix[:, i]
    out_df.to_csv(ENSEMBLE_DIR / "predicted_scores_train30_plus_train28_ensemble.csv", index=False)

    summarize_train30()

    print("\n===== Train30 + Train28 Ensemble Metrics =====")
    print(pd.DataFrame([overall]).round(6))
    print(surface_df.round(6))


# =========================
# Summary
# =========================
def summarize_train30():
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []
    if (MODEL_DIR / "full_test_overall_metrics_calibrated.csv").exists():
        overall = pd.read_csv(MODEL_DIR / "full_test_overall_metrics_calibrated.csv").iloc[0].to_dict()
        surface = pd.read_csv(MODEL_DIR / "full_test_surface_metrics_calibrated.csv")
        bins = pd.read_csv(MODEL_DIR / "full_test_score_bin_diagnostics_calibrated.csv")
        rows.append({
            "model": "Train30_SC_MTP",
            "type": "single_model_candidate",
            "RMSE": float(overall["RMSE"]),
            "MAE": float(overall["MAE"]),
            "R2": float(overall["R2"]),
            "macro_surface_R2": float(surface["R2"].mean()),
            "worst_surface_R2": float(surface["R2"].min()),
            "tail_bin_avg_RMSE": tail_rmse(bins),
            "low_bin_mean_residual": float(bins.iloc[0]["mean_residual"]) if len(bins) else np.nan,
            "high_bin_mean_residual": float(bins.iloc[-1]["mean_residual"]) if len(bins) else np.nan,
        })

    if (ENSEMBLE_DIR / "train30_ensemble_overall_metrics.csv").exists():
        overall = pd.read_csv(ENSEMBLE_DIR / "train30_ensemble_overall_metrics.csv").iloc[0].to_dict()
        surface = pd.read_csv(ENSEMBLE_DIR / "train30_ensemble_surface_metrics.csv")
        bins = pd.read_csv(ENSEMBLE_DIR / "train30_ensemble_score_bin_diagnostics.csv")
        rows.append({
            "model": "Train30_plus_Train28_Ensemble",
            "type": "surfacewise_stacking",
            "RMSE": float(overall["RMSE"]),
            "MAE": float(overall["MAE"]),
            "R2": float(overall["R2"]),
            "macro_surface_R2": float(surface["R2"].mean()),
            "worst_surface_R2": float(surface["R2"].min()),
            "tail_bin_avg_RMSE": tail_rmse(bins),
            "low_bin_mean_residual": float(bins.iloc[0]["mean_residual"]) if len(bins) else np.nan,
            "high_bin_mean_residual": float(bins.iloc[-1]["mean_residual"]) if len(bins) else np.nan,
        })

    if not rows:
        print("[Summary] No Train30 final metrics available yet.")
        return

    df = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    df.to_csv(SAVE_ROOT / "train30_summary.csv", index=False)

    with open(SAVE_ROOT / "train30_best_model.txt", "w", encoding="utf-8") as f:
        best = df.iloc[0]
        f.write(f"Best model: {best['model']}\n")
        f.write(f"Type: {best['type']}\n")
        f.write(f"R2: {best['R2']:.6f}\n")
        f.write(f"RMSE: {best['RMSE']:.6f}\n")
        f.write(f"Macro surface R2: {best['macro_surface_R2']:.6f}\n")
        f.write(f"Worst surface R2: {best['worst_surface_R2']:.6f}\n")
        f.write(f"Tail-bin avg RMSE: {best['tail_bin_avg_RMSE']:.6f}\n")

    print("\n===== Train30 Summary =====")
    print(df.round(6).to_string(index=False))


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="all", choices=["train", "ensemble", "summary", "all"])
    args = parser.parse_args()

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    if args.mode in ["train", "all"]:
        status = train_scmtp()
        if args.mode == "all" and status != "complete":
            summarize_train30()
            print("[Train30] SC-MTP model not complete yet; ensemble will run after completion.")
            return

    if args.mode in ["ensemble", "all"]:
        run_train30_ensemble()

    if args.mode == "summary":
        summarize_train30()


if __name__ == "__main__":
    main()
