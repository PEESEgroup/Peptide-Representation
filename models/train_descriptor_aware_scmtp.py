"""
Train32: Descriptor-aware SC-MTP with k=1 default, optional learnable multi-k gating,
and gated cached-global residual.

Rationale
---------
Train31 ablation showed:
    1. the local motif branch is essential;
    2. surface-conditioned motif selection is useful;
    3. both low-tail and high-tail branches should be retained;
    4. k=1 pooling was stronger than fixed k=1/2/3/4 concatenation;
    5. cached global embedding should be used more carefully, as an optional/gated residual;
    6. descriptor use should be strengthened for future LOSO / new-surface generalization.

Train32 therefore implements:
    - k=1 motif pooling as the default backbone;
    - optional learnable multi-k kernel gating rather than fixed k-concatenation;
    - both low-tail and high-tail branches;
    - surface-conditioned attention;
    - gated global residual instead of direct cached-global concat;
    - descriptor-aware training via strong surface-ID dropout, descriptor-only auxiliary prediction,
      descriptor consistency, and surface descriptor perturbation.

Run examples
------------
Default k=1 Train32:
    python train_sequence_surface_baseline32_descriptor_aware_scmtp.py --variant k1_default

Optional learnable multi-k gate:
    python train_sequence_surface_baseline32_descriptor_aware_scmtp.py --variant multik_gated

Run both:
    python train_sequence_surface_baseline32_descriptor_aware_scmtp.py --variant all

Summarize:
    python train_sequence_surface_baseline32_descriptor_aware_scmtp.py --summary
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import train_sequence_surface_baseline19_cached_ablation as t19
import train_sequence_surface_baseline30_sc_motif_tail_pooling as t30


# =========================
# Paths
# =========================
SAVE_ROOT = Path("seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp")
TRAIN25B_DIR = Path("seq2surface_runs_transf_6suf_real5d_train25_curriculum") / "train25B_finetune_from_train21"
REFERENCE_TRAIN30_DIR = Path("seq2surface_runs_transf_6suf_real5d_train30_sc_motif_tail_pooling")
REFERENCE_TRAIN31_DIR = Path("seq2surface_runs_transf_6suf_real5d_train31_scmtp_ablation")


# =========================
# Runtime controls
# =========================
SEED = 42
FORCE_CPU = False
NUM_WORKERS = 0
PIN_MEMORY = False

MAX_SEQ_LEN = 32
PAD_IDX = 20

# Default training schedule. Increase EPOCHS to 120 and samples to 1_250_000 for
# final paper-quality reruns if server time allows.
EPOCHS = 110
MAX_EPOCHS_PER_RUN = 10
BATCH_SIZE = 512
EVAL_BATCH_SIZE = 4096
TRAIN_SAMPLES_PER_EPOCH = 1_100_000
SURFACE_SAMPLER_ALPHA = 0.08

LOG_EVERY = 300
EVAL_EVERY = 2
TEST_EVERY = 10

WEIGHT_DECAY = 5e-5
GRAD_CLIP_NORM = 1.0

LR_SEQ_FEATURE = 4e-5
LR_SURFACE = 4e-5
LR_MOTIF = 7e-5
LR_PREDICTOR = 7e-5

# Dimensions
SEQ_FEATURE_HIDDEN_DIM = 96
SURFACE_HIDDEN_DIM = 96
AA_EMB_DIM = 64
MOTIF_DIM = 96
MOTIF_POOL_DIM = 160
N_MOTIF_QUERIES = 4
FUSION_DIM = 192
SHARED_HIDDEN_DIM = 512
SHARED_OUT_DIM = 192

# Train32-specific changes
SURFACE_ID_DROPOUT = 0.40
SURFACE_RESIDUAL_WEIGHT = 0.05
TAIL_RESIDUAL_WEIGHT = 0.12

# Descriptor-aware training
DESCRIPTOR_ONLY_MAIN_PROB = 0.20
DESCRIPTOR_ONLY_AUX_WEIGHT = 0.050
DESCRIPTOR_CONSISTENCY_WEIGHT = 0.020
DESCRIPTOR_NOISE_STD = 0.020
CHEM_DESCRIPTOR_DROPOUT = 0.05

# Loss
MACRO_SURFACE_LOSS_WEIGHT = 0.03

SAVE_TEST_PREDICTIONS = True
INIT_SEQ_AND_SURFACE_FROM_TRAIN25B = True


# =========================
# Variant config
# =========================
@dataclass
class Train32Config:
    name: str
    description: str

    # k=1 default. Optional multi-k branch uses learnable kernel gating.
    use_multik_gating: bool = False
    motif_kernels: Tuple[int, ...] = (1,)

    # Always keep both tails and surface-conditioned attention in Train32.
    use_low_tail_branch: bool = True
    use_high_tail_branch: bool = True

    # Gated global residual replaces direct concat.
    use_gated_global_residual: bool = True
    use_global_context_in_motif_bank: bool = False

    # Descriptor-aware training toggles.
    descriptor_only_main_prob: float = DESCRIPTOR_ONLY_MAIN_PROB
    descriptor_only_aux_weight: float = DESCRIPTOR_ONLY_AUX_WEIGHT
    descriptor_consistency_weight: float = DESCRIPTOR_CONSISTENCY_WEIGHT
    descriptor_noise_std: float = DESCRIPTOR_NOISE_STD
    surface_id_dropout: float = SURFACE_ID_DROPOUT


VARIANTS: Dict[str, Train32Config] = {
    "k1_default": Train32Config(
        name="k1_default",
        description="Train32 default: k=1 motif pooling, surface-conditioned attention, low/high-tail branches, gated global residual, and descriptor-aware training.",
        use_multik_gating=False,
        motif_kernels=(1,),
    ),
    "multik_gated": Train32Config(
        name="multik_gated",
        description="Train32 optional variant: learnable surface-conditioned kernel gating over k=1/2/3/4 instead of fixed k-concatenation.",
        use_multik_gating=True,
        motif_kernels=(1, 2, 3, 4),
    ),
}

VARIANT_ORDER = list(VARIANTS.keys())


# =========================
# General utilities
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


def variant_dir(name: str) -> Path:
    return SAVE_ROOT / name


def phase_params(epoch: int):
    if epoch <= int(EPOCHS * 0.55):
        return {
            "phase": "global_descriptor_motif_learning",
            "lr_factor": 1.00,
            "tail_alpha": 0.00,
            "tail_max": 1.00,
            "bin_weight": 0.000,
            "high_tail_weight": 0.000,
            "selection_tail_weight": 0.010,
        }
    if epoch <= int(EPOCHS * 0.88):
        return {
            "phase": "weak_tail_descriptor_tuning",
            "lr_factor": 0.70,
            "tail_alpha": 0.08,
            "tail_max": 1.45,
            "bin_weight": 0.025,
            "high_tail_weight": 0.006,
            "selection_tail_weight": 0.030,
        }
    return {
        "phase": "final_stabilization",
        "lr_factor": 0.35,
        "tail_alpha": 0.025,
        "tail_max": 1.20,
        "bin_weight": 0.005,
        "high_tail_weight": 0.000,
        "selection_tail_weight": 0.015,
    }


def set_optimizer_lrs(optimizer, phase):
    for group in optimizer.param_groups:
        base_lr = float(group.get("base_lr", group["lr"]))
        group["lr"] = base_lr * float(phase["lr_factor"])


def fit_surface_affine_calibration(pred_norm: np.ndarray, target_norm: np.ndarray, surface_idx: np.ndarray):
    calibration = {}
    for surf, idx in t19.base.SURFACE2IDX.items():
        mask = surface_idx == int(idx)
        if mask.sum() < 50:
            calibration[int(idx)] = {"surface": surf, "scale": 1.0, "bias": 0.0}
            continue
        x = pred_norm[mask].astype(np.float64)
        y = target_norm[mask].astype(np.float64)
        xm, ym = x.mean(), y.mean()
        var = np.mean((x - xm) ** 2)
        cov = np.mean((x - xm) * (y - ym))
        scale = cov / (var + 1e-3)
        bias = ym - scale * xm
        calibration[int(idx)] = {
            "surface": surf,
            "scale": float(np.clip(scale, 0.90, 1.10)),
            "bias": float(np.clip(bias, -0.20, 0.20)),
        }
    return calibration


def apply_calibration(pred_norm: np.ndarray, surface_idx: np.ndarray, calibration: Optional[dict]):
    out = pred_norm.astype(np.float32).copy()
    if calibration is None:
        return out
    for idx, params in calibration.items():
        mask = surface_idx == int(idx)
        out[mask] = out[mask] * float(params["scale"]) + float(params["bias"])
    return out


def denorm_predictions(pred_norm: np.ndarray, surface_idx: np.ndarray, surface_stats: dict):
    means = np.zeros(len(t19.base.SURFACE2IDX), dtype=np.float32)
    stds = np.ones(len(t19.base.SURFACE2IDX), dtype=np.float32)
    for surf, idx in t19.base.SURFACE2IDX.items():
        means[idx] = float(surface_stats[surf]["mean"])
        stds[idx] = float(surface_stats[surf]["std"])
    return pred_norm.astype(np.float32) * stds[surface_idx] + means[surface_idx]


def compute_metrics_from_arrays(pred_norm, score_norm, score_raw, surface_idx, surface_stats):
    pred_raw = denorm_predictions(pred_norm, surface_idx, surface_stats)
    err = pred_raw - score_raw
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((score_raw - score_raw.mean()) ** 2))
    overall = {
        "N": int(len(score_raw)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "Mean_Residual": float(np.mean(err)),
        "Median_Abs_Error": float(np.median(np.abs(err))),
    }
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
    return overall, pd.DataFrame(rows).sort_values("surface").reset_index(drop=True), pred_raw


def score_bin_diagnostics(score_raw, pred_raw, n_bins=10, out_path: Optional[Path] = None):
    df = pd.DataFrame({"score_raw": score_raw, "pred_raw": pred_raw})
    df["residual"] = df["pred_raw"] - df["score_raw"]
    df["abs_error"] = np.abs(df["residual"])
    df["score_bin"] = pd.qcut(df["score_raw"], q=n_bins, duplicates="drop")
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


def selection_score(overall: dict, surface_df: pd.DataFrame, bin_df: pd.DataFrame, phase: dict):
    macro_r2 = float(surface_df["R2"].mean())
    trmse = tail_rmse(bin_df)
    tail_score = -trmse / 10.0 if np.isfinite(trmse) else 0.0
    tail_w = float(phase["selection_tail_weight"])
    return (0.92 - tail_w) * float(overall["R2"]) + 0.08 * macro_r2 + tail_w * tail_score


def perturb_surface_descriptors(surface_feats: torch.Tensor, surface_chem_feats: torch.Tensor, cfg: Train32Config, training: bool):
    if not training:
        return surface_feats, surface_chem_feats
    out_feats = surface_feats
    out_chem = surface_chem_feats

    if cfg.descriptor_noise_std > 0:
        out_feats = surface_feats + torch.randn_like(surface_feats) * float(cfg.descriptor_noise_std)
        out_feats = torch.clamp(out_feats, -0.25, 1.25)

    if CHEM_DESCRIPTOR_DROPOUT > 0:
        keep = (torch.rand(out_chem.size(0), out_chem.size(1), device=out_chem.device) > CHEM_DESCRIPTOR_DROPOUT).float()
        out_chem = out_chem * keep

    return out_feats, out_chem


# =========================
# Data
# =========================
def create_loaders():
    train_df, val_df, test_df, surface_stats = t19.prepare_data()
    _, seq_to_id, embeddings = t19.load_cache(t19.CACHE_DIR)

    train_dataset = t30.CachedMotifSurfaceDataset(train_df, seq_to_id, embeddings, max_len=MAX_SEQ_LEN)
    val_dataset = t30.CachedMotifSurfaceDataset(val_df, seq_to_id, embeddings, max_len=MAX_SEQ_LEN)
    test_dataset = t30.CachedMotifSurfaceDataset(test_df, seq_to_id, embeddings, max_len=MAX_SEQ_LEN)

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
# Train32 model components
# =========================
class Train32MotifBank(nn.Module):
    """
    Motif bank with k=1 default. If use_multik_gating=True, k=1/2/3/4 motif tensors
    are combined through a learnable surface-conditioned kernel gate instead of fixed
    concatenation.
    """
    def __init__(
        self,
        cfg: Train32Config,
        aa_vocab_size: int = 21,
        aa_emb_dim: int = AA_EMB_DIM,
        motif_dim: int = MOTIF_DIM,
        max_len: int = MAX_SEQ_LEN,
        global_dim: int = 320,
        surface_dim: int = SURFACE_HIDDEN_DIM,
    ):
        super().__init__()
        self.cfg = cfg
        self.kernels = tuple(cfg.motif_kernels)
        self.use_global_context = bool(cfg.use_global_context_in_motif_bank)

        self.aa_emb = nn.Embedding(aa_vocab_size, aa_emb_dim, padding_idx=PAD_IDX)
        self.pos_emb = nn.Embedding(max_len, aa_emb_dim)
        self.global_to_token = nn.Linear(global_dim, aa_emb_dim) if self.use_global_context else None

        self.convs = nn.ModuleList([
            nn.Conv1d(aa_emb_dim, motif_dim, kernel_size=k, padding=k // 2)
            for k in self.kernels
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(motif_dim) for _ in self.kernels])

        if cfg.use_multik_gating and len(self.kernels) > 1:
            self.kernel_gate = nn.Sequential(
                nn.Linear(surface_dim, 64),
                nn.GELU(),
                nn.Linear(64, len(self.kernels)),
            )
        else:
            self.kernel_gate = None

    def _conv_to_length(self, y, L):
        if y.size(1) > L:
            y = y[:, :L, :]
        elif y.size(1) < L:
            pad = torch.zeros(y.size(0), L - y.size(1), y.size(2), dtype=y.dtype, device=y.device)
            y = torch.cat([y, pad], dim=1)
        return y

    def forward(self, token_ids, token_mask, h_global, surface_emb):
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, L)
        x = self.aa_emb(token_ids) + self.pos_emb(pos)

        if self.global_to_token is not None:
            x = x + self.global_to_token(h_global).unsqueeze(1)

        x = x * token_mask.unsqueeze(-1)
        x_ch = x.transpose(1, 2)

        motif_by_k = []
        for conv, norm in zip(self.convs, self.norms):
            y = conv(x_ch).transpose(1, 2)
            y = self._conv_to_length(y, L)
            y = F.gelu(norm(y))
            y = y * token_mask.unsqueeze(-1)
            motif_by_k.append(y)

        if len(motif_by_k) == 1:
            motifs = motif_by_k[0]
            kernel_weights = None
        else:
            stack = torch.stack(motif_by_k, dim=1)  # [B,K,L,D]
            if self.kernel_gate is not None:
                logits = self.kernel_gate(surface_emb)
                kernel_weights = torch.softmax(logits, dim=-1)  # [B,K]
            else:
                kernel_weights = torch.ones(B, len(motif_by_k), device=token_ids.device) / len(motif_by_k)
            motifs = torch.sum(stack * kernel_weights[:, :, None, None], dim=1)

        return motifs, token_mask, kernel_weights


class SurfaceConditionedMotifPooler(nn.Module):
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
        B, N, D = motifs.shape
        q = self.query_base.unsqueeze(0) + self.surface_to_query(surface_emb).view(B, self.n_queries, D)
        m = self.motif_proj(motifs)
        logits = torch.einsum("bqd,bnd->bqn", q, m) / math.sqrt(D)
        # AMP-safe masked softmax.
        # Train43 uses FP16 autocast, where -1e9 is not representable.
        # Perform masking and softmax in FP32, then restore the input dtype.
        valid_mask = motif_mask.unsqueeze(1).bool()
        logits_fp32 = logits.float().masked_fill(~valid_mask, -1.0e9)
        attn_fp32 = torch.softmax(logits_fp32, dim=-1)
        
        # Explicitly remove probability assigned to padded motif positions.
        # This also safely handles a hypothetically all-masked row.
        attn_fp32 = attn_fp32 * valid_mask.float()
        attn_fp32 = attn_fp32 / (
            attn_fp32.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        )
        attn = attn_fp32.to(dtype=logits.dtype)

        surface_exp = surface_emb.unsqueeze(1).expand(B, N, surface_emb.size(-1))
        gate_logits = self.gate(torch.cat([motifs, surface_exp], dim=-1)).transpose(1, 2)
        gates = torch.sigmoid(gate_logits)

        gated_attn = attn * gates
        gated_attn = gated_attn / gated_attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.einsum("bqn,bnd->bqd", gated_attn, motifs).reshape(B, self.n_queries * D)
        return self.out(pooled), gated_attn


class GatedGlobalResidual(nn.Module):
    """
    Project cached global embedding into the motif representation space and inject it
    as a gated residual rather than direct concatenation.
    """
    def __init__(self, global_dim=320, motif_dim=MOTIF_POOL_DIM, surface_dim=SURFACE_HIDDEN_DIM):
        super().__init__()
        self.global_proj = nn.Sequential(
            nn.Linear(global_dim, motif_dim),
            nn.LayerNorm(motif_dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(motif_dim + global_dim + surface_dim, motif_dim),
            nn.GELU(),
            nn.Linear(motif_dim, motif_dim),
            nn.Sigmoid(),
        )

    def forward(self, motif_pool, h_global, surface_emb):
        g = self.global_proj(h_global)
        gate = self.gate(torch.cat([motif_pool, h_global, surface_emb], dim=-1))
        return motif_pool + gate * g, gate


class Train32SCMTPModel(nn.Module):
    def __init__(self, cfg: Train32Config):
        super().__init__()
        self.cfg = cfg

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
            surface_id_dropout=cfg.surface_id_dropout,
        )

        self.motif_bank = Train32MotifBank(cfg)
        self.base_pooler = SurfaceConditionedMotifPooler()
        self.low_tail_pooler = SurfaceConditionedMotifPooler()
        self.high_tail_pooler = SurfaceConditionedMotifPooler()
        self.global_residual = GatedGlobalResidual() if cfg.use_gated_global_residual else None

        seq_input_dim = MOTIF_POOL_DIM + SEQ_FEATURE_HIDDEN_DIM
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
        disable_surface_id: bool = False,
        return_aux: bool = False,
    ):
        seq_feat_emb = self.seq_feature_encoder(seq_feats)
        surf_emb = self.surface_encoder(
            surface_idx,
            surface_family_idx,
            surface_feats,
            surface_chem_feats,
            disable_surface_id=disable_surface_id,
        )

        motifs, motif_mask, kernel_weights = self.motif_bank(token_ids, token_mask, h_seq, surf_emb)

        base_pool, base_attn = self.base_pooler(motifs, motif_mask, surf_emb)
        low_pool, low_attn = self.low_tail_pooler(motifs, motif_mask, surf_emb)
        high_pool, high_attn = self.high_tail_pooler(motifs, motif_mask, surf_emb)

        if self.global_residual is not None:
            base_pool, global_gate = self.global_residual(base_pool, h_seq, surf_emb)
        else:
            global_gate = None

        seq_repr = torch.cat([base_pool, seq_feat_emb], dim=-1)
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
                "low_residual": low_res,
                "high_residual": high_res,
                "base_attn": base_attn,
                "low_attn": low_attn,
                "high_attn": high_attn,
                "kernel_weights": kernel_weights,
                "global_gate": global_gate,
            }
        return pred


def initialize_from_train25b(model: Train32SCMTPModel, device):
    if not INIT_SEQ_AND_SURFACE_FROM_TRAIN25B:
        return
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
        print("[Init] Train25B checkpoint not found. Using fresh seq/surface encoders.")
        return

    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        if "seq_feature_encoder" in ckpt:
            model.seq_feature_encoder.load_state_dict(ckpt["seq_feature_encoder"], strict=False)
            print("[Init] Loaded seq_feature_encoder from Train25B.")
        if "surface_encoder" in ckpt:
            # Strict=False because surface_id_dropout differs but parameters match.
            model.surface_encoder.load_state_dict(ckpt["surface_encoder"], strict=False)
            print("[Init] Loaded surface_encoder from Train25B.")
    except Exception as exc:
        print("[Init][WARN] Could not initialize from Train25B:", exc)


# =========================
# Loss and evaluation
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


def base_supervised_loss(pred, target, surface_idx, phase):
    per = (pred - target) ** 2

    if phase["tail_alpha"] > 0:
        w = 1.0 + float(phase["tail_alpha"]) * torch.abs(target)
        w = torch.clamp(w, 1.0, float(phase["tail_max"]))
    else:
        w = torch.ones_like(target)

    global_loss = (per * w).sum() / w.sum().clamp_min(1e-8)
    macro_loss = macro_surface_loss(per * w, surface_idx)
    loss = global_loss + MACRO_SURFACE_LOSS_WEIGHT * macro_loss

    bin_loss = pred.new_tensor(0.0)
    if phase["bin_weight"] > 0:
        bin_loss = score_bin_macro_loss(per * w, target)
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
        "bin": bin_loss.detach(),
        "high_tail": high_loss.detach(),
    }


def train32_loss(model, batch_inputs: dict, target, surface_idx, phase, cfg: Train32Config):
    # Main path: sometimes force descriptor-only surface representation to make
    # the primary prediction robust without surface ID.
    disable_main = bool(random.random() < float(cfg.descriptor_only_main_prob))

    pred, aux = model(
        batch_inputs["h_seq"],
        batch_inputs["token_ids"],
        batch_inputs["token_mask"],
        batch_inputs["seq_feats"],
        batch_inputs["surface_idx"],
        batch_inputs["surface_family_idx"],
        batch_inputs["surface_feats"],
        batch_inputs["surface_chem_feats"],
        disable_surface_id=disable_main,
        return_aux=True,
    )
    loss, parts = base_supervised_loss(pred, target, surface_idx, phase)

    desc_loss = pred.new_tensor(0.0)
    consistency_loss = pred.new_tensor(0.0)

    if cfg.descriptor_only_aux_weight > 0 or cfg.descriptor_consistency_weight > 0:
        pred_desc = model(
            batch_inputs["h_seq"],
            batch_inputs["token_ids"],
            batch_inputs["token_mask"],
            batch_inputs["seq_feats"],
            batch_inputs["surface_idx"],
            batch_inputs["surface_family_idx"],
            batch_inputs["surface_feats"],
            batch_inputs["surface_chem_feats"],
            disable_surface_id=True,
            return_aux=False,
        )
        desc_loss = F.mse_loss(pred_desc, target)
        consistency_loss = F.mse_loss(pred_desc, pred.detach())

        loss = (
            loss
            + float(cfg.descriptor_only_aux_weight) * desc_loss
            + float(cfg.descriptor_consistency_weight) * consistency_loss
        )

    parts["descriptor_aux"] = desc_loss.detach()
    parts["descriptor_consistency"] = consistency_loss.detach()
    parts["main_descriptor_only"] = torch.tensor(float(disable_main), device=target.device)

    return loss, parts, pred, aux


@torch.no_grad()
def collect_predictions(model: Train32SCMTPModel, loader, device):
    model.eval()
    pred_list, score_norm_list, score_raw_list, surface_idx_list = [], [], [], []
    low_gate_list, high_gate_list = [], []
    kernel_weight_list = []
    global_gate_mean_list = []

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

        pred, aux = model(
            h_seq,
            token_ids,
            token_mask,
            seq_feats,
            surface_idx_t,
            surface_family_idx_t,
            surface_feats,
            surface_chem_feats,
            disable_surface_id=False,
            return_aux=True,
        )

        pred_list.append(pred.detach().cpu().numpy().astype(np.float32))
        score_norm_list.append(score_norm.numpy().astype(np.float32))
        score_raw_list.append(score_raw.numpy().astype(np.float32))
        surface_idx_list.append(surface_idx.numpy().astype(np.int64))
        low_gate_list.append(aux["low_gate"].detach().cpu().numpy().astype(np.float32))
        high_gate_list.append(aux["high_gate"].detach().cpu().numpy().astype(np.float32))

        if aux.get("kernel_weights") is not None:
            kernel_weight_list.append(aux["kernel_weights"].detach().cpu().numpy().astype(np.float32))
        if aux.get("global_gate") is not None:
            global_gate_mean_list.append(aux["global_gate"].detach().mean(dim=1).cpu().numpy().astype(np.float32))

    out = {
        "pred_norm": np.concatenate(pred_list),
        "score_norm": np.concatenate(score_norm_list),
        "score_raw": np.concatenate(score_raw_list),
        "surface_idx": np.concatenate(surface_idx_list),
        "low_tail_gate": np.concatenate(low_gate_list),
        "high_tail_gate": np.concatenate(high_gate_list),
    }
    if kernel_weight_list:
        out["kernel_weights"] = np.concatenate(kernel_weight_list, axis=0)
    if global_gate_mean_list:
        out["global_gate_mean"] = np.concatenate(global_gate_mean_list)
    return out


def evaluate_model(model, loader, surface_stats, device, calibration=None):
    pred = collect_predictions(model, loader, device)
    pred_norm = pred["pred_norm"]
    if calibration is not None:
        pred_norm = apply_calibration(pred_norm, pred["surface_idx"], calibration)
    overall, surface_df, pred_raw = compute_metrics_from_arrays(
        pred_norm,
        pred["score_norm"],
        pred["score_raw"],
        pred["surface_idx"],
        surface_stats,
    )
    bins = score_bin_diagnostics(pred["score_raw"], pred_raw)
    return overall, surface_df, bins, pred, pred_raw


# =========================
# Train variant
# =========================
def train_variant(variant_name: str):
    if variant_name not in VARIANTS:
        raise ValueError(f"Unknown Train32 variant: {variant_name}. Choose from {VARIANT_ORDER}")

    cfg = VARIANTS[variant_name]
    set_seed(SEED + 100 * VARIANT_ORDER.index(variant_name))
    device = get_device()

    out_dir = variant_dir(variant_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "full_test_overall_metrics_calibrated.csv").exists():
        print(f"[Train32 {variant_name}] Final metrics already exist. Skipping.")
        return "complete"

    train_df, val_df, test_df, surface_stats, train_loader, val_loader, test_loader = create_loaders()

    with open(out_dir / "train32_config.json", "w", encoding="utf-8") as f:
        json.dump({
            **asdict(cfg),
            "epochs": EPOCHS,
            "max_epochs_per_run": MAX_EPOCHS_PER_RUN,
            "batch_size": BATCH_SIZE,
            "train_samples_per_epoch": TRAIN_SAMPLES_PER_EPOCH,
            "surface_sampler_alpha": SURFACE_SAMPLER_ALPHA,
            "purpose": "Train32 descriptor-aware SC-MTP",
        }, f, indent=2)

    model = Train32SCMTPModel(cfg).to(device)
    initialize_from_train25b(model, device)

    optimizer = make_adamw_optimizer([
        {"params": list(model.seq_feature_encoder.parameters()), "lr": LR_SEQ_FEATURE, "base_lr": LR_SEQ_FEATURE, "weight_decay": WEIGHT_DECAY},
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

    best_path = out_dir / "best_train32_model.pt"
    best_cal_path = out_dir / "best_train32_model_calibrated.pt"
    last_path = out_dir / "last_train32_model.pt"

    start_epoch = 1
    best_score = -float("inf")
    best_val_r2 = -float("inf")
    history = {
        "epoch": [],
        "phase": [],
        "train_loss": [],
        "val_R2": [],
        "val_RMSE": [],
        "val_macro_surface_R2": [],
        "test_R2": [],
        "test_RMSE": [],
        "selection_score": [],
        "tail_RMSE": [],
    }

    if last_path.exists():
        print(f"[Train32 {variant_name}] Resuming from {last_path}")
        last = torch.load(last_path, map_location=device)
        model.load_state_dict(last["model"])
        if last.get("optimizer") is not None:
            optimizer.load_state_dict(last["optimizer"])
        start_epoch = int(last.get("epoch", 0)) + 1
        best_score = float(last.get("best_selection_score", best_score))
        best_val_r2 = float(last.get("best_val_r2", best_val_r2))
        history = last.get("history", history)

    end_epoch = min(EPOCHS, start_epoch + MAX_EPOCHS_PER_RUN - 1)
    print(f"\n========== Train32 variant: {variant_name} ==========")
    print(cfg.description)
    print(f"Rows train/val/test: {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")
    print(f"Epochs {start_epoch} to {end_epoch} / {EPOCHS}")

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

            surface_feats_aug, surface_chem_aug = perturb_surface_descriptors(
                surface_feats,
                surface_chem_feats,
                cfg,
                training=True,
            )

            batch_inputs = {
                "h_seq": h_seq,
                "token_ids": token_ids,
                "token_mask": token_mask,
                "seq_feats": seq_feats,
                "surface_idx": surface_idx,
                "surface_family_idx": surface_family_idx,
                "surface_feats": surface_feats_aug,
                "surface_chem_feats": surface_chem_aug,
            }

            optimizer.zero_grad(set_to_none=True)

            loss, parts, pred, aux = train32_loss(model, batch_inputs, score_norm, surface_idx, phase, cfg)

            if not torch.isfinite(loss):
                print(f"[Train32 {variant_name}][NaN] epoch={epoch}, batch={batch_idx}")
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            running += float(loss.detach().cpu().item()) * h_seq.size(0)
            seen += h_seq.size(0)

            if (batch_idx + 1) % LOG_EVERY == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"[Train32 {variant_name}] Epoch {epoch:03d} | Batch {batch_idx+1:05d}/{len(train_loader):05d} "
                    f"| phase {phase['phase']} | loss {float(loss.detach().cpu().item()):.5f} "
                    f"| global {float(parts['global']):.5f} | macro {float(parts['macro']):.5f} "
                    f"| bin {float(parts['bin']):.5f} | high {float(parts['high_tail']):.5f} "
                    f"| desc {float(parts['descriptor_aux']):.5f} | cons {float(parts['descriptor_consistency']):.5f}"
                )

        train_loss = running / max(seen, 1)
        val_R2 = test_R2 = val_RMSE = test_RMSE = float("nan")
        val_macro_r2 = score = trmse = float("nan")

        if epoch == 1 or epoch == EPOCHS or epoch % EVAL_EVERY == 0:
            val_overall, val_surface, val_bins, val_pred, _ = evaluate_model(model, val_loader, surface_stats, device)
            val_R2 = val_overall["R2"]
            val_RMSE = val_overall["RMSE"]
            val_macro_r2 = float(val_surface["R2"].mean())
            trmse = tail_rmse(val_bins)
            score = selection_score(val_overall, val_surface, val_bins, phase)

            print(
                f"[Train32 {variant_name}][Eval] Epoch {epoch:03d} | val_R2 {val_R2:.6f} "
                f"| val_RMSE {val_RMSE:.4f} | macro_R2 {val_macro_r2:.6f} "
                f"| tail_RMSE {trmse:.4f} | score {score:.6f}"
            )

            need_test = epoch == 1 or epoch == EPOCHS or epoch % TEST_EVERY == 0 or score > best_score
            test_overall = None
            test_surface = None
            if need_test:
                test_overall, test_surface, test_bins, _, _ = evaluate_model(model, test_loader, surface_stats, device)
                test_R2 = test_overall["R2"]
                test_RMSE = test_overall["RMSE"]
                print(
                    f"[Train32 {variant_name}][Test] Epoch {epoch:03d} | test_R2 {test_R2:.6f} "
                    f"| test_RMSE {test_RMSE:.4f}"
                )
                print(test_surface[["surface", "N", "RMSE", "R2"]].round(4).to_string(index=False))

            if score > best_score:
                best_score = score
                best_val_r2 = val_R2
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "variant_config": asdict(cfg),
                    "surface_target_stats": surface_stats,
                    "surface_feature_columns": t19.base.SURFACE_FEATURE_COLUMNS,
                    "seq_feature_columns": t19.EXT_SEQ_FEATURE_COLUMNS,
                    "surface2idx": t19.base.SURFACE2IDX,
                    "surface_family2idx": t19.base.SURFACE_FAMILY2IDX,
                    "surface_to_family": t19.base.SURFACE_TO_FAMILY,
                    "polymer_chemistry_feature_columns": t19.base.POLYMER_CHEMISTRY_FEATURE_COLUMNS,
                    "surface_chemistry_features": t19.base.SURFACE_CHEMISTRY_FEATURES,
                    "model_type": "train32_descriptor_aware_scmtp",
                    "cache_dir": str(t19.CACHE_DIR),
                    "best_selection_score": best_score,
                    "best_val_r2": best_val_r2,
                    "val_metrics": val_overall,
                    "test_metrics": test_overall,
                }, best_path)
                val_bins.to_csv(out_dir / f"best_val_score_bin_diagnostics_epoch_{epoch:03d}.csv", index=False)
                print(f"[Train32 {variant_name}] Saved new best. selection_score={best_score:.6f}")

        history["epoch"].append(epoch)
        history["phase"].append(phase["phase"])
        history["train_loss"].append(train_loss)
        history["val_R2"].append(val_R2)
        history["val_RMSE"].append(val_RMSE)
        history["val_macro_surface_R2"].append(val_macro_r2)
        history["test_R2"].append(test_R2)
        history["test_RMSE"].append(test_RMSE)
        history["selection_score"].append(score)
        history["tail_RMSE"].append(trmse)

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "variant_config": asdict(cfg),
            "surface_target_stats": surface_stats,
            "best_selection_score": best_score,
            "best_val_r2": best_val_r2,
            "model_type": "train32_descriptor_aware_scmtp",
        }, last_path)

        pd.DataFrame(history).to_csv(out_dir / "train32_loss_history.csv", index=False)
        print(
            f"[Train32 {variant_name}][Epoch] {epoch:03d} | train_loss {train_loss:.6f} "
            f"| val_R2 {val_R2:.6f} | test_R2 {test_R2:.6f}"
        )

    if end_epoch < EPOCHS:
        print(f"[Train32 {variant_name}] Clean pause at epoch {end_epoch}. Re-run to continue.")
        summarize_train32_results()
        return "partial"

    final_evaluate_variant(cfg, out_dir, best_path, best_cal_path, val_loader, test_loader, test_df, surface_stats, device)
    summarize_train32_results()
    return "complete"


def final_evaluate_variant(cfg, out_dir, best_path, best_cal_path, val_loader, test_loader, test_df, surface_stats, device):
    print(f"\n========== Final evaluation: Train32 {cfg.name} ==========")
    best = torch.load(best_path, map_location=device)
    model = Train32SCMTPModel(cfg).to(device)
    model.load_state_dict(best["model"])
    model.eval()

    val_overall, val_surface, val_bins, val_pred, _ = evaluate_model(model, val_loader, surface_stats, device)
    calibration = fit_surface_affine_calibration(
        val_pred["pred_norm"],
        val_pred["score_norm"],
        val_pred["surface_idx"],
    )

    uncal_overall, uncal_surface, uncal_bins, test_pred, uncal_raw = evaluate_model(model, test_loader, surface_stats, device)
    cal_overall, cal_surface, cal_bins, test_pred2, cal_raw = evaluate_model(
        model, test_loader, surface_stats, device, calibration=calibration
    )

    pd.DataFrame([uncal_overall]).to_csv(out_dir / "full_test_overall_metrics_uncalibrated.csv", index=False)
    uncal_surface.to_csv(out_dir / "full_test_surface_metrics_uncalibrated.csv", index=False)
    uncal_bins.to_csv(out_dir / "full_test_score_bin_diagnostics_uncalibrated.csv", index=False)

    pd.DataFrame([cal_overall]).to_csv(out_dir / "full_test_overall_metrics_calibrated.csv", index=False)
    cal_surface.to_csv(out_dir / "full_test_surface_metrics_calibrated.csv", index=False)
    cal_bins.to_csv(out_dir / "full_test_score_bin_diagnostics_calibrated.csv", index=False)

    pd.DataFrame([{"surface_idx": k, **v} for k, v in calibration.items()]).to_csv(
        out_dir / "surface_affine_calibration.csv", index=False
    )

    if "kernel_weights" in test_pred:
        kw = test_pred["kernel_weights"]
        pd.DataFrame(kw, columns=[f"k{k}" for k in cfg.motif_kernels]).assign(
            surface_idx=test_pred["surface_idx"]
        ).to_csv(out_dir / "test_kernel_weights.csv", index=False)

        rows = []
        for idx, surf in t19.base.IDX2SURFACE.items():
            mask = test_pred["surface_idx"] == idx
            if mask.any():
                vals = kw[mask].mean(axis=0)
                row = {"surface": surf}
                for k, v in zip(cfg.motif_kernels, vals):
                    row[f"k{k}_mean_weight"] = float(v)
                rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / "test_kernel_weights_by_surface.csv", index=False)

    if "global_gate_mean" in test_pred:
        pd.DataFrame({
            "surface_idx": test_pred["surface_idx"],
            "global_gate_mean": test_pred["global_gate_mean"],
        }).to_csv(out_dir / "test_global_gate_mean.csv", index=False)

    if SAVE_TEST_PREDICTIONS:
        out_df = test_df[["Sequence", "surface", "Score"] + t19.base.SURFACE_FEATURE_COLUMNS].copy()
        out_df["predicted_score_norm_uncalibrated"] = test_pred["pred_norm"]
        out_df["predicted_score_uncalibrated"] = uncal_raw
        out_df["predicted_score_norm"] = apply_calibration(test_pred["pred_norm"], test_pred["surface_idx"], calibration)
        out_df["predicted_score"] = cal_raw
        out_df["low_tail_gate"] = test_pred["low_tail_gate"]
        out_df["high_tail_gate"] = test_pred["high_tail_gate"]
        if "global_gate_mean" in test_pred:
            out_df["global_gate_mean"] = test_pred["global_gate_mean"]
        out_df.to_csv(out_dir / f"predicted_scores_train32_{cfg.name}.csv", index=False)

    best["surface_affine_calibration"] = calibration
    best["calibrated_test_metrics"] = cal_overall
    best["calibrated_surface_metrics"] = cal_surface.to_dict("records")
    torch.save(best, best_cal_path)

    print(f"[Train32 {cfg.name}] Calibrated:", cal_overall)
    print(cal_surface.round(4).to_string(index=False))


# =========================
# Summary
# =========================
def add_result_row(rows, variant, description, root, reference_only=False, metrics_prefix="full_test"):
    p = root / "full_test_overall_metrics_calibrated.csv"
    sp = root / "full_test_surface_metrics_calibrated.csv"
    bp = root / "full_test_score_bin_diagnostics_calibrated.csv"
    hp = root / "train32_loss_history.csv"

    if not p.exists():
        hist = pd.read_csv(hp) if hp.exists() else None
        if hist is not None and len(hist):
            last = hist.iloc[-1].to_dict()
            rows.append({
                "variant": variant,
                "description": description,
                "status": "partial",
                "last_epoch": int(last.get("epoch", 0)),
                "last_val_R2": float(last.get("val_R2", np.nan)),
                "last_test_R2": float(last.get("test_R2", np.nan)),
                "reference_only": reference_only,
            })
        else:
            rows.append({
                "variant": variant,
                "description": description,
                "status": "not_started",
                "reference_only": reference_only,
            })
        return

    overall = pd.read_csv(p).iloc[0].to_dict()
    surface = pd.read_csv(sp) if sp.exists() else pd.DataFrame()
    bins = pd.read_csv(bp) if bp.exists() else pd.DataFrame()

    row = {
        "variant": variant,
        "description": description,
        "status": "complete",
        "RMSE": float(overall.get("RMSE", np.nan)),
        "MAE": float(overall.get("MAE", np.nan)),
        "R2": float(overall.get("R2", np.nan)),
        "Mean_Residual": float(overall.get("Mean_Residual", np.nan)),
        "Median_Abs_Error": float(overall.get("Median_Abs_Error", np.nan)),
        "macro_surface_R2": float(surface["R2"].mean()) if len(surface) else np.nan,
        "worst_surface_R2": float(surface["R2"].min()) if len(surface) else np.nan,
        "tail_bin_avg_RMSE": tail_rmse(bins) if len(bins) else np.nan,
        "low_bin_mean_residual": float(bins.iloc[0]["mean_residual"]) if len(bins) >= 2 else np.nan,
        "high_bin_mean_residual": float(bins.iloc[-1]["mean_residual"]) if len(bins) >= 2 else np.nan,
        "reference_only": reference_only,
    }

    if len(surface):
        for _, sr in surface.iterrows():
            surf = str(sr["surface"]).upper()
            row[f"{surf}_R2"] = float(sr["R2"])
            row[f"{surf}_RMSE"] = float(sr["RMSE"])

    rows.append(row)


def summarize_train32_results():
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []

    for name in VARIANT_ORDER:
        cfg = VARIANTS[name]
        add_result_row(rows, name, cfg.description, variant_dir(name), reference_only=False)

    # Existing Train30 single-model reference.
    ref_single = REFERENCE_TRAIN30_DIR / "scmtp_model"
    if (ref_single / "full_test_overall_metrics_calibrated.csv").exists():
        add_result_row(rows, "Reference_Train30_SC_MTP", "Existing Train30 full SC-MTP reference", ref_single, reference_only=True)

    # Existing Train31 best variants if available.
    ref31 = REFERENCE_TRAIN31_DIR / "train31_ablation_summary.csv"
    if ref31.exists():
        df31 = pd.read_csv(ref31)
        for var in ["F_single_residue_pooling", "G_motif_only_no_global_embedding"]:
            sub = df31[(df31["variant"] == var) & (df31.get("status", "complete") == "complete")]
            if len(sub):
                r = sub.iloc[0].to_dict()
                rows.append({
                    "variant": f"Reference_Train31_{var}",
                    "description": "Existing Train31 ablation reference",
                    "status": "complete",
                    "RMSE": float(r.get("RMSE", np.nan)),
                    "MAE": float(r.get("MAE", np.nan)),
                    "R2": float(r.get("R2", np.nan)),
                    "macro_surface_R2": float(r.get("macro_surface_R2", np.nan)),
                    "worst_surface_R2": float(r.get("worst_surface_R2", np.nan)),
                    "tail_bin_avg_RMSE": float(r.get("tail_bin_avg_RMSE", np.nan)),
                    "reference_only": True,
                })

    df = pd.DataFrame(rows)

    # Deltas vs Train30 reference if available.
    ref = df[(df["variant"] == "Reference_Train30_SC_MTP") & (df["status"] == "complete")]
    if len(ref) and "R2" in df.columns:
        ref_r2 = float(ref.iloc[0]["R2"])
        ref_rmse = float(ref.iloc[0]["RMSE"])
        df["delta_R2_vs_Train30"] = pd.to_numeric(df.get("R2"), errors="coerce") - ref_r2
        df["delta_RMSE_vs_Train30"] = pd.to_numeric(df.get("RMSE"), errors="coerce") - ref_rmse

    df.to_csv(SAVE_ROOT / "train32_summary.csv", index=False)

    complete = df[df["status"] == "complete"].copy()
    if len(complete) and "R2" in complete.columns:
        complete = complete.sort_values("R2", ascending=False)
        complete.to_csv(SAVE_ROOT / "train32_leaderboard.csv", index=False)
        best = complete.iloc[0]
        with open(SAVE_ROOT / "train32_best_model.txt", "w", encoding="utf-8") as f:
            f.write(f"Best complete model: {best['variant']}\n")
            f.write(f"R2: {best.get('R2', np.nan):.6f}\n")
            f.write(f"RMSE: {best.get('RMSE', np.nan):.6f}\n")
            f.write(f"Macro surface R2: {best.get('macro_surface_R2', np.nan):.6f}\n")
            f.write(f"Worst surface R2: {best.get('worst_surface_R2', np.nan):.6f}\n")
            f.write(f"Tail-bin avg RMSE: {best.get('tail_bin_avg_RMSE', np.nan):.6f}\n")

    print("\n===== Train32 Summary =====")
    cols = [
        "variant", "status", "RMSE", "MAE", "R2", "macro_surface_R2",
        "worst_surface_R2", "tail_bin_avg_RMSE", "delta_R2_vs_Train30",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].round(6).to_string(index=False))
    return df


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="all", choices=VARIANT_ORDER + ["all"], help="Train32 variant to train.")
    parser.add_argument("--summary", action="store_true", help="Only summarize existing results.")
    args = parser.parse_args()

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    if args.summary:
        summarize_train32_results()
        return

    if args.variant == "all":
        for name in VARIANT_ORDER:
            status = train_variant(name)
            summarize_train32_results()
            if status != "complete":
                print(f"[Train32] Variant {name} is not complete. Stop here; rerun to continue.")
                return
    else:
        train_variant(args.variant)
        summarize_train32_results()


if __name__ == "__main__":
    main()
