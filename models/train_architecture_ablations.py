"""
Train31: Train30 SC-MTP ablation suite.

Ablations:
    A. full_scmtp
       Full Train30 surface-conditioned motif-tail pooling.
       By default, this row reuses existing Train30 metrics if available.

    B. no_high_tail
       Remove the high-score / weak-binding tail motif branch.

    C. no_low_tail
       Remove the low-score / strong-binding tail motif branch.

    D. no_surface_conditioned_attention
       Keep motif query pooling, but remove surface-conditioned query/gate modulation.

    E. normal_motif_pooling
       Replace surface-conditioned motif pooling with ordinary masked motif mean pooling.

    F. single_residue_only
       Remove k=2/3/4 motif windows and keep only k=1 residue-level token pooling.

    G. no_cached_global_embedding
       Remove cached global sequence embedding from the predictor and motif branch.
       The model keeps motif pooling + explicit sequence features + surface encoder.

    H. no_motif_branch
       Remove the motif branch and keep cached global sequence embedding + explicit sequence features
       with the same surface encoder and fusion/prediction framework.

Purpose:
    Train30 improved strongly, but full sanity checks suggested that the current split is largely
    local sequence-space interpolation. This ablation suite identifies which architectural pieces
    drive the gain: motif order, surface-conditioned pooling, tail branches, and cached global
    embedding.

Run examples:
    python train_sequence_surface_baseline31_train30_ablation.py --mode variant --variant no_high_tail
    python train_sequence_surface_baseline31_train30_ablation.py --mode all
    python train_sequence_surface_baseline31_train30_ablation.py --mode summary

Prerequisites:
    train_sequence_surface_baseline30_sc_motif_tail_pooling.py
    train_sequence_surface_baseline19_cached_ablation.py
    train_sequence_surface_baseline18_moe_surface.py
    Existing sequence cache:
        seq2surface_runs_transf_6suf_real5d_train17_v2_cached_stronger/sequence_cache
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_sequence_surface_baseline19_cached_ablation as t19
import train_sequence_surface_baseline30_sc_motif_tail_pooling as t30


# =========================
# Paths
# =========================
SAVE_ROOT = Path("seq2surface_runs_transf_6suf_real5d_train31_ablation_scmtp")
ABLATION_ROOT = SAVE_ROOT / "variants"
BASE_TRAIN30_DIR = Path("seq2surface_runs_transf_6suf_real5d_train30_sc_motif_tail_pooling") / "scmtp_model"

# =========================
# Runtime settings
# =========================
SEED = 42
FORCE_CPU = False
MAX_EPOCHS = 120
MAX_EPOCHS_PER_RUN = 12
LOG_EVERY = 250
EVAL_EVERY = 2
TEST_EVERY = 10
GRAD_CLIP_NORM = 1.0
WEIGHT_DECAY = 5e-5

# Reuse original Train30 full model as ablation A when available.
# This avoids retraining the identical full model and anchors all ablations to the validated Train30 result.
USE_EXISTING_TRAIN30_FULL_AS_A = True

# Dimensions match Train30.
SEQ_FEATURE_HIDDEN_DIM = t30.SEQ_FEATURE_HIDDEN_DIM
SURFACE_HIDDEN_DIM = t30.SURFACE_HIDDEN_DIM
AA_EMB_DIM = t30.AA_EMB_DIM
MOTIF_DIM = t30.MOTIF_DIM
MOTIF_POOL_DIM = t30.MOTIF_POOL_DIM
N_MOTIF_QUERIES = t30.N_MOTIF_QUERIES
FUSION_DIM = t30.FUSION_DIM
SHARED_HIDDEN_DIM = t30.SHARED_HIDDEN_DIM
SHARED_OUT_DIM = t30.SHARED_OUT_DIM
PAD_IDX = t30.PAD_IDX
MAX_SEQ_LEN = t30.MAX_SEQ_LEN
SURFACE_ID_DROPOUT = t30.SURFACE_ID_DROPOUT
SURFACE_RESIDUAL_WEIGHT = t30.SURFACE_RESIDUAL_WEIGHT
TAIL_RESIDUAL_WEIGHT = t30.TAIL_RESIDUAL_WEIGHT

LR_SEQ_FEATURE = t30.LR_SEQ_FEATURE
LR_SURFACE = t30.LR_SURFACE
LR_MOTIF = t30.LR_MOTIF
LR_PREDICTOR = t30.LR_PREDICTOR


@dataclass
class AblationConfig:
    key: str
    label: str
    description: str
    use_motif_branch: bool = True
    use_surface_conditioned_pooling: bool = True
    use_normal_motif_pooling: bool = False
    motif_kernels: Tuple[int, ...] = (1, 2, 3, 4)
    use_cached_global_embedding: bool = True
    use_global_context_in_motif_bank: bool = True
    use_low_tail_branch: bool = True
    use_high_tail_branch: bool = True
    seed_offset: int = 0


ABLATIONS: Dict[str, AblationConfig] = {
    "full_scmtp": AblationConfig(
        key="full_scmtp",
        label="A. Full SC-MTP",
        description="Full surface-conditioned motif-tail pooling baseline.",
        seed_offset=0,
    ),
    "no_high_tail": AblationConfig(
        key="no_high_tail",
        label="B. No high-tail branch",
        description="Remove high-score / weak-binding tail branch.",
        use_high_tail_branch=False,
        seed_offset=1,
    ),
    "no_low_tail": AblationConfig(
        key="no_low_tail",
        label="C. No low-tail branch",
        description="Remove low-score / strong-binding tail branch.",
        use_low_tail_branch=False,
        seed_offset=2,
    ),
    "no_surface_conditioned_attention": AblationConfig(
        key="no_surface_conditioned_attention",
        label="D. No surface-conditioned attention",
        description="Use query-based motif pooling but remove surface-conditioned query/gate modulation.",
        use_surface_conditioned_pooling=False,
        seed_offset=3,
    ),
    "normal_motif_pooling": AblationConfig(
        key="normal_motif_pooling",
        label="E. Normal motif pooling",
        description="Replace surface-conditioned motif pooling with masked mean motif pooling.",
        use_normal_motif_pooling=True,
        use_surface_conditioned_pooling=False,
        seed_offset=4,
    ),
    "single_residue_only": AblationConfig(
        key="single_residue_only",
        label="F. k=1 only",
        description="Remove k=2/3/4 motif windows and keep only single-residue token pooling.",
        motif_kernels=(1,),
        seed_offset=5,
    ),
    "no_cached_global_embedding": AblationConfig(
        key="no_cached_global_embedding",
        label="G. No cached global embedding",
        description="Remove cached global sequence embedding; keep motif pooling and explicit sequence features.",
        use_cached_global_embedding=False,
        use_global_context_in_motif_bank=False,
        seed_offset=6,
    ),
    "no_motif_branch": AblationConfig(
        key="no_motif_branch",
        label="H. No motif branch",
        description="Remove motif branch; keep cached global embedding and explicit sequence features.",
        use_motif_branch=False,
        use_low_tail_branch=False,
        use_high_tail_branch=False,
        seed_offset=7,
    ),
}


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


def set_optimizer_lrs(optimizer, phase: dict):
    for group in optimizer.param_groups:
        base_lr = float(group.get("base_lr", group["lr"]))
        group["lr"] = base_lr * float(phase["lr_factor"])


def get_trainable_params(optimizer):
    return [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]


def variant_dir(key: str) -> Path:
    return ABLATION_ROOT / key


# =========================
# Poolers and model
# =========================
class AblationMotifConvBank(nn.Module):
    def __init__(self, kernels=(1, 2, 3, 4), use_global_context: bool = True):
        super().__init__()
        self.max_len = MAX_SEQ_LEN
        self.kernels = tuple(kernels)
        self.use_global_context = bool(use_global_context)
        self.aa_emb = nn.Embedding(21, AA_EMB_DIM, padding_idx=PAD_IDX)
        self.pos_emb = nn.Embedding(MAX_SEQ_LEN, AA_EMB_DIM)
        if self.use_global_context:
            self.global_to_token = nn.Linear(t19.base.CACHE_EMBED_DIM, AA_EMB_DIM)
        else:
            self.global_to_token = None
        self.convs = nn.ModuleList([
            nn.Conv1d(AA_EMB_DIM, MOTIF_DIM, kernel_size=k, padding=k // 2)
            for k in self.kernels
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(MOTIF_DIM) for _ in self.kernels])

    def forward(self, token_ids, token_mask, h_global=None):
        B, L = token_ids.shape
        pos = torch.arange(L, device=token_ids.device).unsqueeze(0).expand(B, L)
        x = self.aa_emb(token_ids) + self.pos_emb(pos)
        if self.use_global_context and h_global is not None:
            x = x + self.global_to_token(h_global).unsqueeze(1)
        x = x * token_mask.unsqueeze(-1)
        x_ch = x.transpose(1, 2)
        motif_list, mask_list = [], []
        for conv, norm in zip(self.convs, self.norms):
            y = conv(x_ch).transpose(1, 2)
            if y.size(1) > L:
                y = y[:, :L, :]
            elif y.size(1) < L:
                pad = torch.zeros(B, L - y.size(1), y.size(2), dtype=y.dtype, device=y.device)
                y = torch.cat([y, pad], dim=1)
            y = F.gelu(norm(y)) * token_mask.unsqueeze(-1)
            motif_list.append(y)
            mask_list.append(token_mask)
        motifs = torch.cat(motif_list, dim=1)
        motif_mask = torch.cat(mask_list, dim=1)
        return motifs, motif_mask


class UnconditionedQueryPooler(nn.Module):
    """Query motif pooling without surface-conditioned queries or surface-conditioned gates."""
    def __init__(self, motif_dim=MOTIF_DIM, n_queries=N_MOTIF_QUERIES, out_dim=MOTIF_POOL_DIM):
        super().__init__()
        self.n_queries = int(n_queries)
        self.query_base = nn.Parameter(torch.randn(n_queries, motif_dim) * 0.02)
        self.motif_proj = nn.Linear(motif_dim, motif_dim)
        self.out = nn.Sequential(
            nn.Linear(n_queries * motif_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.04),
        )

    def forward(self, motifs, motif_mask, surface_emb=None):
        B, N, D = motifs.shape
        q = self.query_base.unsqueeze(0).expand(B, self.n_queries, D)
        m = self.motif_proj(motifs)
        logits = torch.einsum("bqd,bnd->bqn", q, m) / math.sqrt(D)
        logits = logits.masked_fill(motif_mask.unsqueeze(1) < 0.5, -1e9)
        attn = torch.softmax(logits, dim=-1)
        pooled = torch.einsum("bqn,bnd->bqd", attn, motifs).reshape(B, self.n_queries * D)
        return self.out(pooled), attn


class MeanMotifPooler(nn.Module):
    """Ordinary masked motif pooling without attention or surface conditioning."""
    def __init__(self, motif_dim=MOTIF_DIM, out_dim=MOTIF_POOL_DIM):
        super().__init__()
        self.out = nn.Sequential(
            nn.Linear(motif_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.04),
        )

    def forward(self, motifs, motif_mask, surface_emb=None):
        w = motif_mask.unsqueeze(-1).float()
        pooled = (motifs * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        # create pseudo-attention for diagnostics
        attn = motif_mask.float() / motif_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        return self.out(pooled), attn.unsqueeze(1)


def make_pooler(cfg: AblationConfig):
    if cfg.use_normal_motif_pooling:
        return MeanMotifPooler()
    if cfg.use_surface_conditioned_pooling:
        return t30.SurfaceConditionedPooler()
    return UnconditionedQueryPooler()


class AblationSCMTPModel(nn.Module):
    def __init__(self, cfg: AblationConfig):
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
            surface_id_dropout=SURFACE_ID_DROPOUT,
        )

        if cfg.use_motif_branch:
            self.motif_bank = AblationMotifConvBank(
                kernels=cfg.motif_kernels,
                use_global_context=cfg.use_global_context_in_motif_bank,
            )
            self.base_pooler = make_pooler(cfg)
            self.low_tail_pooler = make_pooler(cfg) if cfg.use_low_tail_branch else None
            self.high_tail_pooler = make_pooler(cfg) if cfg.use_high_tail_branch else None
        else:
            self.motif_bank = None
            self.base_pooler = None
            self.low_tail_pooler = None
            self.high_tail_pooler = None

        seq_input_dim = SEQ_FEATURE_HIDDEN_DIM
        if cfg.use_cached_global_embedding:
            seq_input_dim += t19.base.CACHE_EMBED_DIM
        if cfg.use_motif_branch:
            seq_input_dim += MOTIF_POOL_DIM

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

        # Keep shared input shape constant by zero-filling removed low/high pools.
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

        if cfg.use_low_tail_branch:
            self.low_tail_head = nn.Linear(MOTIF_POOL_DIM, 1)
        else:
            self.low_tail_head = None
        if cfg.use_high_tail_branch:
            self.high_tail_head = nn.Linear(MOTIF_POOL_DIM, 1)
        else:
            self.high_tail_head = None

        self.tail_gate = nn.Sequential(
            nn.Linear(SHARED_OUT_DIM + SURFACE_HIDDEN_DIM + 1, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

        nn.init.zeros_(self.surface_residual_head.weight)
        nn.init.zeros_(self.surface_residual_head.bias)
        if self.low_tail_head is not None:
            nn.init.zeros_(self.low_tail_head.weight)
            nn.init.zeros_(self.low_tail_head.bias)
        if self.high_tail_head is not None:
            nn.init.zeros_(self.high_tail_head.weight)
            nn.init.zeros_(self.high_tail_head.bias)

    def _zero_pool(self, h_seq):
        return torch.zeros(h_seq.size(0), MOTIF_POOL_DIM, dtype=h_seq.dtype, device=h_seq.device)

    def forward(self, h_seq, token_ids, token_mask, seq_feats, surface_idx, surface_family_idx,
                surface_feats, surface_chem_feats, return_aux: bool = False):
        cfg = self.cfg
        seq_feat_emb = self.seq_feature_encoder(seq_feats)
        surf_emb = self.surface_encoder(surface_idx, surface_family_idx, surface_feats, surface_chem_feats)

        if cfg.use_motif_branch:
            motifs, motif_mask = self.motif_bank(
                token_ids,
                token_mask,
                h_seq if cfg.use_global_context_in_motif_bank else None,
            )
            base_pool, base_attn = self.base_pooler(motifs, motif_mask, surf_emb)
            if cfg.use_low_tail_branch:
                low_pool, low_attn = self.low_tail_pooler(motifs, motif_mask, surf_emb)
            else:
                low_pool, low_attn = self._zero_pool(h_seq), None
            if cfg.use_high_tail_branch:
                high_pool, high_attn = self.high_tail_pooler(motifs, motif_mask, surf_emb)
            else:
                high_pool, high_attn = self._zero_pool(h_seq), None
        else:
            base_pool = low_pool = high_pool = self._zero_pool(h_seq)
            base_attn = low_attn = high_attn = None

        seq_parts = [seq_feat_emb]
        if cfg.use_cached_global_embedding:
            seq_parts.insert(0, h_seq)
        if cfg.use_motif_branch:
            seq_parts.append(base_pool)
        seq_repr = torch.cat(seq_parts, dim=-1)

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

        pred = global_pred + SURFACE_RESIDUAL_WEIGHT * surface_residual

        if cfg.use_low_tail_branch and self.low_tail_head is not None:
            pred = pred + TAIL_RESIDUAL_WEIGHT * low_gate * self.low_tail_head(low_pool).squeeze(-1)
        else:
            low_gate = torch.zeros_like(global_pred)

        if cfg.use_high_tail_branch and self.high_tail_head is not None:
            pred = pred + TAIL_RESIDUAL_WEIGHT * high_gate * self.high_tail_head(high_pool).squeeze(-1)
        else:
            high_gate = torch.zeros_like(global_pred)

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


# =========================
# Evaluation helpers
# =========================
@torch.no_grad()
def collect_predictions(model: AblationSCMTPModel, loader, device):
    model.eval()
    pred_list, norm_list, raw_list, sidx_list = [], [], [], []
    low_gate_list, high_gate_list = [], []
    for batch in loader:
        (h_seq, token_ids, token_mask, seq_feats, surface_idx, surface_family_idx,
         surface_expert_idx, surface_feats, surface_chem_feats, score_norm, score_raw) = batch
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


def evaluate_model(model, loader, surface_stats, device, calibration=None):
    pred_dict = collect_predictions(model, loader, device)
    pred_norm = pred_dict["pred_norm"]
    if calibration is not None:
        pred_norm = t30.apply_calibration(pred_norm, pred_dict["surface_idx"], calibration)
    overall, surface_df = t30.compute_metrics_from_arrays(
        pred_norm,
        pred_dict["score_norm"],
        pred_dict["score_raw"],
        pred_dict["surface_idx"],
        surface_stats,
    )
    pred_raw = t30.denorm_predictions(pred_norm, pred_dict["surface_idx"], surface_stats)
    bins = t30.score_bin_diagnostics(pred_dict["score_raw"], pred_raw)
    return overall, surface_df, bins, pred_dict, pred_raw


def build_optimizer(model: AblationSCMTPModel):
    groups = []
    groups.append({"params": list(model.seq_feature_encoder.parameters()), "lr": LR_SEQ_FEATURE, "base_lr": LR_SEQ_FEATURE, "weight_decay": WEIGHT_DECAY})
    groups.append({"params": list(model.surface_encoder.parameters()), "lr": LR_SURFACE, "base_lr": LR_SURFACE, "weight_decay": WEIGHT_DECAY})

    motif_params = []
    for name in ["motif_bank", "base_pooler", "low_tail_pooler", "high_tail_pooler"]:
        mod = getattr(model, name, None)
        if mod is not None:
            motif_params.extend(list(mod.parameters()))
    if motif_params:
        groups.append({"params": motif_params, "lr": LR_MOTIF, "base_lr": LR_MOTIF, "weight_decay": WEIGHT_DECAY})

    predictor_modules = [
        model.seq_proj, model.surface_proj, model.shared, model.global_head,
        model.surface_residual_head, model.tail_gate,
    ]
    if model.low_tail_head is not None:
        predictor_modules.append(model.low_tail_head)
    if model.high_tail_head is not None:
        predictor_modules.append(model.high_tail_head)
    predictor_params = []
    for m in predictor_modules:
        predictor_params.extend(list(m.parameters()))
    groups.append({"params": predictor_params, "lr": LR_PREDICTOR, "base_lr": LR_PREDICTOR, "weight_decay": WEIGHT_DECAY})
    return make_adamw_optimizer(groups)


def initialize_from_train25b(model, device):
    # Train30 initializer works because our model exposes seq_feature_encoder and surface_encoder.
    try:
        t30.initialize_from_train25b(model, device)
    except Exception as exc:
        print("[Init][WARN] Could not initialize from Train25B:", exc)


# =========================
# Existing full Train30 copy
# =========================
def copy_existing_full_train30_if_available(out_dir: Path) -> bool:
    required = [
        BASE_TRAIN30_DIR / "full_test_overall_metrics_calibrated.csv",
        BASE_TRAIN30_DIR / "full_test_surface_metrics_calibrated.csv",
        BASE_TRAIN30_DIR / "full_test_score_bin_diagnostics_calibrated.csv",
    ]
    if not all(p.exists() for p in required):
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "full_test_overall_metrics_calibrated.csv": "full_test_overall_metrics_calibrated.csv",
        "full_test_surface_metrics_calibrated.csv": "full_test_surface_metrics_calibrated.csv",
        "full_test_score_bin_diagnostics_calibrated.csv": "full_test_score_bin_diagnostics_calibrated.csv",
        "full_test_overall_metrics_uncalibrated.csv": "full_test_overall_metrics_uncalibrated.csv",
        "full_test_surface_metrics_uncalibrated.csv": "full_test_surface_metrics_uncalibrated.csv",
        "predicted_scores_train30_scmtp.csv": "predicted_scores_full_scmtp.csv",
        "best_train30_scmtp_model_calibrated.pt": "best_ablation_model_calibrated.pt",
        "best_train30_scmtp_model.pt": "best_ablation_model.pt",
    }
    for src_name, dst_name in mapping.items():
        src = BASE_TRAIN30_DIR / src_name
        if src.exists():
            shutil.copy2(src, out_dir / dst_name)
    cfg = ABLATIONS["full_scmtp"]
    with open(out_dir / "ablation_config.json", "w", encoding="utf-8") as f:
        json.dump({**asdict(cfg), "copied_from_existing_train30": True, "source_dir": str(BASE_TRAIN30_DIR)}, f, indent=2)
    print("[Ablation full_scmtp] Reused existing Train30 metrics/checkpoint from:", BASE_TRAIN30_DIR)
    return True


# =========================
# Train one ablation
# =========================
def train_variant(key: str):
    if key not in ABLATIONS:
        raise ValueError(f"Unknown ablation key: {key}. Available: {list(ABLATIONS)}")
    cfg = ABLATIONS[key]
    out_dir = variant_dir(key)
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "full_test_overall_metrics_calibrated.csv").exists():
        print(f"[Ablation {key}] Final metrics already exist. Skipping.")
        return "complete"

    if key == "full_scmtp" and USE_EXISTING_TRAIN30_FULL_AS_A:
        if copy_existing_full_train30_if_available(out_dir):
            return "complete"
        print("[Ablation full_scmtp] Existing Train30 metrics not found. Training full model from scratch.")

    set_seed(SEED + cfg.seed_offset * 101)
    device = get_device()

    with open(out_dir / "ablation_config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    train_df, val_df, test_df, surface_stats, train_loader, val_loader, test_loader = t30.create_loaders()

    model = AblationSCMTPModel(cfg).to(device)
    initialize_from_train25b(model, device)
    optimizer = build_optimizer(model)
    trainable_params = get_trainable_params(optimizer)

    best_path = out_dir / "best_ablation_model.pt"
    best_cal_path = out_dir / "best_ablation_model_calibrated.pt"
    last_path = out_dir / "last_ablation_model.pt"

    start_epoch = 1
    best_score = -float("inf")
    best_val_r2 = -float("inf")
    history = {
        "epoch": [], "phase": [], "train_loss": [], "val_R2": [], "val_RMSE": [],
        "test_R2": [], "test_RMSE": [], "selection_score": [], "tail_RMSE": [],
    }

    if last_path.exists():
        print(f"[Ablation {key}] Resuming from {last_path}")
        last = torch.load(last_path, map_location=device)
        model.load_state_dict(last["model"])
        if last.get("optimizer") is not None:
            optimizer.load_state_dict(last["optimizer"])
        start_epoch = int(last.get("epoch", 0)) + 1
        best_score = float(last.get("best_selection_score", best_score))
        best_val_r2 = float(last.get("best_val_r2", best_val_r2))
        history = last.get("history", history)

    end_epoch = min(MAX_EPOCHS, start_epoch + MAX_EPOCHS_PER_RUN - 1)
    print(f"\n========== Ablation {cfg.label} ==========")
    print(cfg.description)
    print(f"[Ablation {key}] epochs {start_epoch} to {end_epoch} / {MAX_EPOCHS}")

    for epoch in range(start_epoch, end_epoch + 1):
        phase = t30.phase_params(epoch)
        set_optimizer_lrs(optimizer, phase)
        model.train()
        running, seen = 0.0, 0

        for batch_idx, batch in enumerate(train_loader):
            (h_seq, token_ids, token_mask, seq_feats, surface_idx, surface_family_idx,
             surface_expert_idx, surface_feats, surface_chem_feats, score_norm, score_raw) = batch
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
            loss, parts = t30.train30_loss(pred, score_norm, surface_idx, phase)

            if not torch.isfinite(loss):
                print(f"[Ablation {key}][NaN] epoch={epoch}, batch={batch_idx}")
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM)
            optimizer.step()

            running += float(loss.detach().cpu().item()) * h_seq.size(0)
            seen += h_seq.size(0)

            if (batch_idx + 1) % LOG_EVERY == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"[Ablation {key}] Epoch {epoch:03d} | Batch {batch_idx+1:05d}/{len(train_loader):05d} "
                    f"| phase {phase['phase']} | loss {float(loss.detach().cpu().item()):.5f} "
                    f"| global {float(parts['global']):.5f} | macro {float(parts['macro']):.5f} "
                    f"| bin {float(parts['bin']):.5f} | high {float(parts['high_tail']):.5f}"
                )

        train_loss = running / max(seen, 1)
        val_R2 = test_R2 = float("nan")
        val_RMSE = test_RMSE = float("nan")
        score = trmse = float("nan")
        test_overall = None

        if epoch == 1 or epoch == MAX_EPOCHS or epoch % EVAL_EVERY == 0:
            val_overall, val_surface, val_bins, val_pred_dict, _ = evaluate_model(model, val_loader, surface_stats, device)
            val_R2 = val_overall["R2"]
            val_RMSE = val_overall["RMSE"]
            trmse = t30.tail_rmse(val_bins)
            score = t30.selection_score(val_overall, val_surface, val_bins, phase)
            print(
                f"[Ablation {key}][Eval] Epoch {epoch:03d} | val_R2 {val_R2:.6f} "
                f"| val_RMSE {val_RMSE:.4f} | macro_R2 {val_surface['R2'].mean():.6f} "
                f"| tail_RMSE {trmse:.4f} | score {score:.6f}"
            )

            need_test = epoch == 1 or epoch == MAX_EPOCHS or epoch % TEST_EVERY == 0 or score > best_score
            if need_test:
                test_overall, test_surface, test_bins, test_pred_dict, _ = evaluate_model(model, test_loader, surface_stats, device)
                test_R2 = test_overall["R2"]
                test_RMSE = test_overall["RMSE"]
                print(f"[Ablation {key}][Test] Epoch {epoch:03d} | test_R2 {test_R2:.6f} | test_RMSE {test_RMSE:.4f}")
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
                    "model_type": "train31_train30_scmtp_ablation",
                    "ablation_config": asdict(cfg),
                    "cache_dir": str(t19.CACHE_DIR),
                    "best_selection_score": best_score,
                    "best_val_r2": best_val_r2,
                    "val_metrics": val_overall,
                    "test_metrics": test_overall,
                }
                torch.save(payload, best_path)
                val_bins.to_csv(out_dir / f"best_val_score_bin_diagnostics_epoch_{epoch:03d}.csv", index=False)
                print(f"[Ablation {key}] Saved new best. selection_score={best_score:.6f}")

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
            "model_type": "train31_train30_scmtp_ablation",
            "ablation_config": asdict(cfg),
        }, last_path)
        pd.DataFrame(history).to_csv(out_dir / "ablation_loss_history.csv", index=False)
        print(f"[Ablation {key}][Epoch] {epoch:03d} | train_loss {train_loss:.6f} | val_R2 {val_R2:.6f} | test_R2 {test_R2:.6f}")

    if end_epoch < MAX_EPOCHS:
        print(f"[Ablation {key}] Clean pause at epoch {end_epoch}. Re-run to continue.")
        return "partial"

    final_evaluate_variant(key, cfg, best_path, best_cal_path, val_loader, test_loader, test_df, surface_stats, device)
    return "complete"


def final_evaluate_variant(key, cfg, best_path, best_cal_path, val_loader, test_loader, test_df, surface_stats, device):
    print(f"\n========== Final ablation evaluation: {key} ==========")
    best = torch.load(best_path, map_location=device)
    model = AblationSCMTPModel(cfg).to(device)
    model.load_state_dict(best["model"])
    model.eval()

    val_overall, val_surface, val_bins, val_pred, _ = evaluate_model(model, val_loader, surface_stats, device)
    calibration = t30.fit_surface_affine_calibration(val_pred)

    uncal_overall, uncal_surface, uncal_bins, test_pred, uncal_raw = evaluate_model(model, test_loader, surface_stats, device)
    cal_overall, cal_surface, cal_bins, test_pred2, cal_raw = evaluate_model(model, test_loader, surface_stats, device, calibration=calibration)

    out_dir = variant_dir(key)
    pd.DataFrame([uncal_overall]).to_csv(out_dir / "full_test_overall_metrics_uncalibrated.csv", index=False)
    uncal_surface.to_csv(out_dir / "full_test_surface_metrics_uncalibrated.csv", index=False)
    uncal_bins.to_csv(out_dir / "full_test_score_bin_diagnostics_uncalibrated.csv", index=False)

    pd.DataFrame([cal_overall]).to_csv(out_dir / "full_test_overall_metrics_calibrated.csv", index=False)
    cal_surface.to_csv(out_dir / "full_test_surface_metrics_calibrated.csv", index=False)
    cal_bins.to_csv(out_dir / "full_test_score_bin_diagnostics_calibrated.csv", index=False)

    pd.DataFrame([{"surface_idx": k, **v} for k, v in calibration.items()]).to_csv(
        out_dir / "surface_affine_calibration.csv", index=False
    )

    out_df = test_df[["Sequence", "surface", "Score"] + t19.base.SURFACE_FEATURE_COLUMNS].copy()
    out_df["predicted_score_norm_uncalibrated"] = test_pred["pred_norm"]
    out_df["predicted_score_uncalibrated"] = uncal_raw
    out_df["predicted_score_norm"] = t30.apply_calibration(test_pred["pred_norm"], test_pred["surface_idx"], calibration)
    out_df["predicted_score"] = cal_raw
    out_df["low_tail_gate"] = test_pred["low_tail_gate"]
    out_df["high_tail_gate"] = test_pred["high_tail_gate"]
    out_df["ablation"] = key
    out_df.to_csv(out_dir / f"predicted_scores_{key}.csv", index=False)

    best["surface_affine_calibration"] = calibration
    best["calibrated_test_metrics"] = cal_overall
    best["calibrated_surface_metrics"] = cal_surface.to_dict("records")
    torch.save(best, best_cal_path)

    print(f"[Ablation {key}] Uncalibrated:", uncal_overall)
    print(f"[Ablation {key}] Calibrated:", cal_overall)
    print(cal_surface.round(4).to_string(index=False))


# =========================
# Summary
# =========================
def summarize_ablation():
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, cfg in ABLATIONS.items():
        out_dir = variant_dir(key)
        overall_path = out_dir / "full_test_overall_metrics_calibrated.csv"
        surface_path = out_dir / "full_test_surface_metrics_calibrated.csv"
        bin_path = out_dir / "full_test_score_bin_diagnostics_calibrated.csv"
        if not overall_path.exists():
            continue
        overall = pd.read_csv(overall_path).iloc[0].to_dict()
        row = {
            "ablation": key,
            "label": cfg.label,
            "description": cfg.description,
            "N": int(overall.get("N", np.nan)) if "N" in overall else np.nan,
            "RMSE": float(overall.get("RMSE", np.nan)),
            "MAE": float(overall.get("MAE", np.nan)),
            "R2": float(overall.get("R2", np.nan)),
            "Mean_Residual": float(overall.get("Mean_Residual", np.nan)) if "Mean_Residual" in overall else np.nan,
            "Median_Abs_Error": float(overall.get("Median_Abs_Error", np.nan)) if "Median_Abs_Error" in overall else np.nan,
        }
        if surface_path.exists():
            s = pd.read_csv(surface_path)
            row["macro_surface_R2"] = float(s["R2"].mean())
            row["worst_surface_R2"] = float(s["R2"].min())
            for _, rr in s.iterrows():
                surf = str(rr["surface"]).upper()
                row[f"{surf}_R2"] = float(rr["R2"])
                row[f"{surf}_RMSE"] = float(rr["RMSE"])
        if bin_path.exists():
            b = pd.read_csv(bin_path)
            if len(b) >= 2:
                row["tail_bin_avg_RMSE"] = t30.tail_rmse(b)
                row["low_bin_mean_residual"] = float(b.iloc[0]["mean_residual"])
                row["high_bin_mean_residual"] = float(b.iloc[-1]["mean_residual"])
        rows.append(row)

    if not rows:
        print("[Summary] No ablation metrics available yet.")
        return

    df = pd.DataFrame(rows)
    # compute delta relative to full_scmtp if available
    if "full_scmtp" in set(df["ablation"]):
        full = df[df["ablation"] == "full_scmtp"].iloc[0]
        df["delta_R2_vs_full"] = df["R2"] - float(full["R2"])
        df["delta_RMSE_vs_full"] = df["RMSE"] - float(full["RMSE"])
        df["delta_tail_RMSE_vs_full"] = df.get("tail_bin_avg_RMSE", np.nan) - float(full.get("tail_bin_avg_RMSE", np.nan))
    df = df.sort_values("R2", ascending=False).reset_index(drop=True)
    df.to_csv(SAVE_ROOT / "train31_train30_ablation_summary.csv", index=False)

    print("\n===== Train31 / Train30 ablation summary =====")
    cols = [
        "ablation", "label", "RMSE", "MAE", "R2", "delta_R2_vs_full", "delta_RMSE_vs_full",
        "macro_surface_R2", "worst_surface_R2", "tail_bin_avg_RMSE", "high_bin_mean_residual",
    ]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].round(6).to_string(index=False))

    with open(SAVE_ROOT / "train31_train30_ablation_interpretation.txt", "w", encoding="utf-8") as f:
        f.write("Train31 / Train30 SC-MTP ablation interpretation\n")
        f.write("================================================\n\n")
        if "delta_R2_vs_full" in df.columns:
            for _, r in df.sort_values("delta_R2_vs_full").iterrows():
                f.write(f"{r['ablation']} ({r['label']}): R2={r['R2']:.6f}, RMSE={r['RMSE']:.6f}, ")
                f.write(f"delta_R2_vs_full={r['delta_R2_vs_full']:.6f}, delta_RMSE_vs_full={r['delta_RMSE_vs_full']:.6f}\n")
        f.write("\nLarge negative delta_R2 indicates that the removed component is important.\n")
        f.write("Tail-bin RMSE and high-bin residual indicate whether the component is important for tail compression.\n")


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="all", choices=["variant", "all", "summary"])
    parser.add_argument("--variant", type=str, default=None, choices=list(ABLATIONS.keys()))
    args = parser.parse_args()

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    ABLATION_ROOT.mkdir(parents=True, exist_ok=True)

    if args.mode == "summary":
        summarize_ablation()
        return

    if args.mode == "variant":
        if not args.variant:
            raise ValueError("--variant is required for --mode variant")
        train_variant(args.variant)
        summarize_ablation()
        return

    if args.mode == "all":
        for key in ABLATIONS:
            status = train_variant(key)
            summarize_ablation()
            if status != "complete":
                print(f"[Ablation] {key} not complete. Stop here; rerun to continue.")
                return
        summarize_ablation()


if __name__ == "__main__":
    main()
