#!/usr/bin/env python3
"""Train32 backbone with a bounded auxiliary motif-adapter residual branch."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import train_sequence_surface_baseline32_descriptor_aware_scmtp as t32

from aux_transfer_branches import (
    HierarchicalV2TransferBranch,
    LegacyV1TransferBranch,
    route_entropy,
    expert_orthogonality,
    split_loaded_and_new_parameters,
    set_loaded_parameters_trainable,
)


VARIANTS = [
    "train32_baseline",
    "train32_legacy_v1",
    "train32_full_v2",
    "train32_tier_ab_v2",
    "train32_random_capacity",
]


class Train43Train32AuxModel(nn.Module):
    """Train32 k1_default plus a zero-initialized bounded auxiliary residual.

    The core prediction is reproduced exactly from the Train32 modules.  The auxiliary
    branch receives the residue-level Train32 motif stream through a learnable bridge.
    Its contribution is initialized to exactly zero:

        pred = pred_Train32 + delta_bound * gate * tanh(delta_raw)

    Consequently all variants start from the same Train32 function, which makes the
    comparison focus on transferred representation quality rather than initialization
    scale or a changed regression head.
    """

    def __init__(
        self,
        core: t32.Train32SCMTPModel,
        variant: str,
        aux_branch: Optional[nn.Module] = None,
        delta_bound: float = 0.30,
        surface_residual_weight: Optional[float] = None,
        tail_residual_weight: Optional[float] = None,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("Unknown Train43 variant: %s" % variant)
        self.core = core
        self.variant = variant
        self.aux_branch = aux_branch
        self.delta_bound = float(delta_bound)
        self.surface_residual_weight = (
            float(t32.SURFACE_RESIDUAL_WEIGHT)
            if surface_residual_weight is None else float(surface_residual_weight)
        )
        self.tail_residual_weight = (
            float(t32.TAIL_RESIDUAL_WEIGHT)
            if tail_residual_weight is None else float(tail_residual_weight)
        )

        if aux_branch is None:
            self.motif_to_aux_token = None
            self.aux_delta_head = None
            self.aux_gate_head = None
        else:
            token_dim = int(aux_branch.token_dim)
            hidden_dim = int(aux_branch.hidden_dim)
            self.motif_to_aux_token = nn.Sequential(
                nn.Linear(t32.MOTIF_DIM, token_dim),
                nn.LayerNorm(token_dim),
                nn.GELU(),
            )
            delta_input_dim = hidden_dim + t32.SHARED_OUT_DIM + t32.SURFACE_HIDDEN_DIM
            self.aux_delta_head = nn.Sequential(
                nn.Linear(delta_input_dim, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(192, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            self.aux_gate_head = nn.Sequential(
                nn.Linear(delta_input_dim, 96),
                nn.GELU(),
                nn.Linear(96, 1),
            )
            # Exact Train32 function at initialization.
            nn.init.zeros_(self.aux_delta_head[-1].weight)
            nn.init.zeros_(self.aux_delta_head[-1].bias)
            nn.init.zeros_(self.aux_gate_head[-1].weight)
            nn.init.constant_(self.aux_gate_head[-1].bias, -1.5)

    @property
    def has_aux(self) -> bool:
        return self.aux_branch is not None

    def set_loaded_adapter_trainable(self, trainable: bool) -> int:
        if self.aux_branch is None:
            return 0
        return set_loaded_parameters_trainable(self.aux_branch, trainable)

    def adapter_parameter_groups(self):
        if self.aux_branch is None:
            return [], []
        loaded, new_branch = split_loaded_and_new_parameters(self.aux_branch)
        new = list(new_branch)
        new += list(self.motif_to_aux_token.parameters())
        new += list(self.aux_delta_head.parameters())
        new += list(self.aux_gate_head.parameters())
        return loaded, new

    def _core_forward_features(
        self,
        h_seq: torch.Tensor,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        seq_feats: torch.Tensor,
        surface_idx: torch.Tensor,
        surface_family_idx: torch.Tensor,
        surface_feats: torch.Tensor,
        surface_chem_feats: torch.Tensor,
        disable_surface_id: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        seq_feat_emb = self.core.seq_feature_encoder(seq_feats)
        surf_emb = self.core.surface_encoder(
            surface_idx,
            surface_family_idx,
            surface_feats,
            surface_chem_feats,
            disable_surface_id=disable_surface_id,
        )
        motifs, motif_mask, kernel_weights = self.core.motif_bank(
            token_ids, token_mask, h_seq, surf_emb
        )
        base_pool, base_attn = self.core.base_pooler(motifs, motif_mask, surf_emb)
        low_pool, low_attn = self.core.low_tail_pooler(motifs, motif_mask, surf_emb)
        high_pool, high_attn = self.core.high_tail_pooler(motifs, motif_mask, surf_emb)

        if self.core.global_residual is not None:
            base_pool, global_gate = self.core.global_residual(base_pool, h_seq, surf_emb)
        else:
            global_gate = None

        seq_repr = torch.cat([base_pool, seq_feat_emb], dim=-1)
        hq = self.core.seq_proj(seq_repr)
        hs = self.core.surface_proj(surf_emb)
        prod = hq * hs
        diff = torch.abs(hq - hs)
        fusion = torch.cat([hq, hs, prod, diff, low_pool, high_pool], dim=-1)
        shared = self.core.shared(fusion)

        global_pred = self.core.global_head(shared).squeeze(-1)
        residual_all = self.core.surface_residual_head(shared)
        surface_residual = residual_all.gather(1, surface_idx.view(-1, 1)).squeeze(-1)
        gate_input = torch.cat([shared, surf_emb, global_pred.unsqueeze(-1)], dim=-1)
        tail_gates = torch.sigmoid(self.core.tail_gate(gate_input))
        low_gate = tail_gates[:, 0]
        high_gate = tail_gates[:, 1]
        low_res = self.core.low_tail_head(low_pool).squeeze(-1)
        high_res = self.core.high_tail_head(high_pool).squeeze(-1)

        base_pred = (
            global_pred
            + self.surface_residual_weight * surface_residual
            + self.tail_residual_weight * low_gate * low_res
            + self.tail_residual_weight * high_gate * high_res
        )
        aux = {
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
        features = {
            "motifs": motifs,
            "motif_mask": motif_mask.bool(),
            "surf_emb": surf_emb,
            "shared": shared,
        }
        return base_pred, aux, features

    def forward(
        self,
        h_seq: torch.Tensor,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        seq_feats: torch.Tensor,
        surface_idx: torch.Tensor,
        surface_family_idx: torch.Tensor,
        surface_feats: torch.Tensor,
        surface_chem_feats: torch.Tensor,
        disable_surface_id: bool = False,
        return_aux: bool = False,
    ):
        base_pred, aux, features = self._core_forward_features(
            h_seq,
            token_ids,
            token_mask,
            seq_feats,
            surface_idx,
            surface_family_idx,
            surface_feats,
            surface_chem_feats,
            disable_surface_id,
        )

        if self.aux_branch is None:
            aux.update({
                "train32_base_pred": base_pred,
                "aux_delta": torch.zeros_like(base_pred),
                "aux_gate": torch.zeros_like(base_pred),
                "aux_route": None,
                "aux_route_entropy": base_pred.new_tensor(0.0),
                "aux_expert_orthogonality": base_pred.new_tensor(0.0),
            })
            return (base_pred, aux) if return_aux else base_pred

        aux_tokens = self.motif_to_aux_token(features["motifs"])
        branch_out = self.aux_branch(
            aux_tokens,
            features["motif_mask"],
            features["surf_emb"],
            surface_idx,
        )
        combined = torch.cat(
            [branch_out["fused"], features["shared"], features["surf_emb"]], dim=-1
        )
        raw_delta = self.aux_delta_head(combined).squeeze(-1)
        aux_gate = torch.sigmoid(self.aux_gate_head(combined).squeeze(-1))
        aux_delta = self.delta_bound * aux_gate * torch.tanh(raw_delta)
        pred = base_pred + aux_delta

        route = branch_out.get("route")
        experts = branch_out.get("expert_outputs")
        aux.update({
            "train32_base_pred": base_pred,
            "aux_delta": aux_delta,
            "aux_gate": aux_gate,
            "aux_route": route,
            "aux_route_entropy": route_entropy(route).to(base_pred.device),
            "aux_expert_orthogonality": expert_orthogonality(experts).to(base_pred.device),
            "aux_fused": branch_out.get("fused"),
            "aux_pair_z": branch_out.get("pair_z"),
            "aux_surface_z": branch_out.get("surface_z"),
        })
        return (pred, aux) if return_aux else pred
