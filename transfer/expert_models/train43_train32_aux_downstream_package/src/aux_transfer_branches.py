#!/usr/bin/env python3
"""Auxiliary-transfer branches for Train43.

This module provides two downstream-safe adapters:

1. LegacyV1TransferBranch
   Reuses the legacy four surface-family experts, but does not copy the legacy
   surface-ID embeddings into the six-polymer downstream task.  A new projection
   maps the Train32 descriptor-aware surface representation into the legacy
   surface-context space, while a learned mixture over the four pretrained family
   embeddings supplies a soft family context.

2. HierarchicalV2TransferBranch
   Reuses the v2 shared/superfamily/family experts, descriptor encoder and router.
   Downstream PE/PP/PET/PVC/NYLON/PMMA descriptors are read from Surface Atlas v2.
   The exported v2 checkpoint intentionally excludes surface-ID embeddings; a new
   projection from the Train32 surface representation supplies that context.

Both branches expose exact lists of loaded parameters so transferred weights can be
frozen for a warm-up period and unfrozen at a lower learning rate.  The random-
capacity control instantiates the same v2 architecture but skips checkpoint loading.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


SURFACE_ORDER = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
SURFACE_TO_SLUG = {
    "PE": "pe",
    "PP": "polypropylene",
    "PET": "pet",
    "PVC": "pvc",
    "NYLON": "nylon",
    "PMMA": "pmma",
}


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype)
    return (x * m.unsqueeze(-1)).sum(dim=1) / m.sum(dim=1, keepdim=True).clamp_min(1.0)


def _load_payload(path: str | Path) -> dict:
    obj = torch.load(str(path), map_location="cpu")
    if isinstance(obj, dict):
        return obj
    return {"state_dict": obj}




def _payload_with_inherited_metadata(path: str | Path) -> dict:
    """Load a checkpoint and recover metadata from the first source checkpoint when averaged."""
    payload = _load_payload(path)
    needs = any(not payload.get(k) for k in ("config", "maps", "descriptor_columns"))
    sources = payload.get("source_checkpoints", []) if isinstance(payload, Mapping) else []
    if needs and sources:
        checkpoint_path = Path(path).expanduser().resolve()
        search_roots = [Path.cwd(), checkpoint_path.parent] + list(checkpoint_path.parents)
        for source in sources:
            raw_source = Path(str(source)).expanduser()
            candidates = [raw_source]
            if not raw_source.is_absolute():
                candidates += [root / raw_source for root in search_roots]
            for sp in candidates:
                if not sp.exists():
                    continue
                meta = _load_payload(sp)
                merged = dict(meta)
                merged.update(payload)
                # Preserve metadata from source if the averaged payload has empty placeholders.
                for key in ("config", "maps", "descriptor_columns", "atlas",
                            "surface_to_id", "family_to_id", "surface_to_family",
                            "surface_to_family_id"):
                    if not merged.get(key) and meta.get(key):
                        merged[key] = meta[key]
                merged["metadata_source_checkpoint"] = str(sp.resolve())
                return merged
    return payload


def _state_from_payload(payload: Mapping) -> Dict[str, torch.Tensor]:
    for key in ("state_dict", "model", "model_state_dict"):
        if key in payload and isinstance(payload[key], Mapping):
            return {str(k): v for k, v in payload[key].items() if torch.is_tensor(v)}
    return {str(k): v for k, v in payload.items() if torch.is_tensor(v)}


def _strip_prefix(key: str) -> str:
    out = str(key)
    for prefix in (
        "module.", "model.", "aux_adapter.", "surface_family_adapter.",
        "aux_branch.", "adapter.",
    ):
        if out.startswith(prefix):
            out = out[len(prefix):]
    return out


def load_matching_state(module: nn.Module, checkpoint: str | Path) -> dict:
    """Load exact, shape-compatible tensors and return a detailed report."""
    payload = _load_payload(checkpoint)
    raw = _state_from_payload(payload)
    src = {_strip_prefix(k): v for k, v in raw.items()}
    dst = module.state_dict()
    load: Dict[str, torch.Tensor] = {}
    used: set[str] = set()

    for dk, dv in dst.items():
        ndk = _strip_prefix(dk)
        sv = src.get(ndk)
        if sv is not None and tuple(sv.shape) == tuple(dv.shape):
            load[dk] = sv
            used.add(ndk)

    missing, unexpected = module.load_state_dict(load, strict=False)
    parameter_names = set(dict(module.named_parameters()))
    loaded_parameter_names = sorted(k for k in load if k in parameter_names)
    skipped = [
        {"source_key": k, "shape": list(v.shape)}
        for k, v in src.items() if k not in used
    ]
    return {
        "checkpoint": str(checkpoint),
        "n_source_tensors": len(src),
        "n_loaded_tensors": len(load),
        "n_loaded_parameters": len(loaded_parameter_names),
        "loaded_tensor_names": sorted(load),
        "loaded_parameter_names": loaded_parameter_names,
        "missing_model_keys": list(missing),
        "unexpected_model_keys": list(unexpected),
        "skipped_source_tensors": skipped,
        "payload_keys": sorted(str(k) for k in payload.keys()),
    }


def _shape(state: Mapping[str, torch.Tensor], key: str) -> Tuple[int, ...]:
    if key not in state:
        raise KeyError(f"Checkpoint is missing required tensor: {key}")
    return tuple(int(x) for x in state[key].shape)


def _first_key(state: Mapping[str, torch.Tensor], candidates: Sequence[str]) -> str:
    for key in candidates:
        if key in state:
            return key
    raise KeyError(f"None of the required keys exists: {candidates}")


# -----------------------------------------------------------------------------
# Legacy v1 branch
# -----------------------------------------------------------------------------
@dataclass
class LegacyV1Config:
    token_dim: int = 480
    hidden_dim: int = 256
    surface_emb_dim: int = 64
    family_emb_dim: int = 32
    n_families: int = 4
    n_experts: int = 4
    n_queries: int = 4
    projection_dim: int = 128
    dropout: float = 0.10


class LegacyV1Expert(nn.Module):
    def __init__(self, cfg: LegacyV1Config):
        super().__init__()
        self.cfg = cfg
        ctx_dim = cfg.surface_emb_dim + cfg.family_emb_dim
        self.token_proj = nn.Linear(cfg.token_dim, cfg.hidden_dim)
        self.query_maker = nn.Sequential(
            nn.Linear(ctx_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.n_queries * cfg.hidden_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(cfg.hidden_dim + ctx_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.Linear(cfg.n_queries * cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, ctx: torch.Tensor):
        b, length, _ = x.shape
        h = self.token_proj(x)
        q = self.query_maker(ctx).view(b, self.cfg.n_queries, self.cfg.hidden_dim)
        scores = torch.einsum("bqh,blh->bql", q, h) / (self.cfg.hidden_dim ** 0.5)
        scores = scores.masked_fill(~mask[:, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        gate_in = torch.cat([h, ctx[:, None, :].expand(b, length, -1)], dim=-1)
        gates = self.gate(gate_in).squeeze(-1).masked_fill(~mask, 0.0)
        attn = attn * gates[:, None, :]
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
        pooled = torch.einsum("bql,blh->bqh", attn, h).reshape(b, -1)
        return self.out(pooled), attn


class LegacyV1TransferBranch(nn.Module):
    """Legacy four-expert representation with a downstream-safe surface context."""

    def __init__(self, cfg: LegacyV1Config, downstream_surface_dim: int = 96):
        super().__init__()
        self.cfg = cfg
        self.token_dim = int(cfg.token_dim)
        self.hidden_dim = int(cfg.hidden_dim)

        # Pretrained representation modules. Names intentionally match v1 export keys.
        self.family_emb = nn.Embedding(cfg.n_families, cfg.family_emb_dim)
        self.experts = nn.ModuleList([LegacyV1Expert(cfg) for _ in range(cfg.n_experts)])
        ctx_dim = cfg.surface_emb_dim + cfg.family_emb_dim
        self.router = nn.Sequential(
            nn.Linear(ctx_dim, cfg.hidden_dim), nn.GELU(), nn.Linear(cfg.hidden_dim, cfg.n_experts)
        )
        self.global_proj = nn.Sequential(
            nn.Linear(cfg.token_dim, cfg.hidden_dim), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.tail_proj = nn.Sequential(
            nn.Linear(2 * cfg.token_dim, cfg.hidden_dim), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(3 * cfg.hidden_dim + ctx_dim, cfg.hidden_dim),
            nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.GELU(),
        )
        self.pair_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.projection_dim), nn.GELU(),
            nn.Linear(cfg.projection_dim, cfg.projection_dim),
        )
        self.surface_proj = nn.Sequential(
            nn.Linear(ctx_dim, cfg.projection_dim), nn.GELU(),
            nn.Linear(cfg.projection_dim, cfg.projection_dim),
        )

        # New downstream context modules. These are never loaded from v1.
        self.surface_context_proj = nn.Sequential(
            nn.Linear(downstream_surface_dim, cfg.surface_emb_dim),
            nn.LayerNorm(cfg.surface_emb_dim), nn.GELU(),
        )
        self.downstream_family_router = nn.Sequential(
            nn.Linear(downstream_surface_dim, 64), nn.GELU(), nn.Linear(64, cfg.n_families)
        )
        self._loaded_parameter_names: set[str] = set()

    @staticmethod
    def infer_config(checkpoint: str | Path) -> LegacyV1Config:
        payload = _payload_with_inherited_metadata(checkpoint)
        state = {_strip_prefix(k): v for k, v in _state_from_payload(payload).items()}
        config = dict(payload.get("config", {}) or {})

        global_key = _first_key(state, ["global_proj.0.weight"])
        token_dim = int(state[global_key].shape[1])
        hidden_dim = int(state[global_key].shape[0])
        fam_shape = _shape(state, "family_emb.weight")
        n_families, family_emb_dim = fam_shape
        router_key = _first_key(state, ["router.2.weight"])
        n_experts = int(state[router_key].shape[0])
        query_key = _first_key(state, ["experts.0.query_maker.2.weight"])
        n_queries = int(state[query_key].shape[0] // hidden_dim)
        surface_emb_dim = int(config.get("surface_emb_dim", 64))
        projection_dim = int(state[_first_key(state, ["pair_proj.2.weight"])].shape[0])
        return LegacyV1Config(
            token_dim=token_dim,
            hidden_dim=hidden_dim,
            surface_emb_dim=surface_emb_dim,
            family_emb_dim=int(family_emb_dim),
            n_families=int(n_families),
            n_experts=n_experts,
            n_queries=n_queries,
            projection_dim=projection_dim,
            dropout=float(config.get("dropout", 0.10)),
        )

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str | Path, downstream_surface_dim: int = 96,
    ) -> tuple["LegacyV1TransferBranch", dict]:
        cfg = cls.infer_config(checkpoint)
        model = cls(cfg, downstream_surface_dim=downstream_surface_dim)
        report = load_matching_state(model, checkpoint)
        model._loaded_parameter_names = set(report["loaded_parameter_names"])
        return model, report

    def _tail(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        first = x[:, 0]
        last_idx = mask.long().sum(dim=1).clamp_min(1) - 1
        bi = torch.arange(x.size(0), device=x.device)
        return torch.cat([first, x[bi, last_idx]], dim=-1)

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        downstream_surface_embedding: torch.Tensor,
        surface_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        surface_part = self.surface_context_proj(downstream_surface_embedding)
        family_w = torch.softmax(self.downstream_family_router(downstream_surface_embedding), dim=-1)
        family_part = family_w @ self.family_emb.weight
        ctx = torch.cat([surface_part, family_part], dim=-1)

        gp = self.global_proj(masked_mean(token_embeddings, attention_mask))
        tp = self.tail_proj(self._tail(token_embeddings, attention_mask))
        route_logits = self.router(ctx)
        route = torch.softmax(route_logits, dim=-1)
        expert_outputs = []
        for expert in self.experts:
            out, _ = expert(token_embeddings, attention_mask, ctx)
            expert_outputs.append(out)
        estack = torch.stack(expert_outputs, dim=1)
        routed = torch.einsum("be,beh->bh", route, estack)
        fused = self.fusion(torch.cat([gp, tp, routed, ctx], dim=-1))
        return {
            "fused": fused,
            "route": route,
            "route_logits": route_logits,
            "expert_outputs": estack,
            "family_mixture": family_w,
            "pair_z": F.normalize(self.pair_proj(fused), dim=-1),
            "surface_z": F.normalize(self.surface_proj(ctx), dim=-1),
        }

    def loaded_parameter_names(self) -> set[str]:
        return set(self._loaded_parameter_names)

    def mark_transfer_modules_as_loaded_for_random_control(self) -> None:
        prefixes = (
            "family_emb.", "experts.", "router.", "global_proj.", "tail_proj.",
            "fusion.", "pair_proj.", "surface_proj.",
        )
        self._loaded_parameter_names = {
            name for name, _ in self.named_parameters() if name.startswith(prefixes)
        }


# -----------------------------------------------------------------------------
# Hierarchical v2 branch
# -----------------------------------------------------------------------------
@dataclass
class V2Config:
    token_dim: int = 480
    hidden_dim: int = 256
    surface_emb_dim: int = 48
    family_emb_dim: int = 32
    superfamily_emb_dim: int = 24
    descriptor_emb_dim: int = 64
    descriptor_dim: int = 26
    n_families: int = 9
    n_superfamilies: int = 3
    n_queries: int = 4
    n_experts: int = 13
    projection_dim: int = 128
    dropout: float = 0.10
    descriptor_dropout: float = 0.08
    route_prior_superfamily: float = 1.25
    route_prior_family: float = 1.75


class V2Expert(nn.Module):
    def __init__(self, cfg: V2Config, ctx_dim: int):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_dim
        self.token_proj = nn.Linear(cfg.token_dim, h)
        self.query_maker = nn.Sequential(
            nn.Linear(ctx_dim, h), nn.GELU(), nn.Linear(h, cfg.n_queries * h)
        )
        self.gate = nn.Sequential(
            nn.Linear(h + ctx_dim, h), nn.GELU(), nn.Linear(h, 1), nn.Sigmoid()
        )
        self.out = nn.Sequential(
            nn.Linear(cfg.n_queries * h, h), nn.GELU(), nn.Dropout(cfg.dropout)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, ctx: torch.Tensor):
        b, length, _ = x.shape
        h = self.token_proj(x)
        q = self.query_maker(ctx).view(b, self.cfg.n_queries, self.cfg.hidden_dim)
        scores = torch.einsum("bqh,blh->bql", q, h) / (self.cfg.hidden_dim ** 0.5)
        scores = scores.masked_fill(~mask[:, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        gates = self.gate(
            torch.cat([h, ctx[:, None, :].expand(b, length, -1)], dim=-1)
        ).squeeze(-1)
        gates = gates.masked_fill(~mask, 0.0)
        attn = attn * gates[:, None, :]
        attn = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
        pooled = torch.einsum("bql,blh->bqh", attn, h).reshape(b, -1)
        return self.out(pooled), attn


class HierarchicalV2TransferBranch(nn.Module):
    """Hierarchical v2 adapter with Train32-derived downstream surface context."""

    def __init__(
        self,
        cfg: V2Config,
        descriptor_table: torch.Tensor,
        surface_to_family: Sequence[int],
        surface_to_superfamily: Sequence[int],
        downstream_surface_dim: int = 96,
    ):
        super().__init__()
        self.cfg = cfg
        self.token_dim = int(cfg.token_dim)
        self.hidden_dim = int(cfg.hidden_dim)
        self.register_buffer("descriptor_table", descriptor_table.float())
        self.register_buffer(
            "surface_to_family", torch.as_tensor(surface_to_family, dtype=torch.long)
        )
        self.register_buffer(
            "surface_to_superfamily", torch.as_tensor(surface_to_superfamily, dtype=torch.long)
        )

        # Exported/pretrained modules. Names match v2 checkpoint exactly.
        self.family_emb = nn.Embedding(cfg.n_families, cfg.family_emb_dim)
        self.superfamily_emb = nn.Embedding(cfg.n_superfamilies, cfg.superfamily_emb_dim)
        self.descriptor_encoder = nn.Sequential(
            nn.Linear(cfg.descriptor_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.descriptor_emb_dim),
            nn.LayerNorm(cfg.descriptor_emb_dim),
        )
        ctx_dim = (
            cfg.surface_emb_dim + cfg.family_emb_dim + cfg.superfamily_emb_dim
            + cfg.descriptor_emb_dim
        )
        self.ctx_dim = ctx_dim
        self.experts = nn.ModuleList([V2Expert(cfg, ctx_dim) for _ in range(cfg.n_experts)])
        self.router = nn.Sequential(
            nn.Linear(ctx_dim, cfg.hidden_dim), nn.GELU(), nn.Linear(cfg.hidden_dim, cfg.n_experts)
        )
        self.global_proj = nn.Sequential(
            nn.Linear(cfg.token_dim, cfg.hidden_dim), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.tail_proj = nn.Sequential(
            nn.Linear(2 * cfg.token_dim, cfg.hidden_dim), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(3 * cfg.hidden_dim + ctx_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim), nn.GELU(),
        )
        self.pair_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.projection_dim), nn.GELU(),
            nn.Linear(cfg.projection_dim, cfg.projection_dim),
        )
        self.surface_proj = nn.Sequential(
            nn.Linear(ctx_dim, cfg.projection_dim), nn.GELU(),
            nn.Linear(cfg.projection_dim, cfg.projection_dim),
        )

        # New downstream surface context, replacing excluded v2 surface-ID embeddings.
        self.surface_context_proj = nn.Sequential(
            nn.Linear(downstream_surface_dim, cfg.surface_emb_dim),
            nn.LayerNorm(cfg.surface_emb_dim), nn.GELU(),
        )
        self._loaded_parameter_names: set[str] = set()

    @staticmethod
    def infer_config(checkpoint: str | Path) -> V2Config:
        payload = _payload_with_inherited_metadata(checkpoint)
        state = {_strip_prefix(k): v for k, v in _state_from_payload(payload).items()}
        config = dict(payload.get("config", {}) or {})
        global_key = _first_key(state, ["global_proj.0.weight"])
        token_dim = int(state[global_key].shape[1])
        hidden_dim = int(state[global_key].shape[0])
        n_families, family_dim = _shape(state, "family_emb.weight")
        n_supers, super_dim = _shape(state, "superfamily_emb.weight")
        descriptor_key = _first_key(state, ["descriptor_encoder.0.weight"])
        descriptor_dim = int(state[descriptor_key].shape[1])
        descriptor_out_key = _first_key(state, ["descriptor_encoder.4.weight"])
        descriptor_emb_dim = int(state[descriptor_out_key].shape[0])
        n_experts = int(state[_first_key(state, ["router.2.weight"])].shape[0])
        query_key = _first_key(state, ["experts.0.query_maker.2.weight"])
        n_queries = int(state[query_key].shape[0] // hidden_dim)
        projection_dim = int(state[_first_key(state, ["pair_proj.2.weight"])].shape[0])
        return V2Config(
            token_dim=token_dim,
            hidden_dim=hidden_dim,
            surface_emb_dim=int(config.get("surface_emb_dim", 48)),
            family_emb_dim=int(family_dim),
            superfamily_emb_dim=int(super_dim),
            descriptor_emb_dim=descriptor_emb_dim,
            descriptor_dim=descriptor_dim,
            n_families=int(n_families),
            n_superfamilies=int(n_supers),
            n_queries=n_queries,
            n_experts=n_experts,
            projection_dim=projection_dim,
            dropout=float(config.get("dropout", 0.10)),
            descriptor_dropout=float(config.get("descriptor_dropout", 0.08)),
            route_prior_superfamily=float(config.get("route_prior_superfamily", 1.25)),
            route_prior_family=float(config.get("route_prior_family", 1.75)),
        )

    @staticmethod
    def _infer_descriptor_columns(
        payload: Mapping, atlas: pd.DataFrame, descriptor_dim: int,
    ) -> List[str]:
        cols = [str(x) for x in payload.get("descriptor_columns", [])]
        if len(cols) == descriptor_dim and all(c in atlas.columns for c in cols):
            return cols
        start = "dispersion_proxy"
        end = "crystallinity_proxy"
        if start in atlas.columns and end in atlas.columns:
            i0 = atlas.columns.get_loc(start)
            i1 = atlas.columns.get_loc(end)
            inferred = list(atlas.columns[i0:i1 + 1])
            if len(inferred) >= descriptor_dim:
                return inferred[:descriptor_dim]
        numeric = [
            c for c in atlas.columns
            if pd.api.types.is_numeric_dtype(pd.to_numeric(atlas[c], errors="coerce"))
        ]
        if len(numeric) < descriptor_dim:
            raise ValueError(
                f"Could not infer {descriptor_dim} descriptor columns from atlas; found {len(numeric)}."
            )
        return numeric[:descriptor_dim]

    @staticmethod
    def _build_maps(payload: Mapping, atlas: pd.DataFrame) -> tuple[dict, dict]:
        maps = payload.get("maps", {}) or {}
        family_to_id = dict(maps.get("family_to_id", {}) or {})
        super_to_id = dict(maps.get("superfamily_to_id", {}) or {})
        if not family_to_id:
            family_to_id = {
                name: i for i, name in enumerate(sorted(atlas["surface_family"].dropna().astype(str).unique()))
            }
        if not super_to_id:
            super_to_id = {
                name: i for i, name in enumerate(sorted(atlas["surface_superfamily"].dropna().astype(str).unique()))
            }
        return family_to_id, super_to_id

    @classmethod
    def build_from_checkpoint(
        cls,
        checkpoint: str | Path,
        atlas_csv: str | Path,
        downstream_surface_dim: int = 96,
        load_pretrained: bool = True,
    ) -> tuple["HierarchicalV2TransferBranch", dict]:
        payload = _payload_with_inherited_metadata(checkpoint)
        cfg = cls.infer_config(checkpoint)
        atlas = pd.read_csv(atlas_csv)
        atlas["surface_slug"] = atlas["surface_slug"].astype(str).str.lower().str.strip()
        descriptor_cols = cls._infer_descriptor_columns(payload, atlas, cfg.descriptor_dim)
        family_to_id, super_to_id = cls._build_maps(payload, atlas)

        rows = []
        family_ids = []
        super_ids = []
        atlas_records = []
        for surface in SURFACE_ORDER:
            slug = SURFACE_TO_SLUG[surface]
            sub = atlas[atlas["surface_slug"] == slug]
            if sub.empty:
                raise ValueError(f"Surface Atlas v2 has no row for downstream surface {surface} (slug={slug}).")
            row = sub.iloc[0]
            values = pd.to_numeric(row[descriptor_cols], errors="coerce").fillna(0.0).to_numpy(np.float32)
            rows.append(values)
            family = str(row.get("surface_family", "synthetic_polymer"))
            superfamily = str(row.get("surface_superfamily", "organic_synthetic"))
            if family not in family_to_id:
                # Prefer the intended downstream family if the averaged checkpoint lost metadata.
                family = "synthetic_polymer" if "synthetic_polymer" in family_to_id else sorted(family_to_id)[0]
            if superfamily not in super_to_id:
                superfamily = "organic_synthetic" if "organic_synthetic" in super_to_id else sorted(super_to_id)[0]
            family_ids.append(int(family_to_id[family]))
            super_ids.append(int(super_to_id[superfamily]))
            atlas_records.append({
                "surface": surface,
                "surface_slug": slug,
                "family": family,
                "superfamily": superfamily,
                "family_id": family_ids[-1],
                "superfamily_id": super_ids[-1],
            })

        descriptor_table = torch.tensor(np.stack(rows), dtype=torch.float32)
        model = cls(
            cfg,
            descriptor_table=descriptor_table,
            surface_to_family=family_ids,
            surface_to_superfamily=super_ids,
            downstream_surface_dim=downstream_surface_dim,
        )
        if load_pretrained:
            report = load_matching_state(model, checkpoint)
            model._loaded_parameter_names = set(report["loaded_parameter_names"])
        else:
            report = {
                "checkpoint": str(checkpoint),
                "n_source_tensors": len(_state_from_payload(payload)),
                "n_loaded_tensors": 0,
                "n_loaded_parameters": 0,
                "loaded_tensor_names": [],
                "loaded_parameter_names": [],
                "missing_model_keys": [],
                "unexpected_model_keys": [],
                "skipped_source_tensors": [],
                "random_capacity_control": True,
            }
            model.mark_transfer_modules_as_loaded_for_random_control()

        report.update({
            "adapter_type": "hierarchical_v2" if load_pretrained else "hierarchical_v2_random_capacity",
            "descriptor_columns": descriptor_cols,
            "downstream_atlas_mapping": atlas_records,
            "config": cfg.__dict__,
        })
        return model, report

    def _tail(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        first = x[:, 0]
        last_idx = mask.long().sum(dim=1).clamp_min(1) - 1
        bi = torch.arange(x.size(0), device=x.device)
        return torch.cat([first, x[bi, last_idx]], dim=-1)

    def _route_prior(
        self, family_id: torch.Tensor, superfamily_id: torch.Tensor, dtype: torch.dtype,
    ) -> torch.Tensor:
        b = family_id.size(0)
        prior = torch.zeros((b, self.cfg.n_experts), device=family_id.device, dtype=dtype)
        super_index = 1 + superfamily_id
        family_index = 1 + self.cfg.n_superfamilies + family_id
        valid_super = super_index < self.cfg.n_experts
        valid_family = family_index < self.cfg.n_experts
        if valid_super.any():
            prior[valid_super, super_index[valid_super]] += self.cfg.route_prior_superfamily
        if valid_family.any():
            prior[valid_family, family_index[valid_family]] += self.cfg.route_prior_family
        return prior

    def forward(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        downstream_surface_embedding: torch.Tensor,
        surface_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        family_id = self.surface_to_family[surface_idx]
        superfamily_id = self.surface_to_superfamily[surface_idx]
        surface_part = self.surface_context_proj(downstream_surface_embedding)
        family_part = self.family_emb(family_id)
        super_part = self.superfamily_emb(superfamily_id)
        desc = self.descriptor_table[surface_idx]
        if self.training and self.cfg.descriptor_dropout > 0:
            keep = (torch.rand_like(desc) > self.cfg.descriptor_dropout).to(desc.dtype)
            desc = desc * keep
        descriptor_part = self.descriptor_encoder(desc)
        ctx = torch.cat([surface_part, family_part, super_part, descriptor_part], dim=-1)

        gp = self.global_proj(masked_mean(token_embeddings, attention_mask))
        tp = self.tail_proj(self._tail(token_embeddings, attention_mask))
        route_logits = self.router(ctx) + self._route_prior(family_id, superfamily_id, ctx.dtype)
        route = torch.softmax(route_logits, dim=-1)
        expert_outputs = []
        for expert in self.experts:
            out, _ = expert(token_embeddings, attention_mask, ctx)
            expert_outputs.append(out)
        estack = torch.stack(expert_outputs, dim=1)
        routed = torch.einsum("be,beh->bh", route, estack)
        fused = self.fusion(torch.cat([gp, tp, routed, ctx], dim=-1))
        return {
            "fused": fused,
            "route": route,
            "route_logits": route_logits,
            "expert_outputs": estack,
            "pair_z": F.normalize(self.pair_proj(fused), dim=-1),
            "surface_z": F.normalize(self.surface_proj(ctx), dim=-1),
            "family_id": family_id,
            "superfamily_id": superfamily_id,
            "descriptor_target": desc,
        }

    def loaded_parameter_names(self) -> set[str]:
        return set(self._loaded_parameter_names)

    def mark_transfer_modules_as_loaded_for_random_control(self) -> None:
        prefixes = (
            "family_emb.", "superfamily_emb.", "descriptor_encoder.", "experts.",
            "router.", "global_proj.", "tail_proj.", "fusion.", "pair_proj.",
            "surface_proj.",
        )
        self._loaded_parameter_names = {
            name for name, _ in self.named_parameters() if name.startswith(prefixes)
        }


def route_entropy(route: Optional[torch.Tensor]) -> torch.Tensor:
    if route is None:
        return torch.tensor(0.0)
    return -(route.clamp_min(1e-8) * route.clamp_min(1e-8).log()).sum(dim=-1).mean()


def expert_orthogonality(expert_outputs: Optional[torch.Tensor]) -> torch.Tensor:
    if expert_outputs is None or expert_outputs.ndim != 3 or expert_outputs.size(1) <= 1:
        if expert_outputs is None:
            return torch.tensor(0.0)
        return expert_outputs.new_tensor(0.0)
    z = F.normalize(expert_outputs, dim=-1)
    sim = torch.einsum("beh,bfh->bef", z, z)
    eye = torch.eye(sim.size(1), device=sim.device, dtype=sim.dtype).unsqueeze(0)
    return ((sim - eye) * (1 - eye)).pow(2).mean()


def split_loaded_and_new_parameters(module: nn.Module) -> tuple[List[nn.Parameter], List[nn.Parameter]]:
    loaded_names = set()
    if hasattr(module, "loaded_parameter_names"):
        loaded_names = set(module.loaded_parameter_names())
    loaded: List[nn.Parameter] = []
    new: List[nn.Parameter] = []
    for name, param in module.named_parameters():
        (loaded if name in loaded_names else new).append(param)
    return loaded, new


def set_loaded_parameters_trainable(module: nn.Module, trainable: bool) -> int:
    loaded_names = set()
    if hasattr(module, "loaded_parameter_names"):
        loaded_names = set(module.loaded_parameter_names())
    count = 0
    for name, param in module.named_parameters():
        if name in loaded_names:
            param.requires_grad = bool(trainable)
            count += param.numel()
    return count


def write_json_report(report: Mapping, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
