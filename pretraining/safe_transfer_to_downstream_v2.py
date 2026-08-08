#!/usr/bin/env python3
"""Safely transfer the v2 auxiliary adapter into a downstream PyTorch model.

The exported checkpoint intentionally excludes surface-ID embeddings and auxiliary
classification heads. This loader supports exact key matching and unique suffix matching,
and only loads tensors with identical shapes.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, Iterable
import torch

DEFAULT_PREFIXES=(
    "family_emb", "superfamily_emb", "descriptor_encoder", "experts", "router",
    "global_proj", "tail_proj", "fusion", "pair_proj", "surface_proj"
)

def _strip(k: str) -> str:
    for p in ("module.", "model.", "aux_adapter.", "surface_family_adapter."):
        if k.startswith(p):
            k=k[len(p):]
    return k

def load_aux_adapter_v2(model, checkpoint, *, prefixes=DEFAULT_PREFIXES,
                        exact_then_suffix=True, freeze=False, report_path=""):
    ck=torch.load(checkpoint,map_location="cpu")
    src=ck.get("state_dict",ck.get("model",ck))
    dst=model.state_dict()
    load={}; used=set(); skipped=[]
    normalized={_strip(k):v for k,v in src.items() if torch.is_tensor(v)}

    # Exact matches first.
    for dk,dv in dst.items():
        ndk=_strip(dk)
        if not ndk.startswith(tuple(prefixes)):
            continue
        sv=normalized.get(ndk)
        if sv is not None and tuple(sv.shape)==tuple(dv.shape):
            load[dk]=sv; used.add(ndk)

    # Unique suffix matches are useful when the downstream model nests the adapter.
    if exact_then_suffix:
        for dk,dv in dst.items():
            if dk in load:
                continue
            ndk=_strip(dk)
            if not any(p in ndk for p in prefixes):
                continue
            matches=[(sk,sv) for sk,sv in normalized.items()
                     if (ndk.endswith(sk) or sk.endswith(ndk)) and tuple(sv.shape)==tuple(dv.shape)]
            if len(matches)==1:
                sk,sv=matches[0]; load[dk]=sv; used.add(sk)

    missing,unexpected=model.load_state_dict(load,strict=False)
    loaded_names=list(load)
    if freeze:
        name_to_param=dict(model.named_parameters())
        for n in loaded_names:
            if n in name_to_param:
                name_to_param[n].requires_grad=False

    for sk,sv in normalized.items():
        if sk not in used:
            skipped.append({"source_key":sk,"shape":list(sv.shape)})
    report={
        "checkpoint":str(checkpoint),
        "n_source_tensors":len(normalized),
        "n_loaded_tensors":len(load),
        "loaded_param_names":loaded_names,
        "missing_model_keys":list(missing),
        "unexpected_model_keys":list(unexpected),
        "skipped_source_tensors":skipped,
        "frozen":bool(freeze),
    }
    if report_path:
        p=Path(report_path); p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(report,indent=2))
    return report


def main():
    ap=argparse.ArgumentParser(description="Inspect an exported v2 adapter checkpoint.")
    ap.add_argument("checkpoint")
    args=ap.parse_args()
    ck=torch.load(args.checkpoint,map_location="cpu")
    state=ck.get("state_dict",ck)
    print(json.dumps({
        "checkpoint":args.checkpoint,
        "n_tensors":len(state),
        "descriptor_columns":ck.get("descriptor_columns",[]),
        "selection_score":ck.get("selection_score"),
        "tensor_shapes":{k:list(v.shape) for k,v in state.items() if torch.is_tensor(v)},
    },indent=2))

if __name__=="__main__":
    main()
