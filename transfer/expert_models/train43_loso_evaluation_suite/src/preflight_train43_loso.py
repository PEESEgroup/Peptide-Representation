#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List


def parse_env(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        value = os.path.expandvars(os.path.expanduser(value))
        out[key.strip()] = value
    return out


def file_report(path: Path) -> Dict:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": int(path.stat().st_size) if path.exists() else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_root", required=True)
    ap.add_argument("--train43_package", required=True)
    ap.add_argument("--checkpoint_env", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    code_root = Path(args.code_root).expanduser().resolve()
    pkg = Path(args.train43_package).expanduser().resolve()
    env_path = Path(args.checkpoint_env).expanduser().resolve()
    env = parse_env(env_path)

    required_code = [
        "train_sequence_surface_baseline19_cached_ablation.py",
        "train_sequence_surface_baseline30_sc_motif_tail_pooling.py",
        "train_sequence_surface_baseline32_descriptor_aware_scmtp.py",
        "train_sequence_surface_baseline33_loso_descriptor_scmtp.py",
    ]
    required_pkg = [
        "src/train43_train32_aux_downstream.py",
        "src/train43_model.py",
        "src/aux_transfer_branches.py",
    ]
    env_keys = [
        "TRAIN32_ROOT",
        "LEGACY_V1_CHECKPOINT",
        "FULL_V2_CHECKPOINT",
        "TIER_AB_V2_CHECKPOINT",
        "SURFACE_ATLAS_V2",
    ]

    report = {
        "code_root": str(code_root),
        "train43_package": str(pkg),
        "checkpoint_env": str(env_path),
        "required_code": {name: file_report(code_root / name) for name in required_code},
        "required_package": {name: file_report(pkg / name) for name in required_pkg},
        "environment_paths": {},
        "surface_protocol": {
            "clean_material_unseen": ["PE", "PET", "PVC", "PMMA"],
            "external_pretraining_transfer": ["PP", "NYLON"],
            "note": (
                "Full/Tier-A-B v2 auxiliary data include PP and nylon positives. "
                "Report PP/NYLON as external-pretraining transfer unless heldout-specific "
                "auxiliary checkpoints are used."
            ),
        },
    }

    errors: List[str] = []
    for group in ["required_code", "required_package"]:
        for name, item in report[group].items():
            if not item["exists"]:
                errors.append("missing %s: %s" % (group, item["path"]))

    for key in env_keys:
        value = env.get(key, "")
        p = Path(value).expanduser().resolve() if value else Path("/__missing__")
        item = file_report(p) if key != "TRAIN32_ROOT" else {
            "path": str(p),
            "exists": p.exists() and p.is_dir(),
            "size_bytes": 0,
        }
        report["environment_paths"][key] = item
        if not item["exists"]:
            errors.append("missing env path %s: %s" % (key, item["path"]))

    report["ok"] = not errors
    report["errors"] = errors
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
