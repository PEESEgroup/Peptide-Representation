from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure3_revision" / "reports"
TRAIN32 = ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp" / "k1_default"
TRAIN43 = ROOT / "seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream"
PKG = ROOT / "train43_train32_aux_downstream_package" / "train43_train32_aux_downstream_package"
AUX = ROOT / "surface_family_aux_adapter_v2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_table(path: Path) -> tuple[str, str, str]:
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, nrows=10)
            rows = sum(1 for _ in path.open("r", encoding="utf-8", errors="replace")) - 1
        elif path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
            rows = len(df)
        else:
            return "", "", ""
        cols = "|".join(map(str, df.columns))
        surfaces = ""
        for col in ("surface", "heldout_surface", "Surface"):
            if col in df.columns:
                if path.suffix.lower() == ".csv":
                    vals = pd.read_csv(path, usecols=[col])[col]
                else:
                    vals = df[col]
                surfaces = "|".join(sorted(vals.dropna().astype(str).unique()))
                break
        return str(rows), cols, surfaces
    except Exception as exc:
        return "", f"READ_ERROR:{type(exc).__name__}", ""


def classify(path: Path) -> tuple[str, str, str, str]:
    text = str(path).lower()
    name = path.name.lower()
    if "train32" in text and "k1_default" in text:
        run = "descriptor-aware SC-MTP"
    elif "train32_baseline" in text:
        run = "SC-MTP downstream baseline"
    elif "train32_random_capacity" in text:
        run = "SC-MTP + randomly initialized hierarchical experts"
    elif "train32_full_v2" in text:
        run = "SC-MTP + auxiliary-pretrained hierarchical experts"
    elif "tier_ab" in text:
        run = "SC-MTP + Tier A/B auxiliary-pretrained experts"
    elif "surface_family_aux_adapter_v2" in text:
        run = "surface-family auxiliary pretraining"
    else:
        run = ""

    if path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
        purpose = "checkpoint"
    elif path.suffix.lower() in {".csv", ".parquet"} and "predict" in name:
        purpose = "prediction"
    elif "config" in name and path.suffix.lower() in {".json", ".yaml", ".yml"}:
        purpose = "config"
    elif path.suffix.lower() == ".py":
        purpose = "code"
    elif path.suffix.lower() in {".csv", ".parquet"}:
        purpose = "metrics_or_summary"
    else:
        purpose = "supporting_artifact"

    if "loso_" in text:
        split = "strict_LOSO"
    elif "\\standard\\" in text or "/standard/" in text:
        split = "sequence_disjoint_standard"
    elif "predicted_scores_train32" in name:
        split = "sequence_disjoint_test"
    else:
        split = ""

    relation = ""
    if purpose == "prediction":
        relation = "paired with best checkpoint in same run directory"
    elif purpose == "config":
        relation = "defines model/checkpoint/run settings"
    return purpose, run, split, relation


def candidate_paths() -> list[Path]:
    paths: set[Path] = set()
    exact = [
        ROOT / "train_sequence_surface_baseline32_descriptor_aware_scmtp.py",
        ROOT / "train_sequence_surface_baseline33_loso_descriptor_scmtp.py",
        ROOT / "sequence_surface_dataset_real5d_6surface.csv",
        PKG / "src" / "train43_train32_aux_downstream.py",
        PKG / "src" / "train43_model.py",
        PKG / "src" / "aux_transfer_branches.py",
        PKG / "data" / "surface_atlas_v2.csv",
    ]
    paths.update(p for p in exact if p.exists())
    for base, patterns in [
        (TRAIN32, ["*.pt", "*.json", "*prediction*.csv", "*metrics*.csv"]),
        (TRAIN43 / "summary", ["*.csv", "*.json"]),
        (TRAIN43 / "summary_v2", ["*.csv", "*.json"]),
        (AUX, ["**/topk_averaged_aux_adapter_v2.pt", "**/selected_runs.csv",
               "**/multiseed_summary.csv", "**/surface_atlas_v2.csv",
               "**/models_hierarchical_surface_adapter.py"]),
    ]:
        if base.exists():
            for pattern in patterns:
                paths.update(p for p in base.glob(pattern) if p.is_file())
    for variant in ("train32_baseline", "train32_random_capacity", "train32_full_v2", "train32_tier_ab_v2"):
        base = TRAIN43 / variant / "seed_42"
        if not base.exists():
            continue
        for run_dir in [base / "standard", *sorted(base.glob("LOSO_*"))]:
            for name in (
                "train43_config.json",
                "best_train43_model.pt",
                "full_test_predictions_calibrated.csv",
                f"predicted_scores_{run_dir.name}.csv",
                "heldout_test_metrics_calibrated.csv",
                "heldout_surface_metrics_calibrated.csv",
                "full_test_overall_metrics_calibrated.csv",
                "full_test_surface_metrics_calibrated.csv",
            ):
                p = run_dir / name
                if p.exists():
                    paths.add(p)
    return sorted(paths)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in candidate_paths():
        purpose, run, split, relation = classify(path)
        n_rows, columns, surfaces = inspect_table(path)
        stat = path.stat()
        rows.append(
            {
                "absolute_path": str(path.resolve()),
                "purpose": purpose,
                "run_variant": run,
                "checkpoint_relationship": relation,
                "rows": n_rows,
                "columns": columns,
                "split_type": split,
                "surfaces": surfaces,
                "modified_time": pd.Timestamp(stat.st_mtime, unit="s", tz="UTC").isoformat(),
                "size_bytes": stat.st_size,
                "sha256": sha256(path),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "file_inventory.csv", index=False)

    inventory_md = [
        "# Figure 3 file inventory",
        "",
        f"Generated from `{ROOT}`.",
        "",
        f"- Curated relevant artifacts: {len(rows)}",
        f"- Train32 model directory: `{TRAIN32}`",
        f"- Train43 downstream directory: `{TRAIN43}`",
        f"- Auxiliary-pretraining directory: `{AUX}`",
        "",
        "The CSV contains absolute paths, table shapes/columns where applicable, split labels, timestamps, sizes, and SHA-256 hashes.",
    ]
    (OUT / "inventory.md").write_text("\n".join(inventory_md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
