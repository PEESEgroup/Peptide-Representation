from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from figure5_common import (
    FIG2A_EFFECTS,
    FIG2A_EVIDENCE,
    FIG2D_EFFECTS,
    PAIRED_SOURCE,
    PARITY_REPORT,
    REPORTS,
    ROOT,
    STAGE1_CKPT,
    SURFACE_DESC,
    SURFACE_DESC_RAW,
    TRAIN32_CKPT,
    TRAIN32_CONFIG,
    TRAIN32_INFER,
    TRAIN32_PRED,
    TRAIN32_SCRIPT,
    ensure_dirs,
)

PATTERN = re.compile(
    r"train(?:30|31|32|35)|c64|pepbd|gqp|counterfactual|cse|mutagen|motif|"
    r"tail|real.?5d|descriptor|hemoly|fouling|solub|residual|paired",
    re.I,
)
EXTENSIONS = {
    ".py", ".ipynb", ".yaml", ".yml", ".json", ".csv", ".tsv",
    ".parquet", ".pt", ".pth", ".ckpt", ".pkl", ".md", ".txt",
}


def category(path: Path) -> str:
    text = str(path).lower()
    if "figure2_revision" in text and "counterfactual" in text:
        return "existing_counterfactual"
    if "train35c64" in text or "paired" in text or "pepbd" in text:
        return "paired_data_or_pepbd"
    if "descriptor" in text or "real5d" in text:
        return "surface_descriptor_or_model"
    if "motif" in text or "tail" in text or "residual" in text:
        return "motif_tail_residual"
    if any(x in text for x in ["hemoly", "fouling", "solub", "gqp"]):
        return "developability"
    return "model_or_code"


def main() -> None:
    ensure_dirs()
    rows = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        rel = path.relative_to(ROOT)
        if "figure5_revision/vendor" in rel.as_posix():
            continue
        if PATTERN.search(rel.as_posix()):
            stat = path.stat()
            rows.append(
                {
                    "category": category(rel),
                    "path": str(path.resolve()),
                    "extension": path.suffix.lower(),
                    "size_bytes": stat.st_size,
                    "modified_utc": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                    "exists": True,
                }
            )
    pd.DataFrame(rows).sort_values(["category", "path"]).to_csv(
        REPORTS / "file_inventory.csv", index=False
    )

    mappings = [
        {
            "model_label": "descriptor-aware surface-conditioned motif pooling",
            "actual_run_name": "k1_default",
            "task": "continuous peptide-surface score prediction",
            "config_path": str(TRAIN32_CONFIG.resolve()),
            "checkpoint_path": str(TRAIN32_CKPT.resolve()),
            "prediction_path": str(TRAIN32_PRED.resolve()),
            "split_path": str((ROOT / "sequence_surface_dataset_real5d_6surface.csv").resolve()),
            "inference_script": str(TRAIN32_INFER.resolve()),
            "score_type": "continuous calibrated predicted score",
            "verified": all(
                p.exists()
                for p in [TRAIN32_CONFIG, TRAIN32_CKPT, TRAIN32_PRED, TRAIN32_INFER]
            ),
        },
        {
            "model_label": "sequence embedding adapter",
            "actual_run_name": "stage1_best_adapter",
            "task": "cached sequence representation used by the surface-aware predictor",
            "config_path": "",
            "checkpoint_path": str(STAGE1_CKPT.resolve()),
            "prediction_path": "",
            "split_path": "",
            "inference_script": str(TRAIN32_INFER.resolve()),
            "score_type": "latent representation",
            "verified": STAGE1_CKPT.exists(),
        },
        {
            "model_label": "surface-conditioned motif-tail pooling predecessor",
            "actual_run_name": "scmtp_model",
            "task": "continuous peptide-surface score prediction",
            "config_path": "",
            "checkpoint_path": str(
                (
                    ROOT
                    / "seq2surface_runs_transf_6suf_real5d_train30_sc_motif_tail_pooling"
                    / "scmtp_model"
                    / "best_train30_scmtp_model_calibrated.pt"
                ).resolve()
            ),
            "prediction_path": "",
            "split_path": "",
            "inference_script": str(
                (ROOT / "infer_sequence_surface_score30_scmtp.py").resolve()
            ),
            "score_type": "continuous calibrated predicted score",
            "verified": (
                ROOT
                / "seq2surface_runs_transf_6suf_real5d_train30_sc_motif_tail_pooling"
                / "scmtp_model"
                / "best_train30_scmtp_model_calibrated.pt"
            ).exists(),
        },
    ]
    for endpoint in ["hemolysis", "non-fouling", "solubility"]:
        mappings.append(
            {
                "model_label": f"legacy developability: {endpoint}",
                "actual_run_name": "",
                "task": endpoint,
                "config_path": "",
                "checkpoint_path": "",
                "prediction_path": "",
                "split_path": "",
                "inference_script": "",
                "score_type": "not verified",
                "verified": False,
            }
        )
    pd.DataFrame(mappings).to_csv(REPORTS / "model_mapping.csv", index=False)

    directions = [
        {
            "endpoint": "peptide-surface response",
            "positive_class": "not applicable (continuous regression)",
            "higher_is_better": True,
            "output_type": "continuous predicted score",
            "checkpoint": str(TRAIN32_CKPT.resolve()),
            "verified_from": f"{TRAIN32_SCRIPT.resolve()}; saved prediction columns",
        }
    ]
    for endpoint in ["hemolysis", "non-fouling", "solubility"]:
        directions.append(
            {
                "endpoint": endpoint,
                "positive_class": "unverified",
                "higher_is_better": "unverified",
                "output_type": "unverified",
                "checkpoint": "",
                "verified_from": "No checkpoint/tokenizer/label definition located in project",
            }
        )
    pd.DataFrame(directions).to_csv(REPORTS / "endpoint_direction.csv", index=False)

    paired = pd.read_csv(PAIRED_SOURCE)
    complete = (
        paired.groupby("Sequence")["target_surface"].nunique().eq(3)
        & paired.groupby("Sequence").size().eq(3)
    )
    parity = json.loads(PARITY_REPORT.read_text(encoding="utf-8-sig"))
    provenance = f"""# Figure 5 data provenance

## Verified model

- Functional label: **descriptor-aware surface-conditioned motif pooling**.
- Configuration: `{TRAIN32_CONFIG.resolve()}`.
- Calibrated checkpoint: `{TRAIN32_CKPT.resolve()}`.
- Historical held-out predictions: `{TRAIN32_PRED.resolve()}`.
- Inference wrapper: `{TRAIN32_INFER.resolve()}`.
- The output is a continuous predicted score; counterfactual effects are mutant minus wild-type score, not delta logits.

## Checkpoint parity boundary

- The existing 36-row parity audit reports maximum calibrated raw-score difference
  `{parity.get("max_abs_error_calibrated_raw"):.8f}`, above the requested `1e-5`.
- The recorded cause is a historical RTX 3080/TF32 arithmetic path that is not reproduced
  on the local RTX 2060. Auxiliary output toggling changed scores by
  `{parity.get("max_abs_score_difference_return_aux_toggle"):.1e}`.
- Consequently Figure 5 performs **zero new counterfactual predictions**. It reuses two
  completed, internally uniform local-inference Parquet files and performs post-hoc
  statistics only:
  - `{FIG2A_EFFECTS.resolve()}` (120 held-out peptide-surface samples across six surfaces);
  - `{FIG2D_EFFECTS.resolve()}` (64 peptides evaluated on PE, PP and PET).

## Matched PE/PP/PET set

- Source manifest: `{PAIRED_SOURCE.resolve()}`.
- Verified `{paired['Sequence'].nunique()}` unique sequences and `{len(paired)}` rows.
- Complete one-row-per-surface pairing for PE/PP/PET: `{int(complete.sum())}` sequences.
- The source columns are PepBD-local computational energies and calibration outputs, not
  experimental adsorption measurements. Figure 5 does not use those values as observed
  binding labels; it uses the sequences and the completed surface-aware counterfactual file.

## Motif and sequence region

- Model pooling evidence source: `{FIG2A_EVIDENCE.resolve()}`. The existing `base_attn`
  values are gated-and-renormalized pooling weights, not causal attention.
- The fitted model has no positional terminal-window width. Its low/high tail branches
  refer to score tails. Region bins are therefore predeclared as exact first residue,
  interior residues and exact last residue.
- Motif context for grammar/transfer is a fixed, outcome-independent physicochemical
  class of the clipped local 3-residue window. It is not clustered from counterfactual outcomes.

## Surface descriptors

- Normalized Real-5D table: `{SURFACE_DESC.resolve()}`.
- Raw descriptor table: `{SURFACE_DESC_RAW.resolve()}`.
- Surface-family labels are verified from the model code: PE/PP polyolefin, PET/PMMA
  ester-containing, PVC halogenated and NYLON amide/H-bonding.

## Developability and excluded evidence

- No auditable legacy GQP checkpoint/tokenizer/label-direction bundle for hemolysis,
  non-fouling or solubility was located. Developability analysis is therefore omitted.
- PET MD results are excluded.
"""
    (REPORTS / "data_provenance.md").write_text(provenance, encoding="utf-8")

    audit = {
        "inventory_rows": len(rows),
        "matched_sequences": int(paired["Sequence"].nunique()),
        "paired_rows": int(len(paired)),
        "complete_triplets": int(complete.sum()),
        "parity_passed_1e-5": bool(
            parity.get("max_abs_error_calibrated_raw", 1.0) <= 1e-5
        ),
        "new_counterfactual_inference_allowed": False,
        "existing_counterfactual_files_present": bool(
            FIG2A_EFFECTS.exists() and FIG2D_EFFECTS.exists()
        ),
        "gqp_bundle_verified": False,
    }
    (REPORTS / "inventory_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
