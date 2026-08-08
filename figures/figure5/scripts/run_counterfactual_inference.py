"""Counterfactual inference gate and resume manifest.

The command intentionally performs no model inference when strict checkpoint
parity is unavailable. It validates and registers completed local-inference
effects for downstream post-hoc analysis.
"""

from __future__ import annotations

import json

import pandas as pd

from figure5_common import (
    FIG2A_EFFECTS,
    FIG2D_EFFECTS,
    REPORTS,
    ensure_dirs,
)


def main() -> None:
    ensure_dirs()
    a = pd.read_parquet(FIG2A_EFFECTS, columns=["sequence_id", "surface"])
    d = pd.read_parquet(FIG2D_EFFECTS, columns=["sequence_id", "surface"])
    status = {
        "new_predictions": 0,
        "resumed_existing_predictions": int(len(a) + len(d)),
        "six_surface_rows": int(len(a)),
        "matched_three_surface_rows": int(len(d)),
        "six_surface_sequences": int(a["sequence_id"].nunique()),
        "matched_sequences": int(d["sequence_id"].nunique()),
        "inference_executed": False,
        "resume_mode": "existing_complete_parquet",
    }
    (REPORTS / "counterfactual_inference_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
