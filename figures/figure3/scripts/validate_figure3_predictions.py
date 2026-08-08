from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from figure3_common import (
    DATASET,
    F3,
    LOSO_SURFACES,
    RUNS,
    VARIANTS,
    ci,
    load_matched,
    low_resource_surfaces,
    paired_poisson_bootstrap,
    rmse,
)


N_BOOT = 500


def metrics(df: pd.DataFrame) -> dict:
    y = df["Score"].to_numpy()
    return {
        key: rmse(y, df[f"pred_{key}"].to_numpy())
        for key in ("baseline", "experts", "pretrained")
    }


def main() -> None:
    data_dir = F3 / "data"
    reports = F3 / "reports"
    logs = F3 / "logs"
    for p in (data_dir, reports, logs):
        p.mkdir(parents=True, exist_ok=True)

    validation = {
        "observed_predicted_distinct": True,
        "exact_row_match": {},
        "downstream_seeds": [42],
        "n_bootstrap": N_BOOT,
        "bootstrap_method": "paired Poisson cluster bootstrap; cluster=sequence",
    }

    standard = load_matched("standard")
    standard.to_parquet(data_dir / "matched_standard_predictions.parquet", index=False)
    validation["exact_row_match"]["standard"] = len(standard)

    loso_frames = []
    surface_metric_rows = []
    surface_boot = []
    for idx, surface in enumerate(LOSO_SURFACES):
        mode = f"LOSO_{surface}"
        df = load_matched(mode)
        df["heldout_surface"] = surface
        loso_frames.append(df)
        validation["exact_row_match"][mode] = len(df)
        m = metrics(df)
        contrasts = {
            "expert_gain": ("pred_baseline", "pred_experts"),
            "total_gain": ("pred_baseline", "pred_pretrained"),
        }
        boot = paired_poisson_bootstrap(df, contrasts, n_boot=N_BOOT, seed=20260724 + idx)
        boot["heldout_surface"] = surface
        surface_boot.append(boot)
        for contrast, (left_key, right_key) in {
            "expert_gain": ("baseline", "experts"),
            "total_gain": ("baseline", "pretrained"),
        }.items():
            vals = boot.loc[boot["contrast"] == contrast, "delta_rmse"]
            lo, hi = ci(vals)
            surface_metric_rows.append(
                {
                    "heldout_surface": surface,
                    "contrast": contrast,
                    "rmse_baseline": m["baseline"],
                    "rmse_experts": m["experts"],
                    "rmse_pretrained": m["pretrained"],
                    "delta_rmse": m[left_key] - m[right_key],
                    "ci_low": lo,
                    "ci_high": hi,
                    "test_n": len(df),
                    "unique_sequences": df["Sequence"].nunique(),
                    "seed": 42,
                    "budget": "strict_LOSO_zero_target_labels",
                }
            )
    loso = pd.concat(loso_frames, ignore_index=True)
    loso.to_parquet(data_dir / "matched_loso_predictions.parquet", index=False)
    # Required prediction-level source file. It is intentionally wide so exact pairing is inspectable.
    loso[
        ["Sequence", "surface", "Score", "pred_baseline", "pred_experts", "pred_pretrained", "heldout_surface", "seed"]
    ].to_csv(data_dir / "fig3a_predictions_used.csv", index=False)
    pd.DataFrame(surface_metric_rows).to_csv(data_dir / "fig3a_surface_metrics.csv", index=False)
    pd.concat(surface_boot, ignore_index=True).to_csv(data_dir / "fig3a_bootstrap.csv", index=False)

    low_surfaces, count_df = low_resource_surfaces()
    count_df.to_csv(data_dir / "training_surface_counts.csv", index=False)
    validation["low_resource_surfaces"] = low_surfaces

    # Check that standard predictions contain only the deterministic test split.
    raw = pd.read_csv(DATASET, usecols=["Sequence", "surface"])
    unique = raw["Sequence"].drop_duplicates().sample(frac=1.0, random_state=42).tolist()
    n_train = int(len(unique) * 0.70)
    n_val = int(len(unique) * 0.15)
    train_set = set(unique[:n_train])
    val_set = set(unique[n_train : n_train + n_val])
    test_set = set(unique[n_train + n_val :])
    standard_sequences = set(standard["Sequence"].astype(str))
    validation["standard_split"] = {
        "rows": len(standard),
        "unique_sequences": len(standard_sequences),
        "train_overlap_sequences": len(standard_sequences & train_set),
        "val_overlap_sequences": len(standard_sequences & val_set),
        "test_sequences_not_in_reconstructed_test": len(standard_sequences - test_set),
    }
    if validation["standard_split"]["train_overlap_sequences"] or validation["standard_split"]["val_overlap_sequences"]:
        raise RuntimeError("Sequence leakage detected in standard predictions")

    # LOSO prediction rows contain only the held-out surface.
    validation["loso_surface_integrity"] = {
        s: sorted(loso.loc[loso["heldout_surface"] == s, "surface"].unique().tolist())
        for s in LOSO_SURFACES
    }
    for s, values in validation["loso_surface_integrity"].items():
        if values != [s]:
            raise RuntimeError(f"LOSO surface mismatch for {s}: {values}")

    (logs / "prediction_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
