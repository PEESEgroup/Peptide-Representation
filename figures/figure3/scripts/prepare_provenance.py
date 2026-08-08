from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure3_revision"
RUNS = ROOT / "seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream"
PKG = ROOT / "train43_train32_aux_downstream_package" / "train43_train32_aux_downstream_package"
AUX = ROOT / "surface_family_aux_adapter_v2"
SEED = 42


def config(run: str, mode: str) -> dict:
    p = RUNS / run / f"seed_{SEED}" / mode / "train43_config.json"
    return json.loads(p.read_text(encoding="utf-8"))


def make_mapping() -> pd.DataFrame:
    rows = []
    definitions = [
        (
            "Descriptor-aware SC-MTP",
            "train32_baseline",
            False,
            False,
            "No auxiliary branch; code-level baseline condition.",
        ),
        (
            "SC-MTP + surface-family experts",
            "train32_random_capacity",
            False,
            True,
            "Same hierarchical-v2 expert/router architecture as pretrained condition, without loading pretrained weights.",
        ),
        (
            "SC-MTP + experts + auxiliary pretraining",
            "train32_full_v2",
            True,
            True,
            "Hierarchical-v2 expert/router branch initialized from the selected auxiliary-pretraining checkpoint.",
        ),
    ]
    for display, actual, pretrain, experts, evidence in definitions:
        for mode in ("standard", "LOSO_PE", "LOSO_PET", "LOSO_PMMA", "LOSO_PVC"):
            d = RUNS / actual / f"seed_{SEED}" / mode
            if not d.exists():
                continue
            cfg = config(actual, mode)
            pred_name = "full_test_predictions_calibrated.csv" if mode == "standard" else f"predicted_scores_{mode}.csv"
            rows.append(
                {
                    "display_name": display,
                    "actual_run_name": actual,
                    "training_script": str((PKG / "src" / "train43_train32_aux_downstream.py").resolve()),
                    "config_path": str((d / "train43_config.json").resolve()),
                    "checkpoint_path": str((d / "best_train43_model.pt").resolve()),
                    "prediction_path": str((d / pred_name).resolve()),
                    "split_path": "deterministic sequence-group split defined in training code/config",
                    "pretraining_used": pretrain,
                    "expert_routing_used": experts,
                    "held_out_surface": "" if mode == "standard" else mode.replace("LOSO_", ""),
                    "fewshot_fraction": "",
                    "fewshot_n": "",
                    "seed": cfg.get("seed", SEED),
                    "verified": True,
                    "architecture_evidence": evidence,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    reports = OUT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    mapping = make_mapping()
    mapping.to_csv(reports / "model_mapping.csv", index=False)

    missing = """# Missing runs required by the originally proposed Figure 3

The project was searched recursively for Train32/33/43, expert/router, pretraining, LOSO, few-shot, fraction, prediction, split, and checkpoint artifacts.

## Missing comparable conditions

- No matched 10%, 25%, and 100% target-surface label-fraction series was found for the same hierarchical expert architecture with random versus auxiliary-pretrained initialization.
- No matched target-surface few-shot series was found for the three requested conditions.
- Strict downstream LOSO predictions exist only for PE, PET, PMMA, and PVC; PP and NYLON strict LOSO runs are absent.
- Only downstream seed 42 is present. The auxiliary-pretraining checkpoint is a multiseed/top-k averaged artifact, but downstream uncertainty cannot be presented as across-seed variability.

## Consequence for the revision

The build does not splice unmatched experiments and does not invent fractions, seeds, or confidence intervals. It uses:

1. strict LOSO transfer on the four available surfaces;
2. surface routing extracted from the verified expert checkpoint;
3. a matched pretrained-versus-random-capacity comparison instead of a label-efficiency curve;
4. gain decomposition in three available, predeclared regimes: standard sequence-disjoint, its low-resource-surface subset, and strict LOSO.

No model was retrained.
"""
    (reports / "missing_runs.md").write_text(missing, encoding="utf-8")

    provenance = """# Figure 3 data provenance

## Verified model identities

- **Descriptor-aware SC-MTP**: `train32_baseline` in the downstream code. It has no auxiliary expert branch.
- **SC-MTP + surface-family experts**: `train32_random_capacity`. The code constructs the same hierarchical-v2 expert/router capacity as the pretrained condition but does not load auxiliary-pretrained weights.
- **SC-MTP + experts + auxiliary pretraining**: `train32_full_v2`. The code loads the selected hierarchical-v2 auxiliary checkpoint and attaches a bounded, zero-initialized residual branch to the SC-MTP core.

These names are supported by `train43_train32_aux_downstream.py`, `train43_model.py`, `aux_transfer_branches.py`, and the per-run JSON configs. Historical run numbers are not used as architecture evidence in the figure.

## Existing results reused

- Calibrated row-level standard sequence-disjoint predictions for all six surfaces.
- Calibrated strict-LOSO predictions for PE, PET, PMMA, and PVC.
- Per-run configs and best checkpoints for seed 42.
- The selected surface-family auxiliary-pretraining checkpoint and surface atlas.

## Recomputed from existing predictions

- RMSE and paired RMSE gains on exact row intersections.
- Sequence-cluster paired bootstrap confidence intervals.
- Standard-split low-resource surface membership from training-set counts, fixed before examining model gains.

## New checkpoint diagnostics

- Surface-by-expert routing probabilities are exported from the existing auxiliary-pretrained downstream checkpoint. The router is descriptor/surface-context conditioned, so values repeat for samples sharing a surface.
- Only one downstream seed exists; cross-seed Hungarian expert alignment is therefore not applicable and no cross-seed averaging is performed.
- A 36-row, surface-stratified CPU re-inference check used the saved sequence-embedding cache. Maximum raw-score differences from the exported CSV were 0.0060–0.0089, which did not satisfy the strict 1e-5 target. Consequently, no counterfactual or new performance result in the figure uses locally re-inferred predictions.

## Missing

The matched 10%/25%/100% target-label fractions and three-condition few-shot experiments required by the originally proposed panels are absent. See `missing_runs.md`.

## Training

No main model or auxiliary model is retrained in this build.
"""
    (reports / "data_provenance.md").write_text(provenance, encoding="utf-8")

    manifest = {
        "project_root": str(ROOT.resolve()),
        "models": mapping.to_dict(orient="records"),
        "auxiliary_checkpoint": str(
            (AUX / "runs" / "multiseed_v2" / "selected" / "topk_averaged_aux_adapter_v2.pt").resolve()
        ),
        "downstream_seed": SEED,
        "requested_fraction_series_available": False,
        "strict_loso_surfaces": ["PE", "PET", "PMMA", "PVC"],
        "training_performed": False,
    }
    (OUT / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

