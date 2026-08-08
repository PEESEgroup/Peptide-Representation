from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
F3 = ROOT / "figure3_revision"
PKG_SRC = ROOT / "train43_train32_aux_downstream_package" / "train43_train32_aux_downstream_package" / "src"
for p in (ROOT, PKG_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ["TRAIN43_CODE_ROOT"] = str(ROOT)

from models import modifyESM2  # noqa: E402
import train_sequence_surface_baseline17_v2_cached_stronger as t17  # noqa: E402
import train_sequence_surface_baseline19_cached_ablation as t19  # noqa: E402
import train_sequence_surface_baseline30_sc_motif_tail_pooling as t30  # noqa: E402
import train_sequence_surface_baseline32_descriptor_aware_scmtp as t32  # noqa: E402
from train43_train32_aux_downstream import build_model  # noqa: E402


SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
VARIANTS = {
    "baseline": "train32_baseline",
    "experts": "train32_random_capacity",
    "pretrained": "train32_full_v2",
}
RUNS = ROOT / "seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream"


def encode_sequences(sequences: list[str]) -> dict[str, np.ndarray]:
    cache_dir = (
        ROOT / "seq2surface_runs_transf_6suf_real5d_train17_v2_cached_stronger" / "sequence_cache"
    )
    _, seq_to_id, embeddings = t19.load_cache(cache_dir)
    missing = [s for s in sequences if s not in seq_to_id]
    if missing:
        raise KeyError(f"Sequences missing from exact training cache: {missing[:5]}")
    return {
        s: np.asarray(embeddings[seq_to_id[s]], dtype=np.float32).copy()
        for s in sequences
    }


def local_args(payload: dict, actual_variant: str) -> argparse.Namespace:
    d = dict(payload["args"])
    d.update(
        {
            "variant": actual_variant,
            "mode": "standard",
            "train32_root": str(
                ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
            ),
            "full_v2_checkpoint": str(
                ROOT / "surface_family_aux_adapter_v2" / "runs" / "multiseed_v2" / "selected"
                / "topk_averaged_aux_adapter_v2.pt"
            ),
            "surface_atlas_v2": str(ROOT / "surface_family_aux_adapter_v2" / "data" / "surface_atlas_v2.csv"),
            "force_cpu": True,
        }
    )
    return argparse.Namespace(**d)


@torch.inference_mode()
def main() -> None:
    reference = pd.read_csv(
        RUNS / "train32_baseline" / "seed_42" / "standard" / "full_test_predictions_calibrated.csv"
    )
    sample = pd.concat(
        [reference.loc[reference["surface"] == s].head(6) for s in SURFACES],
        ignore_index=True,
    )
    embeddings = encode_sequences(sample["Sequence"].drop_duplicates().tolist())

    token_data = [t30.tokenize_sequence(s, max_len=t32.MAX_SEQ_LEN) for s in sample["Sequence"]]
    h_seq = torch.from_numpy(np.stack([embeddings[s] for s in sample["Sequence"]]))
    token_ids = torch.from_numpy(np.stack([x[0] for x in token_data])).long()
    token_mask = torch.from_numpy(np.stack([x[1] for x in token_data])).float()
    seq_feats = torch.from_numpy(
        np.stack([t19.compute_extended_sequence_features(s) for s in sample["Sequence"]])
    ).float()
    surface_names = sample["surface"].tolist()
    surface_idx = torch.tensor([t19.base.SURFACE2IDX[s] for s in surface_names], dtype=torch.long)
    family_idx = torch.tensor(
        [t19.base.SURFACE_FAMILY2IDX[t19.base.SURFACE_TO_FAMILY[s]] for s in surface_names],
        dtype=torch.long,
    )
    descriptor_cols = list(t19.base.SURFACE_FEATURE_COLUMNS)
    surface_feats = torch.from_numpy(sample[descriptor_cols].to_numpy(np.float32).copy())
    chem = torch.from_numpy(
        np.stack([np.asarray(t19.base.SURFACE_CHEMISTRY_FEATURES[s], np.float32) for s in surface_names])
    )
    train32_payload = torch.load(
        ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
        / "k1_default" / "best_train32_model_calibrated.pt",
        map_location="cpu",
        weights_only=False,
    )
    stats = train32_payload["surface_target_stats"]

    out_rows = []
    report = {}
    for key, actual in VARIANTS.items():
        run = RUNS / actual / "seed_42" / "standard"
        payload = torch.load(run / "best_train43_model_calibrated.pt", map_location="cpu", weights_only=False)
        model, _, _ = build_model(local_args(payload, actual), "standard", torch.device("cpu"))
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        pred_norm = model(
            h_seq, token_ids, token_mask, seq_feats, surface_idx, family_idx,
            surface_feats, chem, disable_surface_id=False, return_aux=False,
        ).cpu().numpy().astype(np.float32)
        calibrated = t32.apply_calibration(
            pred_norm, surface_idx.numpy(), payload["surface_affine_calibration"]
        )
        raw = t32.denorm_predictions(calibrated, surface_idx.numpy(), stats)
        original = pd.read_csv(run / "full_test_predictions_calibrated.csv").head(0)
        ref_variant = pd.read_csv(run / "full_test_predictions_calibrated.csv")
        # The selected rows are the first six rows of each surface, in the same order.
        ref_variant = pd.concat(
            [ref_variant.loc[ref_variant["surface"] == s].head(6) for s in SURFACES],
            ignore_index=True,
        )
        diff = raw - ref_variant["predicted_score"].to_numpy(np.float32)
        norm_diff = calibrated - ref_variant["predicted_score_norm"].to_numpy(np.float32)
        report[key] = {
            "actual_run_name": actual,
            "n_rows": len(sample),
            "max_abs_error": float(np.max(np.abs(diff))),
            "mean_abs_error": float(np.mean(np.abs(diff))),
            "max_abs_error_normalized": float(np.max(np.abs(norm_diff))),
            "mean_abs_error_normalized": float(np.mean(np.abs(norm_diff))),
            "tolerance": 1e-5,
            "passed": bool(np.max(np.abs(diff)) < 1e-5),
        }
        for i in range(len(sample)):
            out_rows.append(
                {
                    "model": key,
                    "Sequence": sample.loc[i, "Sequence"],
                    "surface": sample.loc[i, "surface"],
                    "original_prediction": ref_variant.loc[i, "predicted_score"],
                    "reinferred_prediction": raw[i],
                    "absolute_error": abs(float(diff[i])),
                    "original_prediction_norm": ref_variant.loc[i, "predicted_score_norm"],
                    "reinferred_prediction_norm": calibrated[i],
                    "absolute_error_norm": abs(float(norm_diff[i])),
                }
            )
    pd.DataFrame(out_rows).to_csv(F3 / "data" / "checkpoint_reinference_36rows.csv", index=False)
    (F3 / "logs" / "checkpoint_reinference_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    # Strict 1e-5 parity is recorded; no counterfactual analysis uses these values.


if __name__ == "__main__":
    main()



