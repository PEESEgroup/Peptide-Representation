from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
F3 = ROOT / "figure3_revision"
PKG_SRC = ROOT / "train43_train32_aux_downstream_package" / "train43_train32_aux_downstream_package" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
os.environ["TRAIN43_CODE_ROOT"] = str(ROOT)

import train_sequence_surface_baseline19_cached_ablation as t19  # noqa: E402
from train43_train32_aux_downstream import build_model  # noqa: E402


SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
RUN_DIR = (
    ROOT
    / "seq2surface_runs_transf_6suf_real5d_train43_aux_adapter_downstream"
    / "train32_full_v2"
    / "seed_42"
    / "standard"
)
CHECKPOINT = RUN_DIR / "best_train43_model.pt"


def main() -> None:
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    args_dict = dict(payload["args"])
    args_dict.update(
        {
            "variant": "train32_full_v2",
            "mode": "standard",
            "train32_root": str(
                ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
            ),
            "full_v2_checkpoint": str(
                ROOT
                / "surface_family_aux_adapter_v2"
                / "runs"
                / "multiseed_v2"
                / "selected"
                / "topk_averaged_aux_adapter_v2.pt"
            ),
            "surface_atlas_v2": str(ROOT / "surface_family_aux_adapter_v2" / "data" / "surface_atlas_v2.csv"),
            "force_cpu": True,
        }
    )
    args = argparse.Namespace(**args_dict)
    model, _, report = build_model(args, "standard", torch.device("cpu"))
    missing, unexpected = model.load_state_dict(payload["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint load mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()

    pred = pd.read_csv(RUN_DIR / "full_test_predictions_calibrated.csv")
    rows = []
    matrix = []
    with torch.inference_mode():
        for surface in SURFACES:
            sub = pred.loc[pred["surface"] == surface].iloc[0]
            sid = t19.base.SURFACE2IDX[surface]
            fid = t19.base.SURFACE_FAMILY2IDX[t19.base.SURFACE_TO_FAMILY[surface]]
            surface_idx = torch.tensor([sid], dtype=torch.long)
            family_idx = torch.tensor([fid], dtype=torch.long)
            feats = torch.tensor(
                [[
                    sub["surface_energy_dispersion_norm"],
                    sub["surface_energy_polar_norm"],
                    sub["hsp_deltaD_norm"],
                    sub["hsp_deltaP_norm"],
                    sub["hsp_deltaH_norm"],
                ]],
                dtype=torch.float32,
            )
            chem = torch.tensor([t19.base.SURFACE_CHEMISTRY_FEATURES[surface]], dtype=torch.float32)
            surface_embedding = model.core.surface_encoder(
                surface_idx, family_idx, feats, chem, disable_surface_id=False
            )
            branch = model.aux_branch
            aux_fid = branch.surface_to_family[surface_idx]
            aux_sid = branch.surface_to_superfamily[surface_idx]
            ctx = torch.cat(
                [
                    branch.surface_context_proj(surface_embedding),
                    branch.family_emb(aux_fid),
                    branch.superfamily_emb(aux_sid),
                    branch.descriptor_encoder(branch.descriptor_table[surface_idx]),
                ],
                dim=-1,
            )
            logits = branch.router(ctx) + branch._route_prior(aux_fid, aux_sid, ctx.dtype)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            logits_np = logits.squeeze(0).cpu().numpy()
            if not np.isclose(probs.sum(), 1.0, atol=1e-6):
                raise RuntimeError(f"Routing probabilities for {surface} do not sum to one")
            matrix.append(probs)
            for expert_id, (logit, prob) in enumerate(zip(logits_np, probs), start=1):
                rows.append(
                    {
                        "sequence_id": "surface_context_only",
                        "sequence": "",
                        "surface": surface,
                        "held_out_surface": "",
                        "seed": 42,
                        "expert_id": expert_id,
                        "routing_logit": float(logit),
                        "routing_probability": float(prob),
                        "split": "sequence_disjoint_standard",
                        "adaptation_stage": "post_standard_finetuning",
                    }
                )

    sample = pd.DataFrame(rows)
    sample.to_csv(F3 / "data" / "fig3b_sample_routing.csv", index=False)
    mat = pd.DataFrame(np.vstack(matrix), index=SURFACES, columns=[f"Expert {i}" for i in range(1, len(matrix[0]) + 1)])
    mat.index.name = "surface"
    mat.reset_index().to_csv(F3 / "data" / "fig3b_surface_expert_matrix.csv", index=False)
    entropy = -(np.vstack(matrix) * np.log(np.clip(np.vstack(matrix), 1e-12, 1))).sum(axis=1)
    pd.DataFrame(
        {
            "surface": SURFACES,
            "routing_entropy_nats": entropy,
            "effective_experts": np.exp(entropy),
            "probability_sum": np.vstack(matrix).sum(axis=1),
            "seed": 42,
            "adaptation_stage": "post_standard_finetuning",
        }
    ).to_csv(F3 / "data" / "fig3b_routing_entropy.csv", index=False)

    alignment = """# Expert alignment

Only one downstream seed (42) exists, so cross-seed label permutation and Hungarian matching are not applicable. Expert IDs are checkpoint-native indices.

The exported router is the auxiliary-pretrained hierarchical expert router after standard sequence-disjoint downstream fine-tuning. Routing logits depend on surface context and descriptors, not peptide tokens; therefore the exported value is one surface-level routing vector rather than a fabricated sequence-dependent probability.
"""
    (F3 / "reports" / "expert_alignment.md").write_text(alignment, encoding="utf-8")
    (F3 / "logs" / "routing_export_report.json").write_text(
        json.dumps(
            {
                "checkpoint": str(CHECKPOINT.resolve()),
                "n_experts": int(len(matrix[0])),
                "surfaces": SURFACES,
                "probability_normalization_max_error": float(
                    np.abs(np.vstack(matrix).sum(axis=1) - 1).max()
                ),
                "adaptation_stage": "post_standard_finetuning",
                "cross_seed_alignment": "not_applicable_single_downstream_seed",
                "aux_build_report": report,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
