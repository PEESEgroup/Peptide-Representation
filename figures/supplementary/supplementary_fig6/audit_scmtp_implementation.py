from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import train_sequence_surface_baseline32_descriptor_aware_scmtp as t32

OUT = Path(__file__).resolve().parent
RUN = ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp" / "k1_default"
CHECKPOINT = RUN / "best_train32_model_calibrated.pt"
CONFIG = RUN / "train32_config.json"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = t32.Train32Config(**payload["variant_config"])
    model = t32.Train32SCMTPModel(cfg)
    model.load_state_dict(payload["model"], strict=True)
    q = model.base_pooler.n_queries
    record = {
        "checkpoint": str(CHECKPOINT.resolve()),
        "configuration": str(CONFIG.resolve()),
        "residue_representation_dimension": 96,
        "cached_global_dimension": 320,
        "motif_stream_dimension": int(t32.MOTIF_DIM),
        "number_of_queries": int(q),
        "query_key_value_dimension": int(t32.MOTIF_DIM),
        "motif_kernels": list(cfg.motif_kernels),
        "motif_span": "single residue" if tuple(cfg.motif_kernels) == (1,) else list(cfg.motif_kernels),
        "attention_normalization": "per peptide-surface pair, per query, over valid residue positions",
        "masking": "padding positions excluded before softmax and explicitly renormalized to zero",
        "n_terminal_gate": "not implemented",
        "c_terminal_gate": "not implemented",
        "terminal_width": "not applicable",
        "global_residual_gate": "implemented; vector gate with 160 components",
        "score_tail_implementation": (
            "two additive normalized-score corrections: "
            "0.12*low_gate*low_residual and 0.12*high_gate*high_residual"
        ),
        "score_tail_gate_shape": "[B, 2] scalar gates",
        "diagnostic_aux_available": [
            "base_attn", "low_attn", "high_attn", "low_gate", "high_gate",
            "low_residual", "high_residual", "global_pred", "surface_residual",
            "global_gate",
        ],
        "observation_uncertainty_head": "not implemented",
    }
    (OUT / "scmtp_implementation_audit.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (OUT / "scmtp_implementation_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "audited_value"])
        for key, value in record.items():
            w.writerow([key, json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value])
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
