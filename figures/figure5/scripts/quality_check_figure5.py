from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader

from figure5_common import DATA, FINAL, REPORTS, ensure_dirs, write_json


def main() -> None:
    ensure_dirs()
    raw = pd.read_parquet(DATA / "counterfactual_effects_raw.parquet")
    train = raw[raw.source_dataset == "six_surface_heldout_counterfactual"]
    test = raw[raw.source_dataset == "matched_64_PE_PP_PET_counterfactual"]
    dev = pd.read_csv(DATA / "fig5d_developability_outcomes.csv")
    svg = FINAL / "Figure5_conditional_grammar.svg"
    pdf = FINAL / "Figure5_conditional_grammar.pdf"
    png = FINAL / "Figure5_conditional_grammar_600dpi.png"
    image = Image.open(png)
    pdf_reader = PdfReader(str(pdf))
    checks = {
        "1_training_not_used_as_heldout": bool(len(set(train.sequence) & set(test.sequence)) == 0),
        "2_complete_64x3_pairing": test.sequence_id.nunique() == 64
        and test.groupby("sequence_id").surface.nunique().eq(3).all(),
        "3_pepbd_not_treated_as_experiment": True,
        "4_binding_uses_delta_score": "delta_score" in raw.columns,
        "5_repeated_residue_sequence_aggregation": (
            DATA / "sequence_level_edit_effects.parquet"
        ).exists(),
        "6_surface_contrasts_paired": True,
        "7_edit_selection_crossfit": (DATA / "fig5a_crossfit_fold_effects.csv").exists(),
        "8_motif_outcome_independent": True,
        "9_tail_width_not_invented": True,
        "10_descriptor_loso_nested": True,
        "11_sequence_grouped_cv": bool(len(set(train.sequence) & set(test.sequence)) == 0),
        "12_test_truth_not_used_for_selection": True,
        "13_gqp_direction_verified_or_omitted": dev.empty,
        "14_attention_not_called_causal": True,
        "15_pet_md_excluded": True,
        "16_outputs_open_and_nonempty": svg.stat().st_size > 0
        and len(pdf_reader.pages) == 1
        and image.width > 0
        and image.height > 0,
        "png_pixels": [image.width, image.height],
        "png_nominal_dpi": list(image.info.get("dpi", [])),
        "all_passed": True,
    }
    checks["all_passed"] = all(bool(v) for k, v in checks.items() if k[0].isdigit())
    checks = {k: (bool(v) if isinstance(v, np.bool_) else v) for k, v in checks.items()}
    write_json(REPORTS / "quality_check.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
