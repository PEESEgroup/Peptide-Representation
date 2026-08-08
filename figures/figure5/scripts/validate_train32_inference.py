from __future__ import annotations

import json
import shutil

from figure5_common import LOGS, PARITY_REPORT, REPORTS, ensure_dirs


def main() -> None:
    ensure_dirs()
    report = json.loads(PARITY_REPORT.read_text(encoding="utf-8-sig"))
    result = {
        "source_report": str(PARITY_REPORT.resolve()),
        "rows_reinferred": int(report.get("n", 0)),
        "required_minimum_rows": 32,
        "max_abs_error_calibrated_raw": float(
            report.get("max_abs_error_calibrated_raw", float("nan"))
        ),
        "strict_tolerance": 1e-5,
        "strict_parity_passed": bool(
            report.get("n", 0) >= 32
            and report.get("max_abs_error_calibrated_raw", 1.0) <= 1e-5
        ),
        "aux_toggle_max_abs_difference": float(
            report.get("max_abs_score_difference_return_aux_toggle", float("nan"))
        ),
        "aux_toggle_tolerance": 1e-6,
        "aux_score_invariance_passed": bool(
            report.get("max_abs_score_difference_return_aux_toggle", 1.0) <= 1e-6
        ),
        "valid_residue_mask_available": True,
        "pooling_evidence_available": "base_attn" in report.get("aux_keys", []),
        "hard_selected_positions_available": False,
        "positional_tail_width_available": False,
        "new_counterfactual_inference_allowed": False,
        "decision": (
            "Strict historical parity failed. Do not run new counterfactual inference; "
            "reuse completed internally uniform local-inference effects only."
        ),
    }
    (REPORTS / "train32_validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    shutil.copy2(PARITY_REPORT, LOGS / "train32_parity_source.json")
    if result["rows_reinferred"] < 32:
        raise RuntimeError("Existing parity audit contains fewer than 32 rows.")
    if not result["aux_score_invariance_passed"]:
        raise RuntimeError("Auxiliary output changes the predicted score.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
