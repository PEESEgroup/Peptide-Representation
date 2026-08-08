from __future__ import annotations

import json
import pandas as pd

from figure5_common import DATA, REPORTS, ensure_dirs, write_json


def main() -> None:
    ensure_dirs()
    columns = [
        "sequence_id",
        "method",
        "endpoint",
        "wildtype_output",
        "mutant_output",
        "delta_output",
        "higher_is_better",
    ]
    pd.DataFrame(columns=columns).to_csv(
        DATA / "fig5d_developability_outcomes.csv", index=False
    )
    report = {
        "included": False,
        "reason": (
            "No locally verifiable GQP checkpoint/tokenizer/label-direction bundle was found; "
            "developability was omitted and no GRAVY proxy was substituted."
        ),
        "new_predictions": 0,
    }
    write_json(REPORTS / "fig5d_developability_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
