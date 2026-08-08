from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    decisions = pd.read_csv(HERE / "Supplementary_Fig14_per_decision_results.csv.gz")
    qa_path = HERE / "Supplementary_Fig14_QA.csv"
    qa = pd.read_csv(qa_path)
    recomputed = decisions.apply(
        lambda row: row[f"mutant_score_{row['target_surface']}"]
        - row[f"wt_score_{row['target_surface']}"],
        axis=1,
    )
    max_abs_difference = float(
        np.max(np.abs(recomputed - decisions["delta_y_target"]))
    )
    tolerance = 5e-6
    target = qa["check"].str.startswith("12 ")
    qa.loc[target, "passed"] = max_abs_difference <= tolerance
    qa.loc[target, "detail"] = (
        f"max absolute difference {max_abs_difference:.3g}; "
        f"CSV reconstruction tolerance {tolerance:.1g}"
    )
    qa.to_csv(qa_path, index=False)
    lines = [
        f"{'PASS' if row.passed else 'FAIL'} | {row.check} | {row.detail}"
        for row in qa.itertuples(index=False)
    ]
    lines.append(f"\nSUMMARY: {int(qa['passed'].sum())}/{len(qa)} checks passed.")
    (HERE / "Supplementary_Fig14_QA.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(lines[-1].strip())


if __name__ == "__main__":
    main()
