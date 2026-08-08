from __future__ import annotations

from pathlib import Path

import qa_figure2_v2 as previous


def main() -> None:
    previous.qa.main()
    final_svg = (
        Path(__file__).resolve().parents[1] / "final" / "Figure2_SC_MTP.svg"
    ).read_text(encoding="utf-8")
    removed_titles = [
        "Pooling evidence tracks counterfactual sensitivity",
        "Ablation performance across hard evaluation regimes",
        "Observed versus predicted scores across material surfaces",
        "Matched peptides reveal surface-dependent substitution effects",
    ]
    leaked = [title for title in removed_titles if title in final_svg]
    if leaked:
        raise AssertionError(f"Panel subtitles remain in final SVG: {leaked}")


if __name__ == "__main__":
    main()
