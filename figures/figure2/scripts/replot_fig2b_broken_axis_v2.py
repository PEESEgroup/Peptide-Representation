from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt

import assemble_figure2 as base
import assemble_figure2_v6 as panel
from assemble_figure2_v4 import panel_label_only
from assemble_figure2_v7 import compact_break_marks


def main() -> None:
    base.configure_style()
    base.label = panel_label_only
    panel.draw_break_marks = compact_break_marks
    fig = plt.figure(figsize=(5.4, 3.35))
    subfig = fig.subfigures(1, 1)
    panel.draw_b(subfig)
    for extension, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        fig.savefig(
            base.OUT / "plots" / f"fig2b_ablation_forest.{extension}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()

