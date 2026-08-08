from __future__ import annotations

import plot_supplementary_fig14_v2module as _v2
from plot_supplementary_fig14_v2module import *  # noqa: F401,F403


def draw_panel_a(ax, n_peptides: int, n_decisions: int) -> None:
    ax.set_axis_off()
    _v2._legacy.panel_label(ax, "a")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    boxes = [
        (0.015, "External held-out\npeptide panel", "#EEF4FA", "#4C78A8"),
        (0.205, "Rule-based\nedit selection", "#F3EFF8", "#7A5AA6"),
        (0.395, "Strict matched-\nrandom edit", "#F3F3F3", "#7F858A"),
        (0.585, "Frozen-predictor\nrescoring", "#EDF7F3", "#2A9D78"),
        (0.775, "Affinity and\nmargin audit", "#FDF2EA", "#C06C2B"),
    ]
    y, width, height = 0.56, 0.155, 0.28
    for index, (x, text, face, edge) in enumerate(boxes):
        _v2._legacy.draw_box(ax, x, y, width, height, text, face, edge)
        if index < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(boxes[index + 1][0] - 0.008, y + height / 2),
                xytext=(x + width + 0.008, y + height / 2),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#565B60"),
            )
    ax.text(
        0.02,
        0.35,
        f"N = {n_peptides} peptides; {n_decisions} decisions per method",
        fontsize=7,
        ha="left",
    )
    ax.text(
        0.02,
        0.16,
        "External held-out; zero overlap with rule fitting",
        fontsize=7,
        ha="left",
        color="#555555",
    )
    ax.text(
        0.50,
        0.35,
        r"$\Delta y=y_{\rm mutant}-y_{\rm WT}$;  $\Delta y<0$ is favourable",
        fontsize=7,
        ha="left",
    )
    ax.text(
        0.50,
        0.16,
        r"Matched on peptide, target, position, source and region; positive = better",
        fontsize=6.6,
        ha="left",
        color="#444444",
    )


def main() -> None:
    _v2.draw_panel_a = draw_panel_a
    _v2.main()


if __name__ == "__main__":
    main()
