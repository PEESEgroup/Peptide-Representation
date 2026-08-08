from __future__ import annotations

import matplotlib.figure

import plot_supplementary_fig14_legacy as _legacy
from plot_supplementary_fig14_legacy import *  # noqa: F401,F403

_original_legend = matplotlib.figure.Figure.legend
_original_adjust = matplotlib.figure.Figure.subplots_adjust
_original_panel_e = _legacy.draw_panel_e


def draw_panel_a(ax, n_peptides: int, n_decisions: int) -> None:
    ax.set_axis_off()
    _legacy.panel_label(ax, "a")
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
        _legacy.draw_box(ax, x, y, width, height, text, face, edge)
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
        r"Strict match: peptide, target, position, source and region;  $\Delta A,\Delta M>0$ improve",
        fontsize=6.6,
        ha="left",
        color="#444444",
    )


def draw_panel_e(host, source):
    axes = _original_panel_e(host, source)
    axes[2].set_xlabel("Joint-rate\ndifference")
    return axes


def _relocated_legend(self, *args, **kwargs):
    kwargs["loc"] = "center right"
    kwargs["bbox_to_anchor"] = (0.975, 0.695)
    kwargs["ncol"] = 1
    kwargs["columnspacing"] = 0.5
    kwargs["handletextpad"] = 0.35
    return _original_legend(self, *args, **kwargs)


def _wider_left_margin(self, *args, **kwargs):
    kwargs["left"] = max(float(kwargs.get("left", 0.125)), 0.135)
    return _original_adjust(self, *args, **kwargs)


def main() -> None:
    _legacy.draw_panel_a = draw_panel_a
    _legacy.draw_panel_e = draw_panel_e
    matplotlib.figure.Figure.legend = _relocated_legend
    matplotlib.figure.Figure.subplots_adjust = _wider_left_margin
    _legacy.main()


if __name__ == "__main__":
    main()
