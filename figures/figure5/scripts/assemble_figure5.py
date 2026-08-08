from __future__ import annotations

import matplotlib.pyplot as plt

from figure5_common import FINAL, ensure_dirs
from plot_figure5 import MM, panel_a, panel_b, panel_c, panel_d, style


def main() -> None:
    ensure_dirs()
    style()
    fig = plt.figure(figsize=(180 * MM, 170 * MM), facecolor="white")
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.13, 0.87],
        height_ratios=[1.02, 0.98],
        left=0.080,
        right=0.970,
        bottom=0.105,
        top=0.950,
        wspace=0.34,
        hspace=0.48,
    )
    panel_a(fig, outer[0, 0], label=True)
    panel_b(fig, outer[0, 1], label=True)
    panel_c(fig, outer[1, 0], label=True)
    panel_d(fig, outer[1, 1], label=True)
    fig.savefig(FINAL / "Figure5_conditional_grammar.svg")
    fig.savefig(FINAL / "Figure5_conditional_grammar.pdf")
    fig.savefig(FINAL / "Figure5_conditional_grammar_600dpi.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
