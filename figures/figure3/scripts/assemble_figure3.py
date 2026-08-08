import matplotlib.pyplot as plt

from figure3_common import F3, apply_nature_style, save_figure
from plot_panels import draw_a, draw_b, draw_c, draw_d


apply_nature_style()
fig = plt.figure(figsize=(7.09, 5.15))
outer = fig.add_gridspec(
    2,
    2,
    width_ratios=[1.10, 0.90],
    height_ratios=[1.0, 1.0],
    left=0.085,
    right=0.975,
    bottom=0.10,
    top=0.95,
    wspace=0.34,
    hspace=0.52,
)

ax_a = fig.add_subplot(outer[0, 0])
draw_a(ax_a)

gs_b = outer[0, 1].subgridspec(1, 2, width_ratios=[5.2, 1.05], wspace=0.42)
ax_b = fig.add_subplot(gs_b[0, 0])
ax_b_entropy = fig.add_subplot(gs_b[0, 1])
draw_b(fig, ax_b, ax_b_entropy)

ax_c = fig.add_subplot(outer[1, 0])
draw_c(ax_c)

ax_d = fig.add_subplot(outer[1, 1])
draw_d(ax_d)

save_figure(fig, F3 / "final" / "Figure3_transfer_experts")
plt.close(fig)

# Requested explicit 600-dpi filename.
src = F3 / "final" / "Figure3_transfer_experts.png"
dst = F3 / "final" / "Figure3_transfer_experts_600dpi.png"
dst.write_bytes(src.read_bytes())
