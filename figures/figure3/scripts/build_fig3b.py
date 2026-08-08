import matplotlib.pyplot as plt

from figure3_common import F3, save_figure
from plot_panels import draw_b

fig = plt.figure(figsize=(3.4, 2.55))
gs = fig.add_gridspec(1, 2, width_ratios=[5.2, 1.05], wspace=0.35)
ax = fig.add_subplot(gs[0, 0])
entropy = fig.add_subplot(gs[0, 1])
draw_b(fig, ax, entropy)
fig.subplots_adjust(left=0.16, right=0.96, bottom=0.23, top=0.86)
save_figure(fig, F3 / "plots" / "fig3b_routing_matrix")
plt.close(fig)
