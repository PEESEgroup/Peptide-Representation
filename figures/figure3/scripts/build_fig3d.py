import matplotlib.pyplot as plt

from figure3_common import F3, save_figure
from plot_panels import draw_d

fig, ax = plt.subplots(figsize=(3.65, 2.6))
draw_d(ax)
fig.tight_layout(pad=0.8)
save_figure(fig, F3 / "plots" / "fig3d_gain_decomposition")
plt.close(fig)
