import matplotlib.pyplot as plt

from figure3_common import F3, save_figure
from plot_panels import draw_c

fig, ax = plt.subplots(figsize=(3.45, 2.6))
draw_c(ax)
fig.tight_layout(pad=0.8)
save_figure(fig, F3 / "plots" / "fig3c_low_data_curves")
plt.close(fig)
