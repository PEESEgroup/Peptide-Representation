import matplotlib.pyplot as plt

from figure3_common import F3, save_figure
from plot_panels import draw_a

fig, ax = plt.subplots(figsize=(3.75, 2.55))
draw_a(ax)
fig.tight_layout(pad=0.8)
save_figure(fig, F3 / "plots" / "fig3a_loso_fewshot_forest")
plt.close(fig)
