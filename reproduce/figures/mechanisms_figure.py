"""
Figure 4 of the main text: the mechanisms at work along population size.

A schematic, drawn from no simulation: threshold positions and shading are
not to scale.

Usage:  python3 mechanisms_figure.py OUTPUT_FOLDER   -> OUTPUT_FOLDER/mechanisms.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

AT, ST, PFT = 0.18, 0.50, 0.76          # schematic positions on a 0-1 axis
x = np.linspace(0, 1, 800)


def ramp(a, b):                         # 0 at a, 1 at b
    return np.clip((x - a) / (b - a), 0, 1)


rows = [
    ("Innovation",
     "Introduces new CVs. The number of innovations rises\n"
     "with population size, allowing deeper sampling of the\n"
     "cost and utility distributions.",
     0.3 + 0.7 * ramp(0, 1), "#4c72b0"),
    ("Selective diffusion",
     "Prevents the establishment of CVs with low returns,\n"
     "lowering Average Cost and raising Average Utility.\n"
     "Weakens as population size rises.",
     1 - 0.8 * ramp(AT + 0.04, ST - 0.04), "#55a868"),
    ("Stochastic loss",
     "Eliminates CVs carried by few communities. Weakens\n"
     "exponentially as population size rises. Prevents the\n"
     "formation of a persistent CR below the Accumulation\n"
     "Threshold and limits CR Size above it.",
     np.exp(-2.6 * x / ST), "#8c8c8c"),
    ("Pruning",
     "Retains the CVs with the highest returns within the\n"
     "budget, lowering Average Cost and raising CR Size,\n"
     "Average Utility and Utility per Community.",
     np.where(x >= ST, 0.45 + 0.55 * ramp(ST, 1), 0), "#c44e52"),
    ("Positive feedback",
     "Raises population size once Utility per Community\n"
     "exceeds the subsistence level. Its effects on other\n"
     "variables are small.",
     np.where(x >= PFT, 0.45 + 0.55 * ramp(PFT, 1), 0), "#8172b2"),
]

fig = plt.figure(figsize=(12, 5.4))
ax = fig.add_axes([0.17, 0.10, 0.42, 0.68])
ax.set_xlim(0, 1)
ax.set_ylim(len(rows) - 0.5, -0.5)
h = 0.56
for i, (name, effect, s, col) in enumerate(rows):
    img = np.ones((1, len(x), 4))
    img[0, :, :3] = to_rgb(col)
    img[0, :, 3] = np.clip(s, 0, 1)
    ax.imshow(img, extent=(0, 1, i + h / 2, i - h / 2), aspect="auto",
              interpolation="bilinear", zorder=2)
    yfig = 0.78 - (i + 0.5) * 0.68 / len(rows)
    fig.text(0.015, yfig, name, fontsize=11.5, fontweight="bold", va="center")
    fig.text(0.615, yfig, effect, fontsize=9.5, va="center", linespacing=1.35)

for xv, lab, cond, c in [
        (AT, "Accumulation\nThreshold", "established innovations\n= stochastic losses", "green"),
        (ST, "Saturation\nThreshold", "Cost per Community\n= budget", "red"),
        (PFT, "Positive Feedback\nThreshold", "Utility per Community\n$= U_{\\mathrm{subsistence}}$", "blue")]:
    ax.axvline(xv, color=c, ls="--", lw=1.2, zorder=3)
    ax.plot(xv, -0.5, "o", color=c, ms=7, clip_on=False, zorder=4)
    t = ax.text(xv, -0.62, lab, color=c, ha="center", va="bottom", fontsize=9)
    ax.annotate(cond, xy=(0.5, 1), xycoords=t, xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, style="italic", color="#333")

ax.set_yticks([])
ax.set_xticks([])
for sp in ("left", "right", "top", "bottom"):
    ax.spines[sp].set_visible(False)
ax.annotate("", xy=(1.02, len(rows) - 0.5), xytext=(0, len(rows) - 0.5),
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1), annotation_clip=False)
ax.set_xlabel("Population size", labelpad=8)
fig.text(0.615, 0.95, "Main effects", fontsize=11.5, fontweight="bold")
fig.text(0.015, 0.95, "Mechanism", fontsize=11.5, fontweight="bold")
# The schematic note and threshold-order caveat are in the LaTeX caption.
out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "mechanisms.png"), dpi=200)
