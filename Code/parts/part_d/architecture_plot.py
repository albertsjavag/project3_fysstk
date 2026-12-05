"""
3D scatter of the architecture scan, adapted from the example report's grid-search figure (D. Haas,
FYS-STK4155 project 3, GridSearch.py). Reads what architecture.py saved; draws one panel per finished scan.

LLM-assisted
------------
Tool: Claude Opus 5.5 (Anthropic, November–December 2026)
Level: 3 - Skeleton
Role: Claude adapted it from GridSearch_FFNN_reg in the example report's code. After a first run we widened
the grid to 1–5 layers and learning rates from 3e-3 to 1e-1. Claude made the 3D plot and the printout of the
best configurations, and set the script to run both networks.
"""

import numpy as np
import matplotlib.pyplot as plt

from src.network import create_layers, n_parameters
from src.training import RESULTS_DIR
from src.plotting import save_fig

labels = {"kink_free": "kink-free trial", "pinn": "PINN"}
finished = [m for m in labels if (RESULTS_DIR / f"architecture_scan_{m}.npz").exists()]

# One column wide: the two scans stacked, each with its own colour bar on the left.
fig = plt.figure(figsize=(3.4, 5.1), layout="none")
for k, method in enumerate(finished):
    stored = np.load(RESULTS_DIR / f"architecture_scan_{method}.npz")
    layers, nodes, learning_rates = stored["layers"], stored["nodes"], stored["learning_rates"]
    mean = stored["validation"].mean(axis=-1)            # mean over seeds
    std = stored["validation"].std(axis=-1)
    time = stored["train_time"].mean(axis=-1)

    a, b, c = np.unravel_index(np.argmin(mean), mean.shape)
    sizes = [2] + [int(nodes[b])] * int(layers[a]) + [1]
    print(f"{labels[method]}: best {layers[a]} layers x {nodes[b]} nodes, learning rate {learning_rates[c]:g}: "
          f"validation {mean[a, b, c]:.2e} ± {std[a, b, c]:.0e}, training {time[a, b, c]:.1f} s, "
          f"{n_parameters(create_layers(sizes, np.random.default_rng(0)))} parameters")
    # Node count at the best depth and learning rate: does widening still help? (No run above 50 nodes.)
    for j, n in enumerate(nodes):
        print(f"  {layers[a]} layers x {n} nodes: validation {mean[a, j, c]:.2e} ± {std[a, j, c]:.0e}, "
              f"training {time[a, j, c]:.1f} s")
    # Learning rate at the best depth and node count: does lowering it still help? (No run below 3e-3.)
    for j, learning_rate in enumerate(learning_rates):
        print(f"  {layers[a]} layers x {nodes[b]} nodes, learning rate {learning_rate:g}: "
              f"validation {mean[a, b, j]:.2e} ± {std[a, b, j]:.0e}")
    # Configurations whose mean lies within one standard deviation of the best: these cannot be ranked.
    print(f"  within one std of the best (mean below {mean[a, b, c] + std[a, b, c]:.2e}):")
    for i, j, l in zip(*np.nonzero(mean <= mean[a, b, c] + std[a, b, c])):
        print(f"    {layers[i]} layers x {nodes[j]} nodes, learning rate {learning_rates[l]:g}: "
              f"validation {mean[i, j, l]:.2e} ± {std[i, j, l]:.0e}")

    # One dot per configuration, coloured by log10 of the mean validation cost; the best one ringed in red.
    ax = fig.add_subplot(len(finished), 1, k + 1, projection="3d")
    L, N, R = np.meshgrid(layers, nodes, np.log10(learning_rates), indexing="ij")
    # depthshade=False: otherwise points further back are faded, and the colour no longer shows only the cost.
    dots = ax.scatter(L.ravel(), N.ravel(), R.ravel(), c=np.log10(mean).ravel(), cmap="magma", s=18, depthshade=False)
    ax.scatter(layers[a], nodes[b], np.log10(learning_rates[c]), s=60, facecolors="none", edgecolors="red", linewidths=1.2)
    ax.set_xlabel("layers", labelpad=-6)
    ax.set_ylabel("nodes", labelpad=-6)
    ax.set_zlabel(r"$\log_{10}$ learning rate", labelpad=-4)
    ax.set_xticks(layers)
    ax.set_yticks(nodes)
    ax.set_zticks(np.log10(learning_rates))
    ax.set_zticklabels([f"{v:.1f}".replace("-", "\u2212") for v in np.log10(learning_rates)])
    ax.tick_params(pad=-2)
    ax.text2D(0.02, 0.95, labels[method], transform=ax.transAxes)
    colorbar = fig.colorbar(dots, ax=ax, location="left", pad=0.0, shrink=0.65)
    colorbar.set_label(r"$\log_{10}$ validation cost")

# Margins by hand: the tight box cuts 3D axis labels, and 3D axes carry empty space of their own.
fig.subplots_adjust(left=0.13, right=0.90, bottom=0.02, top=1.0, hspace=-0.04)
with plt.rc_context({"savefig.bbox": "standard"}):
    save_fig(fig, "architecture")
