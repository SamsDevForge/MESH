# SPDX-License-Identifier: Apache-2.0
"""Figures for lag, lineage survival, and synthetic perception."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reciprocal_plots import save
from .s6_lineage import ARMS, REGIMES
from .s7_perception import LEVELS

COLORS = ("#0072B2", "#B64A00", "#407551", "#6B5585")


def render(out, lag, survival, surfaces, short_window):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    regimes = ("positive", "strong_positive", "negative", "one_way")
    for ax, rate in zip(axes, (0.08, 0.45)):
        for regime, color in zip(regimes, COLORS):
            rows = [row for row in lag if row["regime"] == regime and row["learning_rate"] == rate]
            ax.plot([row["relative_time"] for row in rows], [row["gap"] for row in rows],
                    label=regime.replace("_", " ").capitalize(), color=color)
        ax.axvline(0, ls=":", color="#4d5860")
        ax.set(xlim=(-32, short_window), xlabel="Updates relative to reunion",
               ylabel="Maximum separation across p and e", title=f"Learning rate {rate:g}")
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("S5 · Divergent histories before a common environment")
    save(figure, out, "lag-reunion")

    figure, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True, layout="constrained")
    for ax, regime in zip(axes, REGIMES):
        for arm, color, line in zip(ARMS, COLORS, ("-", ":", "--")):
            rows = [row for row in survival if row["regime"] == regime and row["arm"] == arm]
            ax.step([row["generation"] for row in rows], [row["survival"] for row in rows], where="post",
                    label=arm.replace("_", " ").capitalize(), color=color, linestyle=line, lw=2)
        ax.set(xlabel="Generations", ylim=(0, 1.025), title=regime.capitalize())
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Lineage survival")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("S6 · Survival under matched resource shocks")
    save(figure, out, "lineage-survival")

    figure, axes = plt.subplots(2, 3, figsize=(11, 7.5), sharex=True, sharey=True, layout="constrained")
    for context, row_axes in enumerate(axes):
        for ax, model in zip(row_axes, ("monotonic", "mismatch", "appraisal")):
            selected = [row for row in surfaces if row["model"] == model and row["context"] == context]
            matrix = np.array([[np.mean([row["affinity"] for row in selected
                                         if row["resemblance"] == x and row["discrepancy"] == d])
                                for x in LEVELS] for d in LEVELS])
            plot = ax.imshow(matrix, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu",
                             vmin=-0.5, vmax=0.5)
            task = "Replication" if context else "Ordinary"
            ax.set(title=f"{model.capitalize()} · {task}", xlabel="Resemblance",
                   ylabel="Discrepancy", xticks=LEVELS, yticks=LEVELS)
    figure.colorbar(plot, ax=axes, shrink=0.78, label="Predicted task success minus engagement cost")
    figure.suptitle("S7 · Frozen evaluation on held-out stimulus families")
    save(figure, out, "perception-surfaces")
