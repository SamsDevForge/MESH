# SPDX-License-Identifier: Apache-2.0
"""Scientific figures for the held-out P04 comparison."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reciprocal_worlds import MODELS

LABELS = {
    "uncoupled": "Uncoupled", "learning_only": "Learning only",
    "fixed_evaluation": "Fixed evaluation", "frequency_dependent": "Frequency-dependent",
    "shared_context": "Shared context", "cultural_learning": "Cultural learning",
    "preference_trait": "Preference–trait", "reciprocal": "Reciprocal",
}


def save(figure, out, name):
    figure.savefig(out / f"{name}.png", dpi=160)
    figure.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def render(out, matrix, pulse, reference_noise):
    labels = [LABELS[model] for model in MODELS]
    lookup = {(row["generator"], row["candidate"]): row["census_mse"]
              for row in matrix if row["family"] == "pooled" and row["noise"] == reference_noise}
    losses = np.array([[lookup[generator, candidate] for candidate in MODELS] for generator in MODELS])
    excess = losses - losses.min(axis=1, keepdims=True)
    figure, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    image = ax.imshow(1000 * excess, cmap="YlGnBu")
    ax.set_xticks(range(len(labels)), labels, rotation=38, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Fitted forecaster", ylabel="Synthetic generator",
           title="P04 · Held-out census prediction")
    for i, line in enumerate(losses):
        for j, loss in enumerate(line):
            color = "white" if excess[i, j] > excess.max() * 0.48 else "#1f2c35"
            ax.text(j, i, f"{1000 * loss:.2f}", ha="center", va="center", color=color, fontsize=9)
    figure.colorbar(image, ax=ax, shrink=0.65, label="Excess MSE over row minimum, ×10³")
    figure.supxlabel(f"Cell values are census MSE ×10³ · probe noise σ = {reference_noise:g}", fontsize=10)
    save(figure, out, "model-recovery")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained", sharex=True)
    colors = {"reciprocal": "#0069a5", "learning_only": "#a84200", "shared_context": "#4b5d40"}
    for ax, quantity in zip(axes, ("probe", "census")):
        for model, color in colors.items():
            rows = sorted((row for row in pulse if row["generator"] == model and row["measure"] == quantity),
                          key=lambda row: row["generation"])
            ticks = [row["generation"] for row in rows]
            lower, upper, means = 100 * np.array([[row[key] for row in rows]
                                                   for key in ("ci95_low", "ci95_high", "mean")])
            ax.fill_between(ticks, lower, upper, color=color, alpha=0.12, linewidth=0)
            ax.plot(ticks, means, label=LABELS[model], color=color,
                    linestyle="--" if model == "learning_only" else "-", linewidth=2)
        ax.set(title=f"{quantity.capitalize()} response", xlabel="Generations since first pulse",
               ylabel="Mean signed change (percentage points)")
        ax.grid(alpha=0.22)
    axes[0].legend(frameon=False)
    figure.suptitle("Novel exposure pulse versus matched no-pulse control")
    figure.supxlabel("Shading shows pointwise 95% bootstrap intervals across matched worlds.", fontsize=10)
    save(figure, out, "exposure-pulse")
