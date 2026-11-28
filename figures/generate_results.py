# SPDX-License-Identifier: Apache-2.0
"""Render manuscript figures from the audited simulation snapshot."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "generated"
OUT.mkdir(exist_ok=True)
DATA = json.loads((ROOT.parent / "results" / "verified" / "summary.json").read_text(encoding="utf-8"))["results"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(figure, name):
    figure.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


data = DATA["exp04.2"]
reference = data["milestone4"]["measurement_profiles"]
weak = data["milestone4-weak"]["measurement_profiles"]["0.015"]
figure, ax = plt.subplots(figsize=(6.7, 3.15), layout="constrained")
positions = np.arange(3)
for index, (label, comparison, color) in enumerate((
        ("Reference probe", reference["0.015"], "#0072B2"),
        ("Noisier probe", reference["0.1"], "#9E6500"),
        ("Weaker action coupling", weak, "#536D48"))):
    fraction = [100 * comparison[key]["sole_wins"] / comparison[key]["worlds"]
                for key in ("reciprocal", "shared_context", "preference_trait")]
    ax.bar(positions + (index - 1) * .23, fraction, width=.21, label=label, color=color)
ax.set(xticks=positions, xticklabels=["Reciprocal", "Shared context", "Preference-trait"],
       ylim=(0, 100), ylabel="Reciprocal model sole wins (%)", xlabel="Synthetic generator")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", alpha=.2)
save(figure, "11-reciprocal-recovery")

data = DATA["exp06.1"]["figure_paths"]
figure, axes = plt.subplots(1, 2, figsize=(6.7, 3.0), sharey=True, layout="constrained")
for ax, (label, key) in zip(axes, (("Variable discrepancy", "factorial_2143"),
                                  ("Fixed discrepancy", "resemblance_only_2"))):
    for model, color, style in (("mismatch", "#0072B2", "-"), ("appraisal", "#9E6500", "--")):
        selected = data[f"{model}_0_{key}"]
        ax.plot([selected[f"x{i}"] for i in range(1, 5)], [selected[f"affinity{i}"] for i in range(1, 5)],
                marker="o", color=color, linestyle=style, label=model.capitalize())
    ax.set(title=label, xlabel="Resemblance", xticks=[.125, .375, .625, .875])
    ax.axhline(0, lw=.7, color="#667785")
    ax.grid(alpha=.16)
axes[0].set_ylabel("Predicted success minus cost")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
save(figure, "12-held-out-affinity")
