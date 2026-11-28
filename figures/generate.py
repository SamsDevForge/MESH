"""Reproduce mathematical illustrations 07 and 08, not simulation results.

SPDX-License-Identifier: Apache-2.0
Run from any directory; outputs are written beside this file in generated/.
"""
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

OUT = Path(__file__).resolve().parent / "generated"
OUT.mkdir(parents=True, exist_ok=True)
# Deterministic SVG element IDs; remove PDF timestamps.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "MESH",
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})
A, T, K = 14.0, 0.65, 0.9

def activation(x):
    return 1 / (1 + np.exp(-A * (x - T)))

def save(fig, name):
    fig.savefig(OUT / (name + ".svg"), metadata={"Date": None})
    fig.savefig(OUT / (name + ".pdf"), metadata={
        "CreationDate": None, "ModDate": None,
        "Title": name + " — mathematical illustration, not data",
    })
    plt.close(fig)

x = np.linspace(0, 1, 1001)
r = activation(x)
net = x - K * r * np.sin(np.pi * x)
assert np.all(np.isfinite(net)) and np.isclose(net[0], 0) and np.isclose(net[-1], 1)
fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
ax.plot(x, x, "--", color="#0072B2", label="Baseline affinity")
ax.plot(x, r, ":", color="#D55E00", label="Evaluation activation")
ax.plot(x, net, "-", color="#222222", linewidth=2, label="Illustrative net affinity")
ax.set(xlabel="Conspecific resemblance, x", ylabel="Normalized model value",
       xlim=(0, 1), ylim=(-0.2, 1.05), title="Mathematical illustration — not data")
ax.set_xticks(np.linspace(0, 1, 6))
ax.legend(frameon=False, loc="upper left")
ax.grid(alpha=.2)
save(fig, "07-evaluation-threshold")

d = np.linspace(0, 1, 301)
xx, dd = np.meshgrid(x, d)
surface = xx - K * activation(xx) * dd
assert np.allclose(surface[0], x)
assert np.all(np.diff(surface, axis=0) <= 1e-12)
fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
# Fixed scale includes the full possible model range [-K, 1].
im = ax.pcolormesh(x, d, surface, shading="auto", cmap="viridis",
                   norm=Normalize(-K, 1))
ax.set(xlabel="Conspecific resemblance, x", ylabel="Contextual discrepancy, d",
       xlim=(0, 1), ylim=(0, 1), title="Mathematical illustration — not data")
fig.colorbar(im, ax=ax, label="Model affinity A(x, d)", ticks=[-.9, -.5, 0, .5, 1])
# pcolormesh is vector by default; avoid rasterized exports.
save(fig, "08-response-surface")
