# SPDX-License-Identifier: Apache-2.0
"""Render S0 figures from persisted study tables."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .study import checksum, write_json

P_COLOR = "#0072B2"
E_COLOR = "#B64A00"
CONTEXT_COLOR = "#586477"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def series(rows, key):
    return [float(row[key]) for row in rows]


def draw_series(ax, rows):
    t = series(rows, "t")
    ax.plot(t, series(rows, "p"), color=P_COLOR, label="Exposure p")
    ax.plot(t, series(rows, "e"), color=E_COLOR, linestyle="--", label="Evaluation e")
    observations = [row for row in rows if row["observed_p"]]
    if observations:
        ax.scatter(series(observations, "t"), series(observations, "observed_p"),
                   color=P_COLOR, s=7, alpha=0.3, label="Sampled exposure")
    ax.set(xlabel="Model update", ylabel="State", ylim=(-0.025, 1.025))


def plot_trajectories(cases, config):
    columns = min(3, len(cases))
    nrows = (len(cases) + columns - 1) // columns
    figure, axes = plt.subplots(nrows, columns, figsize=(4 * columns, 2.6 * nrows),
                                squeeze=False, layout="constrained")
    for ax, (name, rows) in zip(axes.flat, cases.items()):
        draw_series(ax, rows)
        horizon = config[name]["horizon"]
        for event in config[name]["interventions"]:
            ax.axvline(event["t"], color=CONTEXT_COLOR, linestyle=":", lw=1)
        ax.set(title=name.replace("_", " "), xlim=(0, horizon))
        ax.legend(loc="best", fontsize=8)
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    return figure


def plot_phase(cases):
    figure, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    all_names = list(cases)
    preferred = [name for name in ("reciprocal", "strong_low", "strong_high", "exposure_only",
                                   "evaluation_only") if name in cases]
    for name in preferred or all_names[:5]:
        rows = cases[name]
        p, e = series(rows, "p"), series(rows, "e")
        line, = ax.plot(p, e, label=name.replace("_", " "))
        ax.scatter(p[0], e[0], color=line.get_color(), marker="o")
        ax.scatter(p[-1], e[-1], color=line.get_color(), marker="x")
    ax.set(xlabel="Exposure p", ylabel="Evaluation e", xlim=(0, 1), ylim=(0, 1),
           title="Circle = initial state · cross = last computed state")
    ax.legend()
    return figure


def plot_equilibria(branches):
    figure, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for label, color, marker in (("stable", P_COLOR, "o"), ("unstable", E_COLOR, "x"),
                                 ("boundary", CONTEXT_COLOR, "D")):
        rows = [row for row in branches if row["stability"] == label]
        if rows:
            ax.scatter(series(rows, "b_equals_g"), series(rows, "p_star"), s=16,
                       color=color, marker=marker, label=label.capitalize())
    ax.set(xlabel="Coupling along b = g", ylabel="Equilibrium exposure p*",
           title="Centered intercepts u = −b/2, v = −g/2 · delay = 0", ylim=(0, 1))
    ax.legend()
    return figure


def plot_grid(grid, field):
    delays = sorted({int(row["d"]) for row in grid})
    sensitivity = field == "dp_du"
    if sensitivity:
        delays = delays[:1]  # Equilibrium sensitivity is independent of delay.
    figure, axes = plt.subplots(1, len(delays), figsize=(5.6 * len(delays), 4.8),
                                squeeze=False, layout="constrained")
    axis = sorted({float(row["b"]) for row in grid})
    for ax, delay in zip(axes.flat, delays):
        lookup = {(float(row["b"]), float(row["g"])): row[field] for row in grid
                  if int(row["d"]) == delay}
        image = np.array([[float(lookup[b, g]) if lookup[b, g] else np.nan
                           for b in axis] for g in axis])
        limit = 2 if sensitivity else max(0.01, np.max(abs(image)))
        colors = matplotlib.colormaps["RdBu"].with_extremes(bad="#d8dee7")
        mesh = ax.pcolormesh(axis, axis, image, shading="nearest", cmap=colors, vmin=-limit, vmax=limit,
                             rasterized=True)
        if not sensitivity and image.min() < 0 < image.max():
            ax.contour(axis, axis, image, levels=[0], colors="#263247", linewidths=1)
        caption = "At p* = e* = 0.5 · gray marks near-fold points" if sensitivity else f"Delay = {delay}"
        figure.colorbar(mesh, ax=ax, extend="both" if sensitivity else "neither",
                        label="∂p*/∂u (clipped)" if sensitivity else "1 − spectral radius")
        ax.set(xlabel="Evaluation → exposure (b)", ylabel="Exposure → evaluation (g)", title=caption)
    return figure


def plot_delay(cases, config):
    figure, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name, rows in cases.items():
        events = config[name]["interventions"]
        if not events:
            continue
        t = np.array(series(rows, "t")) - events[0]["t"]
        d = config[name]["parameters"]["d"]
        line, = ax.plot(t, series(rows, "p"), label=f"{name.replace('_', ' ')} · p (d={d})")
        ax.plot(t, series(rows, "e"), color=line.get_color(), linestyle="--",
                label=f"{name.replace('_', ' ')} · e (d={d})")
    ax.axvline(0, color=CONTEXT_COLOR, linestyle=":", label="First intercept change")
    if not any(case["interventions"] for case in config.values()):
        ax.text(0.5, 0.5, "No intercept interventions configured", transform=ax.transAxes, ha="center")
    ax.set(xlabel="Model updates relative to first intervention", ylabel="State")
    ax.legend()
    return figure


def render(run: Path):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("analysis requires a completed study")
    for name, expected in manifest["sha256"].items():
        if checksum(run / name) != expected:
            raise ValueError(f"study checksum mismatch: {name}")
    config = json.loads((run / "configuration.json").read_text(encoding="utf-8"))["cases"]
    trajectories = read_rows(run / "trajectories.csv")
    cases = {name: [row for row in trajectories if row["case"] == name] for name in config}
    grid = read_rows(run / "stability-sensitivity.csv")
    branches = read_rows(run / "equilibria.csv")
    output = run / "figures"
    output.mkdir(exist_ok=False)
    figures = (
        ("01-time-series", "Time series", plot_trajectories, (cases, config)),
        ("02-phase-portraits", "Phase portraits", plot_phase, (cases,)),
        ("03-equilibrium-branches", "Equilibrium branches", plot_equilibria, (branches,)),
        ("04-stability", "Local stability of the centered equilibrium", plot_grid, (grid, "margin")),
        ("05-sensitivity", "Equilibrium sensitivity to u", plot_grid, (grid, "dp_du")),
        ("06-delay-response", "Response to an intercept change", plot_delay, (cases, config)),
    )
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18}):
        for filename, title, plot, arguments in figures:
            figure = plot(*arguments)
            figure.suptitle(f"{title}\nMESH-R1 · P04 mathematical verification", fontsize=14)
            figure.savefig(output / f"{filename}.png", dpi=150)
            figure.savefig(output / f"{filename}.pdf", metadata={"CreationDate": None, "ModDate": None})
            plt.close(figure)
    write_json(output / "manifest.json", {"sha256": {path.name: checksum(path)
                                                    for path in sorted(output.iterdir())}})
