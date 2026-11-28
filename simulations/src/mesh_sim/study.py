# SPDX-License-Identifier: Apache-2.0
"""Execute the S0 study and write reproducible numeric tables."""

import csv
from dataclasses import asdict, replace
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
from time import perf_counter
import tomllib

import numpy as np

from .analysis import (
    BOUNDARY_TOLERANCE, PERTURBATION, PERTURBATION_STEPS, ROOT_TOLERANCE,
    SENSITIVITY_STEP, equilibria, equilibrium_residual, linearization, perturbation_error,
)
from .models.mesh_r1 import Intervention, Parameters, Scenario, finite, simulate

PARAMETERS = tuple(Parameters.__dataclass_fields__)
SPECTRUM_TOLERANCE = 1e-5
PERTURBATION_TOLERANCE = 2e-6
SENSITIVITY_RTOL = 2e-5
SENSITIVITY_ATOL = 1e-8


def parse_scenario(values):
    data = values.copy()
    model = Parameters(**{name: data.pop(name) for name in PARAMETERS})
    data["history"] = tuple(data["history"])
    data["interventions"] = tuple(Intervention(**event) for event in data.get("interventions", []))
    return Scenario(model, **data)


def read_study(path):
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    base = config.pop("base", None)
    if base is not None:
        base_config = tomllib.loads((path.parent / base).read_text(encoding="utf-8"))
        if "base" in base_config or set(config) != {"sweep"}:
            raise ValueError("a derived config can override the sweep table of a single base")
        config = {**base_config, **config}
    if set(config) != {"defaults", "sweep", "cases"} or not config["cases"]:
        raise ValueError("expected defaults, sweep, and at least one named case")
    cases = {}
    for name, overrides in config["cases"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"invalid case name: {name}")
        cases[name] = parse_scenario({**config["defaults"], **overrides})
    sweep = config["sweep"]
    if set(sweep) != {"limit", "points", "delays"}:
        raise ValueError("sweep requires limit, points, and delays")
    limit, points, delays = sweep["limit"], sweep["points"], sweep["delays"]
    if not finite(limit) or limit <= 0 or type(points) is not int or points < 3:
        raise ValueError("sweep requires a positive limit and at least three points")
    if (not delays or len(delays) != len(set(delays)) or
            any(type(delay) is not int or delay < 0 for delay in delays)):
        raise ValueError("sweep delays must be distinct nonnegative integers")
    return cases, sweep


def trajectory_rows(name, scenario, trajectory):
    for t, (p, e) in enumerate(zip(trajectory.p, trajectory.e)):
        count = None if trajectory.encounter_count is None else int(trajectory.encounter_count[t])
        yield {
            "case": name, "t": t, "p": p, "e": e, "encounter_count": count,
            "sample_size": scenario.sample_size,
            "observed_p": None if count is None else count / scenario.sample_size,
        }


def sensitivity(model, p, e, gain):
    if abs(1 - gain) < 1e-3:
        return None, None, None
    branches = []
    for step in (-SENSITIVITY_STEP, SENSITIVITY_STEP):
        nearby = equilibria(replace(model, u=model.u + step))
        branches.append(min(nearby, key=lambda pair: abs(pair[0] - p)))
    analytic = p * (1 - p) / (1 - gain), model.g * e * (1 - e) * p * (1 - p) / (1 - gain)
    numerical = tuple((high - low) / (2 * SENSITIVITY_STEP) for low, high in zip(*branches))
    passed = all(np.isclose(actual, expected, rtol=SENSITIVITY_RTOL, atol=SENSITIVITY_ATOL)
                 for actual, expected in zip(numerical, analytic))
    return analytic, numerical, passed


def endpoint(scenario, trajectory):
    p, e = trajectory.p[-1], trajectory.e[-1]
    history = np.concatenate((scenario.history[:-1], trajectory.p))
    lag_error = max(abs(history[-scenario.parameters.d - 1:] - p))
    residual = max(equilibrium_residual(scenario.final_parameters, p, e), lag_error)
    return {"p_end": p, "e_end": e, "endpoint_residual": residual,
            "endpoint_status": "fixed-point residual met" if residual <= ROOT_TOLERANCE
            else "finite-horizon endpoint"}


def comparison_rows(name, scenario, trajectory):
    model = scenario.final_parameters
    for index, (p, e) in enumerate(equilibria(model), start=1):
        stability = linearization(model, p, e)
        analytic, numerical, checked = sensitivity(model, p, e, stability.gain)
        local_error = perturbation_error(model, p, e)
        residual = equilibrium_residual(model, p, e)
        state = endpoint(scenario, trajectory)
        yield {
            "case": name, "branch": index, "p_star": p, "e_star": e, "horizon": scenario.horizon,
            "root_residual": residual, **state, "endpoint_distance": max(
                abs(state["p_end"] - p), abs(state["e_end"] - e)),
            **asdict(stability), "local_perturbation_error": local_error,
            "dp_du_analytic": None if analytic is None else analytic[0],
            "dp_du_numeric": None if numerical is None else numerical[0],
            "dp_du_error": None if analytic is None else abs(numerical[0] - analytic[0]),
            "de_du_analytic": None if analytic is None else analytic[1],
            "de_du_numeric": None if numerical is None else numerical[1],
            "de_du_error": None if analytic is None else abs(numerical[1] - analytic[1]),
            "sensitivity_status": ("skipped near fold" if checked is None
                                   else "pass" if checked else "fail"),
            "perturbation_status": ("skipped near state bound" if local_error is None
                                    else "pass" if local_error <= PERTURBATION_TOLERANCE else "fail"),
            "check": "pass" if (residual <= ROOT_TOLERANCE
                                and stability.label == stability.analytic_label
                                and stability.spectrum_error <= SPECTRUM_TOLERANCE
                                and (local_error is None or local_error <= PERTURBATION_TOLERANCE)
                                and checked is not False) else "fail",
        }


def sweep_rows(config):
    values = np.linspace(-config["limit"], config["limit"], config["points"]).tolist()
    model = Parameters(0, 0, 0, 0, 0.25, 0.5, 0)
    branches = []
    grid = []
    for b in values:
        diagonal = replace(model, b=b, g=b, u=-b / 2, v=-b / 2)
        for p, e in equilibria(diagonal):
            stability = linearization(diagonal, p, e)
            branches.append({"b_equals_g": b, "p_star": p, "e_star": e,
                             "stability": stability.label, "margin": stability.margin})
        for g in values:
            for d in config["delays"]:
                centered = replace(model, b=b, g=g, u=-b / 2, v=-g / 2, d=d)
                stability = linearization(centered, 0.5, 0.5)
                gain = stability.gain
                grid.append({"b": b, "g": g, "d": d, "gain": gain, "margin": stability.margin,
                             "stability": stability.label, "analytic_stability": stability.analytic_label,
                             "spectrum_error": stability.spectrum_error,
                             "dp_du": None if abs(1 - gain) < 1e-3 else 0.25 / (1 - gain)})
    return branches, grid


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=first.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def source_metadata():
    package = Path(__file__).resolve().parent
    files = {path.relative_to(package).as_posix(): checksum(path)
             for path in sorted(package.rglob("*.py"))}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None, "files": files}
    return {"revision": revision.strip(), "dirty": bool(status), "files": files}


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def run_study(config_path: Path, out: Path):
    start = perf_counter()
    cases, sweep = read_study(config_path)
    source = source_metadata()
    out.mkdir(parents=True, exist_ok=False)
    configuration = {"cases": {name: asdict(scenario) for name, scenario in cases.items()}, "sweep": sweep}
    write_json(out / "configuration.json", configuration)
    trajectories = {name: simulate(scenario) for name, scenario in cases.items()}
    write_csv(out / "trajectories.csv", (row for name, trajectory in trajectories.items()
                                        for row in trajectory_rows(name, cases[name], trajectory)))
    comparisons = [row for name, trajectory in trajectories.items()
                   for row in comparison_rows(name, cases[name], trajectory)]
    write_csv(out / "comparisons.csv", comparisons)
    branches, grid = sweep_rows(sweep)
    write_csv(out / "equilibria.csv", branches)
    write_csv(out / "stability-sensitivity.csv", grid)
    failures = [f"{row['case']} branch {row['branch']}" for row in comparisons if row["check"] != "pass"]
    failures.extend(f"b={row['b']}, g={row['g']}, d={row['d']}" for row in grid
                    if row["stability"] != row["analytic_stability"]
                    or row["spectrum_error"] > SPECTRUM_TOLERANCE)
    write_json(out / "manifest.json", {
        "study": "S0", "proposition": "MESH-P04",
        "evidence": "mathematical verification", "time_unit": "one model update",
        "source": source, "configuration_file": config_path.name, "status": "failed" if failures else "complete",
        "failures": failures, "versions": {name: metadata.version(name)
                                          for name in ("mesh-sim", "numpy", "scipy", "matplotlib")},
        "python": platform.python_version(), "platform": platform.platform(),
        "elapsed_seconds": round(perf_counter() - start, 6),
        "tolerances": {"root": ROOT_TOLERANCE, "boundary": BOUNDARY_TOLERANCE,
                       "spectrum": SPECTRUM_TOLERANCE, "perturbation": PERTURBATION_TOLERANCE,
                       "perturbation_size": PERTURBATION, "perturbation_updates": PERTURBATION_STEPS,
                       "sensitivity_step": SENSITIVITY_STEP, "sensitivity_rtol": SENSITIVITY_RTOL,
                       "sensitivity_atol": SENSITIVITY_ATOL},
        "sha256": {path.name: checksum(path) for path in sorted(out.iterdir())},
    })
    if failures:
        raise ValueError(f"{len(failures)} mathematical checks failed. See {out / 'manifest.json'}")
