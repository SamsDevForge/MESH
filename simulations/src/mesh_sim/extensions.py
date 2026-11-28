# SPDX-License-Identifier: Apache-2.0
"""Milestone 5 studies, validation controls and reproducible artifacts."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import metadata, resources
import json
import platform
from time import perf_counter
import tomllib

from .models.mesh_r1 import finite
from .s5_lag import deterministic_study, finite_study
from .s6_lineage import simulate_lineages, summaries
from .s7_perception import perception_study
from .study import checksum, source_metadata, write_csv, write_json


def validate_counts(**parameters):
    for name, (value, minimum) in parameters.items():
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")


@dataclass(frozen=True)
class Lag:
    followup: int
    short_window: int
    tolerance: float
    departure: float
    finite_worlds: int
    finite_size: int

    def __post_init__(self):
        validate_counts(followup=(self.followup, 2), short_window=(self.short_window, 1),
                        finite_worlds=(self.finite_worlds, 2), finite_size=(self.finite_size, 4))
        if self.short_window >= self.followup:
            raise ValueError("short_window must precede the extended follow-up")
        if not all(finite(value) and 0 < value < 1 for value in (self.tolerance, self.departure)):
            raise ValueError("tolerance and departure must be in (0,1)")


@dataclass(frozen=True)
class Demography:
    worlds: int
    horizon: int
    capacity: int

    def __post_init__(self):
        validate_counts(worlds=(self.worlds, 2), horizon=(self.horizon, 24), capacity=(self.capacity, 4))


@dataclass(frozen=True)
class Perception:
    training_runs: int
    trials: int
    discovery_families: int
    test_families: int

    def __post_init__(self):
        validate_counts(training_runs=(self.training_runs, 2), trials=(self.trials, 64),
                        discovery_families=(self.discovery_families, 2), test_families=(self.test_families, 2))


@dataclass(frozen=True)
class Extensions:
    seed: int
    bootstrap_draws: int
    lag: Lag
    lineage: Demography
    perception: Perception

    def __post_init__(self):
        validate_counts(seed=(self.seed, 0), bootstrap_draws=(self.bootstrap_draws, 100))


def read_config(path):
    model = tomllib.loads(path.read_text(encoding="utf-8"))
    for name, kind in (("lag", Lag), ("lineage", Demography), ("perception", Perception)):
        model[name] = kind(**model[name])
    return Extensions(**model)


def verify(lag, outcomes, lineage_history, perception):
    failures = []
    if any(row["end_gap"] or row["separation_area"] for row in lag if row["history"] == "identical"):
        failures.append("identical history control")
    neutral = {}
    for row in lineage_history:
        if row["end_size"] != row["start_size"] + row["births"] - row["deaths"]:
            failures.append("demographic accounting")
            break
        if row["regime"] == "neutral":
            key = row["world"], row["generation"]
            counts = (row["births"], row["deaths"], row["end_size"])
            if neutral.setdefault(key, counts) != counts:
                failures.append("neutral demographic action control")
                break
    if any(row["right_censored"] == row["extinct"] for row in outcomes):
        failures.append("extinction and censoring classification")
    if any(row["joint_valley"] for row in perception["perception-paths"] if row["path"] == "constant"):
        failures.append("constant stimulus path")
    if any(abs(row["latent_shape_discrepancy_r"]) > 1e-14 for row in perception["perception-independence"]):
        failures.append("balanced resemblance and discrepancy")
    return failures


def run_extensions(path, out):
    start = perf_counter()
    config = read_config(path)
    source = source_metadata()
    template = resources.files("mesh_sim").joinpath("perception-viewer.html").read_text(encoding="utf-8")
    source["files"]["perception-viewer.html"] = sha256(template.encode("utf-8")).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "configuration.json", asdict(config))
    lag, lag_trajectories, basins = deterministic_study(config.lag)
    finite = finite_study(config.lag, config.seed)
    history, outcomes = simulate_lineages(config.lineage, config.seed)
    survival, persistence, persistence_gains = summaries(config.lineage, outcomes,
                                                          config.bootstrap_draws, config.seed)
    perception = perception_study(config.perception, config.seed, config.bootstrap_draws)
    tables = {
        "lag-cases": lag, "lag-trajectories": lag_trajectories, "lag-basins": basins, "lag-finite-worlds": finite,
        "lineage-events": history, "lineage-outcomes": outcomes, "lineage-survival": survival,
        "lineage-persistence": persistence, "lineage-rmst-contrasts": persistence_gains,
        **perception,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    failures = verify(lag, outcomes, history, perception)
    if not failures:
        from .extension_plots import render
        render(out, lag_trajectories, survival, perception["perception-surfaces"], config.lag.short_window)
        data = json.dumps(perception["perception-paths"], allow_nan=False)
        (out / "perception-viewer.html").write_text(template.replace("__MESH_PATHS__", data), encoding="utf-8")
    write_json(out / "manifest.json", {
        "milestone": 5, "studies": ["S5", "S6", "S7"],
        "experiments": ["MESH-EXP04.1", "MESH-EXP04.2", "MESH-EXP05.1", "MESH-EXP06.1"],
        "synthetic_preparation": ["MESH-EXP06.2"],
        "evidence": "exploratory synthetic studies", "source": source, "failures": failures,
        "status": "failed" if failures else "complete",
        "elapsed_seconds": round(perf_counter() - start, 6), "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("mesh-sim", "numpy", "scipy", "matplotlib")},
        "sha256": {file.name: checksum(file) for file in sorted(out.iterdir())},
    })
    if failures:
        raise ValueError(f"extension study failed checks: {', '.join(failures)}")
