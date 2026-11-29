# SPDX-License-Identifier: Apache-2.0
"""Hold-out comparisons across toy ecologies and introduction schedules."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
from functools import partial
from gzip import GzipFile
from importlib import metadata
from io import TextIOWrapper
from math import isfinite
import platform
import re
import tomllib

import numpy as np

from .agent_pilot import stream
from .study import checksum, source_metadata, write_csv, write_json
from .uv_births import BirthRegistry, COHORT_MEASURES, HISTORY_FIELDS, cohort_outcomes
from .uv_controls import ARMS, CONTRASTS, calibration, evaluate, shuffle_schedule
from .uv_survival import Config, Ecology, SETTINGS, estimate, simulate


METRICS = ("survival_ticks", "direct_offspring", "lineage_ticks", "lineage_present",
           "illnesses_per_100_ticks", "conflicts_per_100_ticks")
PRESSURES = {"illness_at_no_conflict": ("disease", "neither"),
             "conflict_at_no_illness": ("conflict", "neither"),
             "illness_conflict_interaction": ("both", "neither", "disease", "conflict")}


@dataclass(frozen=True)
class Design:
    repeat_chance: float
    repeat_followup: int
    survival_margin: float
    target_mcse: float

    def __post_init__(self):
        if not (0 < self.repeat_chance <= 1 and type(self.repeat_followup) is int and self.repeat_followup >= 1):
            raise ValueError("Repeated recruitment requires a positive chance and an integer follow-up")
        for number in (self.survival_margin, self.target_mcse):
            if not isfinite(number) or number <= 0:
                raise ValueError("The decision margin and precision target must be positive and finite")


def read_config(path):
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    config = Config(**raw["evaluation"])
    discovery = replace(config, **raw["discovery"])
    if discovery.seed == config.seed or set(raw["discovery"]) != {"seed", "worlds"}:
        raise ValueError("Discovery needs a separate seed block and world count")
    design = Design(**raw["design"])
    jobs = {}
    for entry in raw["ecologies"]:
        options = dict(entry)
        name = options.pop("name")
        ticks = options.pop("ticks", config.ticks)
        repeated = options.pop("repeated", False)
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in jobs or type(repeated) is not bool:
            raise ValueError(f"Invalid or duplicate ecology: {name}")
        if repeated and ticks <= design.repeat_followup:
            raise ValueError("The repeated cohort needs time to enter before its follow-up")
        jobs[name] = (replace(discovery, ticks=ticks), replace(config, ticks=ticks), Ecology(**options), repeated)
    if not jobs:
        raise ValueError("At least one ecology is required")
    return design, jobs


def histories(config, ecology, factory, scale, out):
    """Stream the raw life histories and keep only the matched outcome records."""
    outcomes = []
    with out.open("xb") as compressed, GzipFile(fileobj=compressed, mode="wb", mtime=0) as data:
        with TextIOWrapper(data, encoding="utf-8", newline="") as text:
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(("world", "setting", "arm", *HISTORY_FIELDS))
            for world in range(config.worlds):
                for setting in SETTINGS:
                    base_trace = []
                    for arm in ARMS:
                        registry = factory(config, world)
                        simulate(config, world, setting, arm != "baseline", ecology=ecology, registry=registry,
                                 species_events=False, trace=base_trace if arm == "baseline" else None,
                                 caution_scale=scale if arm == "caution" else None,
                                 cue_schedule=shuffle_schedule(base_trace, config.seed, world)
                                 if arm == "shuffled" else None)
                        records = registry.rows()
                        writer.writerows((world, setting, arm, *row) for row in records)
                        outcomes.extend(dict(world=world, setting=setting, arm=arm, **row)
                                        for row in cohort_outcomes(records, config.ticks, registry.followup))
    return outcomes


def aggregate(config, records, mode, design):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["world"], row["setting"], row["arm"], row["role"]].append(row)

    def measures(rows):
        total = sum(row["survival_ticks"] for row in rows)
        return [*(np.mean([row[name] for row in rows]) for name in METRICS[:4]),
                100 * sum(row["illnesses"] for row in rows) / total,
                100 * sum(row["conflicts"] for row in rows) / total]

    world_arms, arm_values = [], {}
    for world in range(config.worlds):
        for setting in SETTINGS:
            for arm in ARMS:
                introduced = grouped[world, setting, arm, "introduced"]
                contemporary = grouped[world, setting, arm, "contemporary"]
                if introduced:
                    values = np.array(measures(introduced))
                    if mode == "repeated":
                        values -= measures(contemporary)
                    arm_values[world, setting, arm] = values
                else:
                    values = [None] * len(METRICS)
                world_arms.append(dict(world=world, setting=setting, arm=arm, pairs=len(introduced),
                                       introduced_person_ticks=sum(row["survival_ticks"] for row in introduced),
                                       contemporary_person_ticks=sum(row["survival_ticks"] for row in contemporary),
                                       **dict(zip(METRICS, values))))

    rows, summary = [], []
    bootstrap = stream(config.seed, 828).random((config.bootstrap_draws, config.worlds))
    for first, second in CONTRASTS:
        contrast = f"{first}_minus_{second}"
        differences = {}
        for world in range(config.worlds):
            for setting in SETTINGS:
                lhs = arm_values.get((world, setting, first))
                rhs = arm_values.get((world, setting, second))
                if lhs is not None and rhs is not None:
                    values = differences[world, setting] = lhs - rhs
                    rows.append(dict(world=world, cell=setting, contrast=contrast,
                                     **dict(zip(METRICS, values))))
            for effect, cells in PRESSURES.items():
                if all((world, cell) in differences for cell in cells):
                    values = [differences[world, cell] for cell in cells]
                    difference = values[0] - values[1] if len(values) == 2 else (
                        values[0] + values[1] - values[2] - values[3])
                    rows.append(dict(world=world, cell=effect, contrast=contrast,
                                     **dict(zip(METRICS, difference))))
        for cell in (*SETTINGS, *PRESSURES):
            selected = [row for row in rows if row["cell"] == cell and row["contrast"] == contrast]
            world_ids = [row["world"] for row in selected]
            indices = (bootstrap[:, world_ids] * len(selected)).astype(int) if len(selected) >= 2 else None
            for metric in METRICS:
                values = np.array([row[metric] for row in selected])
                stats = estimate(values, indices)
                mcse = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) >= 2 else None
                decision = survival_decision(stats, design.survival_margin) if metric == "survival_ticks" else ""
                summary.append(dict(cell=cell, contrast=contrast, metric=metric, eligible_worlds=len(values),
                                    empty_worlds=config.worlds - len(values), mcse=mcse,
                                    meets_target=mcse is not None and mcse <= design.target_mcse,
                                    survival_decision=decision, **stats))
    return world_arms, rows, summary


def survival_decision(interval, margin):
    low, high = interval["ci95_low"], interval["ci95_high"]
    if low is None:
        return "unresolved"
    if low > margin:
        return "favorable"
    if high < -margin:
        return "harmful"
    if -margin <= low <= high <= margin:
        return "negligible"
    return "unresolved"


def run_ecology(name, discovery, config, ecology, repeated, design, out):
    modes = ("pulse", "repeated") if repeated else ("pulse",)
    for mode in modes:
        folder = out / name / mode
        folder.mkdir(parents=True)
        factory = partial(BirthRegistry, chance=design.repeat_chance, followup=design.repeat_followup)
        matched = calibration(discovery, ecology=ecology, registry_factory=factory if mode == "repeated" else None)
        scale = matched["caution_scale"]
        if mode == "repeated":
            cohorts = histories(config, ecology, factory, scale, folder / "life-histories.csv.gz")
        else:
            raw_worlds, founders, _ = evaluate(config, scale, ecology=ecology)
            write_csv(folder / "contact-counts.csv", (
                {key: row[key] for key in ("world", "setting", "arm", "opportunities", "contacts", "dip_cues",
                                          "aligned_dip_cues")} for row in raw_worlds))
            cohorts = []
            for row in founders:
                cohorts.append(dict(world=row["world"], setting=row["setting"], arm=row["arm"],
                                    pair=row["family"], individual=row["founder"], role="introduced", born=0,
                                    **{metric: row[metric] for metric in COHORT_MEASURES if metric != "illnesses"},
                                    illnesses=row["new_illnesses"]))
        world_arms, pairs, summary = aggregate(config, cohorts, mode, design)
        write_json(folder / "calibration.json", matched)
        write_csv(folder / "world-arms.csv", world_arms)
        write_csv(folder / "summary.csv", summary)
        for file, rows, fields in (
            ("cohorts.csv", cohorts, ("world", "setting", "arm", "pair", "individual", "role", "born", *COHORT_MEASURES)),
            ("paired.csv", pairs, ("world", "cell", "contrast", *METRICS)),
        ):
            if rows:
                write_csv(folder / file, rows)
            else:
                (folder / file).write_bytes((",".join(fields) + "\n").encode("ascii"))
        print(f"Completed {name} {mode}", flush=True)


def run_followup(path, out, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    design, jobs = read_config(path)
    source = source_metadata()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "configuration.json", {"design": asdict(design), "ecologies": {
        name: {"discovery": asdict(discovery), "evaluation": asdict(config), "ecology": asdict(ecology),
               "repeated": repeated} for name, (discovery, config, ecology, repeated) in jobs.items()}})
    if workers == 1:
        for name, args in jobs.items():
            run_ecology(name, *args, design, out)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            futures = [pool.submit(run_ecology, name, *args, design, out) for name, args in jobs.items()]
            for future in futures:
                future.result()
    write_json(out / "manifest.json", {
        "experiment": "MESH-EXP06.3", "evidence": "held-out synthetic ecology comparison", "status": "complete",
        "source": source, "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("mesh-sim", "numpy", "scipy")},
        "config_sha256": checksum(path),
        "sha256": {p.relative_to(out).as_posix(): checksum(p) for p in sorted(out.rglob("*")) if p.is_file()},
    })
