# SPDX-License-Identifier: Apache-2.0
"""Independent consistency checks for the archived ecology comparison."""

from collections import defaultdict
import csv
import gzip
from itertools import groupby
import json
from math import isclose, sqrt
from statistics import mean, stdev

import numpy as np

from .agent_pilot import stream
from .study import checksum
from .uv_births import COHORT_MEASURES, HISTORY_FIELDS
from .uv_controls import ARMS, CONTRASTS
from .uv_ecology import METRICS, PRESSURES
from .uv_survival import SETTINGS


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def reconstruct_lives(path, horizon, followup):
    """Traverse descendants forward from each matched birth and count per-tick presence."""
    with gzip.open(path, "rt", newline="", encoding="utf-8") as source:
        key = lambda row: (row["world"], row["setting"], row["arm"])
        for block, records in groupby(csv.DictReader(source), key=key):
            histories = {}
            children = defaultdict(list)
            controls = set()
            for row in records:
                record = {name: int(row[name]) for name in HISTORY_FIELDS}
                subject = record["individual"]
                verify(subject not in histories, "Duplicate individual")
                born, died = record["born"], record["died"]
                record["stop"] = horizon + 1 if died == -1 else died
                verify(0 <= born < record["stop"] <= horizon + 1, "Invalid birth or death")
                parent, origin = record["parent"], record["origin"]
                if parent >= 0:
                    ancestor = histories[parent]
                    verify(ancestor["born"] < born < ancestor["stop"] and ancestor["species"] == record["species"],
                           "Parent invalid at recorded birth")
                    verify(origin == ancestor["origin"] or origin == subject and ancestor["origin"] == -1,
                           "Origin inheritance mismatch")
                    children[parent].append(subject)
                else:
                    verify(born == 0 and origin == -1, "Invalid founder")
                histories[subject] = record

            for carrier in histories.values():
                peer = carrier["contemporary"]
                if peer < 0:
                    continue
                pair = carrier["individual"]
                born = carrier["born"]
                census = born + followup
                control = histories[peer]
                verify(carrier["origin"] == pair and control["origin"] == -1 and census <= horizon
                       and control["born"] == born and control["species"] == carrier["species"]
                       and peer not in controls, "Ineligible contemporary")
                controls.add(peer)
                for role, individual in (("introduced", pair), ("contemporary", peer)):
                    person = histories[individual]
                    direct = sum(histories[child]["born"] <= census for child in children[individual])
                    alive_ticks = set()
                    pending = [individual]
                    present = 0
                    while pending:
                        descendant = pending.pop()
                        life = histories[descendant]
                        if life["born"] <= census:
                            alive_ticks.update(range(life["born"] + 1, min(life["stop"], census) + 1))
                            present |= int(life["stop"] > census)
                            pending.extend(children[descendant])
                    risk = min(followup, person["stop"] - born)
                    verify(max(person["illnesses"], person["conflicts"]) <= risk, "Events exceed time at risk")
                    yield (*block, str(pair), str(individual), role, born, risk, direct, len(alive_ticks), present,
                           person["illnesses"], person["conflicts"])


def audit_mode(folder, mode, config, design):
    indexed = defaultdict(list)
    cohort = table(folder / "cohorts.csv")
    if mode == "repeated":
        actual = set(reconstruct_lives(folder / "life-histories.csv.gz", config["ticks"], design["repeat_followup"]))
        expected = {(*(row[key] for key in ("world", "setting", "arm", "pair", "individual", "role")),
                     *(int(row[key]) for key in ("born", *COHORT_MEASURES))) for row in cohort}
        verify(len(expected) == len(cohort) and actual == expected, "Life records and cohort outcomes disagree")
    for row in cohort:
        indexed[int(row["world"]), row["setting"], row["arm"], row["role"]].append(row)

    def means(rows):
        ticks = sum(int(person["survival_ticks"]) for person in rows)
        return np.array([*(mean(int(person[name]) for person in rows) for name in METRICS[:4]),
                         *(100 * sum(int(person[name]) for person in rows) / ticks for name in ("illnesses", "conflicts"))])

    def check_value(row, column, value):
        seen = row[column]
        verify(seen == "" if value is None else isclose(float(seen), value, abs_tol=1e-12),
               f"Published value disagrees for {column}")

    worlds = {}
    for row in table(folder / "world-arms.csv"):
        key = int(row["world"]), row["setting"], row["arm"]
        focal, control = indexed[(*key, "introduced")], indexed[(*key, "contemporary")]
        verify(len(focal) == int(row["pairs"]) and (mode != "repeated" or len(focal) == len(control)),
               "Incorrect matched pair counts")
        for role, people in (("introduced", focal), ("contemporary", control)):
            verify(sum(int(p["survival_ticks"]) for p in people) == int(row[f"{role}_person_ticks"]),
                   "Incorrect person-ticks")
        if focal:
            values = means(focal) - means(control) if mode == "repeated" else means(focal)
            worlds[key] = values
            for name, value in zip(METRICS, values):
                check_value(row, name, value)

    paired = {}
    for first, second in CONTRASTS:
        contrast = f"{first}_minus_{second}"
        for world in range(config["worlds"]):
            cells = {setting: worlds[world, setting, first] - worlds[world, setting, second]
                     for setting in SETTINGS if (world, setting, first) in worlds and (world, setting, second) in worlds}
            for effect, names in PRESSURES.items():
                if all(name in cells for name in names):
                    cells[effect] = sum(cells[name] * sign for name, sign in
                                        zip(names, (1, -1) if len(names) == 2 else (1, 1, -1, -1)))
            paired.update({(world, cell, contrast): vector for cell, vector in cells.items()})
    published = table(folder / "paired.csv")
    verify({(int(r["world"]), r["cell"], r["contrast"]) for r in published} == paired.keys()
           and len(published) == len(paired), "Published world contrasts differ in coverage")
    for row in published:
        vector = paired[int(row["world"]), row["cell"], row["contrast"]]
        for name, value in zip(METRICS, vector):
            check_value(row, name, value)
    bootstrap = stream(config["seed"], 828).random((config["bootstrap_draws"], config["worlds"]))
    summary = table(folder / "summary.csv")
    for row in summary:
        column = METRICS.index(row["metric"])
        ids = [w for w in range(config["worlds"]) if (w, row["cell"], row["contrast"]) in paired]
        values = [paired[w, row["cell"], row["contrast"]][column] for w in ids]
        verify(len(ids) == int(row["eligible_worlds"]) and config["worlds"] - len(ids) == int(row["empty_worlds"]),
               "Incorrect eligibility")
        check_value(row, "mean", mean(values) if values else None)
        check_value(row, "mcse", stdev(values) / sqrt(len(values)) if len(values) > 1 else None)
        if len(ids) > 1:
            draws = np.floor(bootstrap[:, ids] * len(ids)).astype(int)
            lower, upper = np.percentile(np.take(values, draws).mean(axis=1), (2.5, 97.5))
            check_value(row, "ci95_low", lower)
            check_value(row, "ci95_high", upper)
    return len(cohort), len(paired), len(summary)


def audit(path):
    manifest = json.loads((path / "manifest.json").read_bytes())
    config = json.loads((path / "configuration.json").read_bytes())
    verify(manifest["status"] == "complete", "Run was incomplete")
    for file, digest in manifest["sha256"].items():
        verify(checksum(path / file) == digest, f"Checksum mismatch for {file}")
    counts = np.zeros(3, dtype=int)
    for name, scenario in config["ecologies"].items():
        for mode in (("pulse", "repeated") if scenario["repeated"] else ("pulse",)):
            counts += audit_mode(path / name / mode, mode, scenario["evaluation"], config["design"])
    print(f"Verified {counts[0]} cohort records, {counts[1]} paired vectors, and {counts[2]} summary rows")
