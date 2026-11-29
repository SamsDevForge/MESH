# SPDX-License-Identifier: Apache-2.0
"""Paired behavioral controls for the multispecies survival experiment."""

from dataclasses import asdict, replace
from importlib import metadata
import platform
import tomllib

import numpy as np
from scipy.optimize import brentq

from .agent_pilot import stream
from .study import checksum, source_metadata, write_csv, write_json
from .uv_survival import Config, MEASURES, REFERENCE, SETTINGS, approach, estimate, simulate


ARMS = ("baseline", "valley", "caution", "shuffled")
CONTRASTS = (("valley", "baseline"), ("caution", "baseline"),
             ("valley", "caution"), ("valley", "shuffled"))
CALIBRATION_TOLERANCE = 1e-10


def calibration(config, *, ecology=REFERENCE, registry_factory=None):
    """Match expected mutual contact per designated opportunity in baseline traces."""
    counts = 0
    valley_sum = 0.0
    caution_weights = np.zeros(2)
    for world in range(config.worlds):
        for setting in SETTINGS:
            trace = []
            registry = None if registry_factory is None else registry_factory(config, world)
            simulate(config, world, setting, False, trace=trace, ecology=ecology,
                     registry=registry, species_events=False)
            for event in trace:
                focal = event.possible & event.designated
                base = approach(event.look, False, event.warning, config.near_match_penalty)
                valley = approach(event.look, event.designated, event.warning, config.near_match_penalty)
                valley_sum += (valley * valley[event.peer])[focal].sum()
                base_joint = (base * base[event.peer])[focal]
                both_designated = event.designated[event.peer][focal]
                caution_weights[0] += base_joint[~both_designated].sum()
                caution_weights[1] += base_joint[both_designated].sum()
                counts += np.count_nonzero(focal)
    if not counts:
        raise ValueError("The discovery panel has no designated contact opportunities")
    target = valley_sum / counts
    weights = caution_weights / counts

    def contact_probability(scale):
        return weights[0] * scale + weights[1] * scale ** 2

    scale = 1.0
    if abs(contact_probability(scale) - target) > CALIBRATION_TOLERANCE:
        scale = brentq(lambda value: contact_probability(value) - target, 0, 1, xtol=1e-13)
    matched = contact_probability(scale)
    if abs(matched - target) > CALIBRATION_TOLERANCE:
        raise ValueError("Discovery contact probabilities did not match")
    return {"opportunities": counts, "caution_scale": scale, "expected_valley_contact": target,
            "expected_caution_contact": matched, "absolute_tolerance": CALIBRATION_TOLERANCE}


def shuffle_schedule(trace, seed, world):
    """Shuffle the baseline cue labels over ticks independently for each slot."""
    looks = np.stack([event.look for event in trace])
    order = np.argsort(stream(seed, 813, world).random(looks.shape), axis=0)
    return np.take_along_axis(looks, order, axis=0)


def behavior_counts(trace):
    curves = np.zeros((4, 3), dtype=int)
    near_cues, aligned = 0, 0
    for event in trace:
        focus = event.possible & event.designated
        cues = focus & event.near_cue
        near_cues += int(cues.sum())
        aligned += int(np.count_nonzero(cues & (event.look == 2)))
        for index, mask in enumerate((focus, focus & event.willing, focus & event.contact)):
            curves[:, index] += np.bincount(event.look[mask], minlength=4)
    return curves, near_cues, aligned


def evaluate(config, scale, *, ecology=REFERENCE):
    worlds, founders, response = [], [], []
    for world in range(config.worlds):
        for setting in SETTINGS:
            base_trace = []
            _, base_founders = simulate(config, world, setting, False, trace=base_trace,
                                        ecology=ecology, species_events=False)
            schedule = shuffle_schedule(base_trace, config.seed, world)
            for arm in ARMS:
                if arm == "baseline":
                    trace, records = base_trace, base_founders
                else:
                    trace = []
                    _, records = simulate(config, world, setting, True, trace=trace,
                                          caution_scale=scale if arm == "caution" else None,
                                          cue_schedule=schedule if arm == "shuffled" else None,
                                          ecology=ecology, species_events=False)
                focal = [row for row in records if row["role"] == "focal"]
                keys = dict(world=world, setting=setting, arm=arm)
                founders.extend({**keys, **row} for row in focal)
                curve, near, aligned = behavior_counts(trace)
                apply_dip = arm in {"valley", "shuffled"}
                totals = curve.sum(axis=0)
                averages = {name: np.mean([row[name] for row in focal]) if focal else None for name in MEASURES}
                worlds.append(dict(**keys, designated=len(focal), opportunities=totals[0], willing=totals[1],
                                   contacts=totals[2], dip_cues=near if apply_dip else 0,
                                   aligned_dip_cues=aligned if apply_dip else 0,
                                   contact_rate=totals[2] / totals[0] if totals[0] else None, **averages))
                for look, (opportunities, willing, contacts) in enumerate(curve):
                    response.append(dict(**keys, look=look, opportunities=opportunities,
                                         willing=willing, contacts=contacts))
    return worlds, founders, response


def summarize(config, rows):
    index = {(row["world"], row["setting"], row["arm"]): row for row in rows}
    raw, summary = [], []
    for setting in SETTINGS:
        for first, second in CONTRASTS:
            contrast = f"{first}_minus_{second}"
            for metric in (*MEASURES, "contact_rate"):
                values = []
                for world in range(config.worlds):
                    lhs = index[world, setting, first][metric]
                    rhs = index[world, setting, second][metric]
                    if lhs is not None and rhs is not None:
                        values.append(lhs - rhs)
                        raw.append(dict(world=world, setting=setting, contrast=contrast, metric=metric,
                                        difference=lhs - rhs))
                indices = None
                if len(values) >= 2:
                    indices = stream(config.seed, 814).integers(len(values), size=(config.bootstrap_draws, len(values)))
                summary.append(dict(setting=setting, contrast=contrast, metric=metric, worlds=len(values),
                                    worlds_generated=config.worlds, **estimate(np.asarray(values), indices)))
    return raw, summary


def run_controls(path, out):
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"discovery_seed", "discovery_worlds", "evaluation"}:
        raise ValueError("Expected a discovery seed, discovery world count, and evaluation settings")
    config = Config(**data["evaluation"])
    discovery = replace(config, seed=data["discovery_seed"], worlds=data["discovery_worlds"])
    if discovery.seed == config.seed:
        raise ValueError("Discovery and evaluation seeds must differ")
    matched = calibration(discovery)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "configuration.json", {"discovery": asdict(discovery), "evaluation": asdict(config)})
    write_json(out / "calibration.json", matched)
    worlds, founders, response = evaluate(config, matched["caution_scale"])
    raw, summary = summarize(config, worlds)
    write_csv(out / "world-arms.csv", worlds)
    write_csv(out / "heldout-response.csv", response)
    write_csv(out / "summary.csv", summary)
    for file, rows, header in (
        ("founders.csv", founders, ("world", "setting", "arm", "founder", "species", "family", "role",
                                    "carrier", "alive_at_end", "lineage_size", *MEASURES)),
        ("paired-contrasts.csv", raw, ("world", "setting", "contrast", "metric", "difference")),
    ):
        if rows:
            write_csv(out / file, rows)
        else:
            (out / file).write_bytes((",".join(header) + "\n").encode("ascii"))
    write_json(out / "manifest.json", {
        "experiment": "MESH-EXP06.3", "evidence": "exploratory behavioral control comparison",
        "source": source_metadata(), "status": "complete", "failures": [], "python": platform.python_version(),
        "versions": {name: metadata.version(name) for name in ("mesh-sim", "numpy", "scipy")},
        "config_sha256": checksum(path), "sha256": {p.name: checksum(p) for p in sorted(out.iterdir())},
    })
