"""Independent checks on already-scored, matched development summaries only."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

METRICS = ("current_eeg_standardized_mae", "1s_eeg_crps")
CONTROLS = ("matched_random", "no_edit")


def _rows(path, kind):
    """Select the directed readout rows or the full three-condition state export."""
    common = {"person", "seed", "windows", "loss", "condition", "subset"}
    required = common | ({"target", "readout"} if kind == "readout" else {"metric"})
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns) or not required <= set(columns):
            raise ValueError("Missing or duplicate headers")
        for row in reader:
            if None in row or any(not row[k] or row[k] != row[k].strip() for k in required):
                raise ValueError("Missing or ambiguous input field")
            if row["subset"] != "matched":
                raise ValueError("Provide the matched development subset only")
            if kind == "readout":
                if row["target"] != "current_eeg" or row["condition"] != "directed":
                    continue
                key = row["readout"]
                if key not in ("fixed", "refit"):
                    raise ValueError("Unknown reader")
            else:
                if row["metric"] not in METRICS or row["condition"] not in ("targeted", *CONTROLS):
                    raise ValueError("Unknown metric or direct intervention")
                key = row["metric"], row["condition"]
            yield row, key


def summarize(path, kind, seeds, bootstrap_seed, *, replay_readout=False):
    """Average seeds within people before paired comparisons. Emit aggregates only."""
    if kind not in ("readout", "state"):
        raise ValueError("Select readout or state")
    if replay_readout and kind != "readout":
        raise ValueError("Readout resampling order does not apply to state interventions")
    seeds = tuple(map(str, seeds))
    if len(seeds) != 5 or len(set(seeds)) != 5 or any(not x or x.strip() != x for x in seeds):
        raise ValueError("Declare five distinct frozen seeds")
    counts, losses = {}, {}
    for row, key in _rows(path, kind):
        person, seed = row["person"], row["seed"]
        loss, windows = float(row["loss"]), int(row["windows"])
        if seed not in seeds or windows < 1 or not math.isfinite(loss) or loss < 0:
            raise ValueError("Invalid seed, window count or loss")
        if counts.setdefault(person, windows) != windows:
            raise ValueError("Window counts differ between paired inputs")
        if (person, seed, key) in losses:
            raise ValueError("Duplicate participant, seed and condition")
        losses[person, seed, key] = loss
    if len(counts) != 16 or sum(counts.values()) != 1437:
        raise ValueError("Expected 16 participants and 1,437 matched windows")

    def within_people(key):
        try:
            return np.mean([[losses[p, s, key] for s in seeds] for p in sorted(counts)], axis=1)
        except KeyError:
            raise ValueError("Missing participant, seed or condition") from None

    draws = 10_000 if kind == "readout" else 20_000
    rng = np.random.default_rng(bootstrap_seed)
    if replay_readout:
        # Recreate the generator position before the first recovery percentage.
        # The original report bootstraps six arm means per target, then one
        # paired contrast per model seed per target. Each uses the same 16 people.
        targets, conditions, readers = 3, 3, 2
        prior_intervals = targets * (conditions * readers + len(seeds))
        for _ in range(prior_intervals):
            rng.integers(len(counts), size=(draws, len(counts)))
    indices = rng.integers(len(counts), size=(draws, len(counts)))

    def interval(values):
        low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
        return {"mean": float(values.mean()), "ci95_low": float(low), "ci95_high": float(high)}

    if kind == "readout":
        fixed = within_people("fixed")
        if (fixed <= 0).any():
            raise ValueError("Participant fixed-reader MAE must be positive")
        estimates = {"recovery_percent": interval(100 * (fixed - within_people("refit")) / fixed)}
    else:
        estimates = {
            f"{metric}:targeted-{control}": interval(
                within_people((metric, "targeted")) - within_people((metric, control))
            )
            for metric in METRICS for control in CONTROLS
        }
    return {"estimates": estimates, "participants": len(counts), "matched_windows": sum(counts.values()),
            "model_seeds": len(seeds), "bootstrap_seed": bootstrap_seed, "draws": draws,
            "resampling_order": "readout-report" if replay_readout else "independent"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["readout", "state"])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--seeds", nargs=5, required=True, help="Five approved seed labels")
    parser.add_argument("--bootstrap-seed", required=True, type=int, help="Resampling seed")
    parser.add_argument("--replay-readout", action="store_true",
                        help="Use the report's bootstrap order with the original analysis seed and IDs")
    args = parser.parse_args()
    print(json.dumps(summarize(args.csv, args.kind, args.seeds, args.bootstrap_seed,
                               replay_readout=args.replay_readout),
                     indent=2, allow_nan=False))
