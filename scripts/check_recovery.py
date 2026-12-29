"""Independent recovery checks. Never exports person-level estimates."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(map(str, range(3101, 3106)))
ARMS = (("directed", "fixed"), ("directed", "refit"), ("random", "fixed"), ("random", "refit"))
SAMPLES = {"matched": (16, 1437), "all_common": (20, 2429)}


def public_means():
    cells = {}
    with (ROOT / "data/panels/refit_means.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["target"] != "current_eeg":
                continue
            key = row["seed"], row["condition"], row["readout"]
            if key in cells or int(row["n"]) != 16:
                raise ValueError("Ambiguous seed means")
            cells[key] = float(row["mean_mae"])
    grid = np.array([[cells[s, c, r] for c, r in ARMS] for s in SEEDS])
    if len(cells) != grid.size or not np.isfinite(grid).all():
        raise ValueError("Unexpected public grid")
    return grid


def load(path, sample):
    n, windows = SAMPLES[sample]
    fields = {"subset", "person", "seed", "windows", "condition", "readout", "target", "loss"}
    cells, counts = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if set(reader.fieldnames or []) != fields or len(reader.fieldnames) != len(fields):
            raise ValueError("Expect exactly the eight documented columns")
        for row in reader:
            if None in row or any(not v or v != v.strip() for v in row.values()):
                raise ValueError("Malformed record")
            if row["subset"] != sample or row["target"] != "current_eeg":
                raise ValueError("Separate the two samples and select current EEG")
            person, seed = row["person"], row["seed"]
            arm = row["condition"], row["readout"]
            value, count = float(row["loss"]), int(row["windows"])
            key = (person, seed, *arm)
            if key in cells or seed not in SEEDS or arm not in ARMS:
                raise ValueError("Duplicate or unknown cell")
            if count <= 0 or counts.setdefault(person, count) != count:
                raise ValueError("Unpaired window counts")
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid MAE")
            cells[key] = value
    if len(counts) != n or sum(counts.values()) != windows or len(cells) != n * 20:
        raise ValueError("Incomplete person-by-seed grid or unexpected window total")
    grid = np.array([[[cells[p, s, c, r] for c, r in ARMS] for s in SEEDS] for p in sorted(counts)])
    if sample == "matched" and not np.allclose(grid.mean(axis=0), public_means(), atol=1e-8, rtol=0):
        raise ValueError("Matched data disagree with published seed means")
    return grid


def exact(d):
    # Enumerate all signs, including both tails and ties. Block to bound memory.
    threshold = abs(d.sum()) - 1e-12 * np.abs(d).sum()
    hits = 0
    for start in range(0, 2 ** len(d), 4096):
        v = np.arange(start, min(start + 4096, 2 ** len(d)))
        signs = 1 - 2 * ((v[:, None] >> np.arange(len(d))) & 1)
        hits += np.count_nonzero(np.abs(signs @ d) >= threshold)
    return hits / 2 ** len(d)


def analyse(grid, seed):
    fixed, refit, control, adapted = grid.mean(axis=1).T
    d = (fixed - refit) - (control - adapted)
    draws = np.random.default_rng(seed).choice(d, size=(20000, len(d))).mean(axis=1)
    return dict(n=len(d), mean=float(d.mean()), positive=int((d > 0).sum()),
                bootstrap_seed=seed, draws=20000, percentile95=np.quantile(draws, [.025, .975]).tolist(),
                exact_two_sided_p=exact(d))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--sample", choices=SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int)
    args = parser.parse_args()
    if args.csv is None and args.sample is None and args.bootstrap_seed is None:
        a, b, c, d = public_means().mean(axis=0)
        result = dict(directed=float(a-b), random=float(c-d), interaction=float((a-b)-(c-d)))
    elif args.csv and args.sample and args.bootstrap_seed is not None:
        if args.csv.resolve().is_relative_to(ROOT):
            parser.error("Keep private data outside the checkout")
        result = analyse(load(args.csv, args.sample), args.bootstrap_seed)
    else:
        parser.error("Supply all three options or none")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
