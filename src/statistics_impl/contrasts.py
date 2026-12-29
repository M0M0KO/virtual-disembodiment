"""Recompute available mean contrasts. Keep interval readbacks separate."""
import csv
import json
import math
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "source_tables"


def read(name):
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize():
    means, intervals = {}, {}
    for r in read("body_contrasts.csv"):
        key = "/".join(r[k] for k in ("metric", "target", "reference"))
        diff = float(r["body_mean"]) - float(r["reference_mean"])
        if (int(r["people"]) != 16 or key in means
                or not math.isclose(diff, float(r["difference"]), abs_tol=1e-12, rel_tol=0)
                or not float(r["ci_low"]) <= diff <= float(r["ci_high"])):
            raise ValueError(key)
        means[key] = diff
    for r in read("eeg_subspace_effects.csv"):
        key = "/".join(r[k] for k in ("metric", "left_condition", "right_condition"))
        lo, point, hi = (float(r[k]) for k in ("ci95_low", "difference", "ci95_high"))
        if (key in intervals or not lo <= point <= hi or r["left_condition"] != "targeted"
                or [int(r[k]) for k in ("participants", "matched_windows", "model_seeds")]
                != [16, 1437, 5]):
            raise ValueError(key)
        intervals[key] = {"reported_difference": point, "includes_zero": lo <= 0 <= hi}
    if len(means) != 7 or len(intervals) != 4:
        raise ValueError("Unexpected comparison count")
    return {"recomputed_body_minus_reference": means, "edit_readback": intervals}


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
