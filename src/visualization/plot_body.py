"""Redraw archived group differences without participant records."""
import csv
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path(__file__).resolve().parents[1] / "source_tables/body_contrasts.csv"
LABELS = {
    "body_slow": "Slow body features", "current_eeg": "Current EEG",
    "history_eeg": "Past EEG", "dosing_history": "Dose history",
    "eeg": "EEG alone", "matched_shuffle": "Shuffled body", "mask_only": "Mask alone",
}


def load(path=SOURCE):
    groups = {"MAE": {}, "CRPS": {}}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            metric = row["metric"]
            key = row["target"] if metric == "MAE" else row["reference"]
            if (row["people"] != "16" or key in groups[metric] or
                    (metric == "MAE" and row["reference"] != "eeg") or
                    (metric == "CRPS" and row["target"] != "weighted_1_5_15")):
                raise ValueError("Unexpected cohort or comparison")
            a, b, delta, low, high = (float(row[k]) for k in
                ("body_mean", "reference_mean", "difference", "ci_low", "ci_high"))
            if not (all(map(math.isfinite, (a, b, delta, low, high))) and
                    low <= delta <= high and math.isclose(a - b, delta, abs_tol=1e-12)):
                raise ValueError(f"Inconsistent contrast: {key}")
            groups[metric][key] = delta, low, high
    if (set(groups["MAE"]) != set(list(LABELS)[:4]) or
            set(groups["CRPS"]) != set(list(LABELS)[4:])):
        raise ValueError("Missing or unexpected contrast")
    return groups


def draw(output):
    groups = load()
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), layout="constrained")
    for ax, (metric, values) in zip(axes, groups.items()):
        ax.axvline(0, color="0.6", ls="--", lw=1)
        for i, (key, (delta, low, high)) in enumerate(values.items()):
            ax.errorbar(delta, i, xerr=[[delta-low], [high-delta]], fmt="o",
                        color="#126782", capsize=4)
        ax.set_yticks(range(len(values)), [LABELS[k] for k in values])
        ax.set_ylim(len(values)-0.5, -0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("Readout MAE relative to EEG alone" if metric == "MAE"
                     else "Weighted forecast CRPS relative to each control", loc="left")
    fig.supxlabel("Genuine body minus reference (95% CI)     ·     Positive = greater error")
    with Path(output).open("xb") as stream:
        fig.savefig(stream, format="svg")
    plt.close(fig)


if __name__ == "__main__":
    draw(sys.argv[1])
