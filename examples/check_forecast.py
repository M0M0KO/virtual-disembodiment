"""Offline scoring demo or audit of existing aggregate forecast scores."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from virtual_disembodiment.prediction_scores import checked_arrays, matched_arrays, score_arrays


def generated_pair():
    # Unequal numbers of windows make pooled and participant-level means distinct.
    n = 4
    shape = (n, 15, 16)
    left = {
        "participant_id": np.array(["demo-a"] * 3 + ["demo-b"]),
        "recording_id": np.array(["record-1"] * 3 + ["record-2"]),
        "forecast_origin_sec": np.array([60, 65, 70, 60]),
        "observation_cutoff_sec": np.array([60, 65, 70, 60]),
        "supplied_forcing_mg": np.zeros((n, 15, 2)),
        "neural_mean": np.zeros(shape),
        "neural_scale": np.ones(shape),
        "observed_neural": np.zeros(shape),
        "neural_target_mask": np.ones(shape, dtype=bool),
    }
    left["neural_scale"][-1, [0, 4, 14]] = np.array([2, 3, 4])[:, None]
    left["neural_target_mask"][0, 4, 0] = False
    left["observed_neural"][0, 4, 0] = np.nan
    right = {name: values[::-1].copy() for name, values in left.items()}
    right["neural_mean"] += 0.5
    return left, right


def check_gain(record):
    """Check one predeclared forecast contrast, without any test-set access."""
    if (record.get("horizons_s") != [1, 5, 15] or record.get("weights") != [0.2, 0.3, 0.5]
            or record.get("minimum_relative_gain") != 0.05
            or record.get("protected_test_opened") is not False):
        raise ValueError("Wrong scoring definition or unconfirmed protection status")

    def weighted(key):
        scores = record.get(key)
        if (not isinstance(scores, list) or len(scores) != 3 or
                any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in scores)):
            raise ValueError("Expected three positive finite horizon scores per arm")
        return math.fsum(x * w for x, w in zip(scores, record["weights"]))

    gain = 1 - weighted("coupled_horizon_crps") / weighted("neural_history_horizon_crps")
    saved = record.get("coupled_relative_improvement_over_neural_history")
    if type(saved) not in (int, float) or not math.isfinite(gain) or not math.isclose(
            gain, saved, abs_tol=1e-10, rel_tol=0):
        raise ValueError("The weighted scores disagree with the saved comparison")
    return {"relative_gain": gain, "meets_gain_threshold": gain >= 0.05 - 1e-12}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Approved, matched validation summary JSON")
    args = parser.parse_args()
    if args.summary is not None:
        print(json.dumps(check_gain(json.loads(args.summary.read_text(encoding="utf-8-sig")))))
        return
    with TemporaryDirectory() as directory:
        def load(name, data):
            path = Path(directory) / name
            np.savez(path, **data)
            return checked_arrays(path)

        left, right = generated_pair()
        reference = load("reference.npz", left)
        aligned = matched_arrays(reference, load("other.npz", right))
        first, second = map(score_arrays, (reference, aligned))
        # Normal CRPS at its own mean equals scale * (sqrt(2)-1) / sqrt(pi).
        expected = (np.sqrt(2) - 1) / np.sqrt(np.pi) * np.array([1.5, 2., 2.5])
        np.testing.assert_allclose(first["horizon_crps"], expected)
        np.testing.assert_allclose(first["neural_crps"], expected @ [0.2, 0.3, 0.5])
        right["forecast_origin_sec"][0] += 1
        try:
            matched_arrays(reference, load("wrong_window.npz", right))
        except ValueError as exc:
            if "different windows" not in str(exc):
                raise
        else:
            raise RuntimeError("A mismatched forecast window was accepted")
    print(f'Generated example only. Weighted CRPS {first["neural_crps"]:.6f} and '
          f'{second["neural_crps"]:.6f}. Reordered windows aligned. Wrong window rejected.')


if __name__ == "__main__":
    main()
