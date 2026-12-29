"""Contract tests using generated losses only."""
import csv
from pathlib import Path
import tempfile
import unittest

from virtual_disembodiment.development_summary import METRICS, summarize


SEEDS = ("a", "b", "c", "d", "e")


def records(kind):
    # Deliberate imbalances distinguish the order of averaging and division.
    for i in range(16):
        for j, seed in enumerate(SEEDS):
            row = dict(person=f"demo-{i}", seed=seed, windows=87 if i == 0 else 90, subset="matched")
            if kind == "readout":
                base = 1 if i < 8 else 2
                for reader, loss in (("fixed", base * (j + 1)), ("refit", 2)):
                    yield dict(row, target="current_eeg", condition="directed", readout=reader, loss=loss)
            else:
                for metric, factor in zip(METRICS, (1, 0.01)):
                    for arm, value in (("no_edit", 1), ("matched_random", 4), ("targeted", 2)):
                        yield dict(row, condition=arm, metric=metric, loss=value * factor)


class SummaryTests(unittest.TestCase):
    def run_summary(self, rows, kind="readout", **options):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generated.csv"
            with path.open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            return summarize(path, kind, SEEDS, 12, **options)

    def test_readout_report_sequence(self):
        import numpy as np
        rows = list(records("readout"))
        result = self.run_summary(rows, replay_readout=True)
        self.assertEqual(result, self.run_summary(rows[::-1], replay_readout=True))
        rng = np.random.default_rng(12)
        for _ in range(18 + 15):
            rng.integers(16, size=(10_000, 16))
        people = sorted({row["person"] for row in rows})
        changes = np.array([100 * (1 - 2 / (3 if int(p[5:]) < 8 else 6)) for p in people])
        sample = changes[rng.integers(16, size=(10_000, 16))].mean(axis=1)
        estimate = result["estimates"]["recovery_percent"]
        np.testing.assert_allclose([estimate["ci95_low"], estimate["ci95_high"]],
                                   np.quantile(sample, [.025, .975]))
        with self.assertRaises(ValueError):
            self.run_summary(list(records("state")), "state", replay_readout=True)

    def test_order_of_aggregation(self):
        rows = list(records("readout"))
        result = self.run_summary(rows)
        self.assertEqual(result, self.run_summary(rows[::-1]))
        self.assertEqual(result["draws"], 10000)
        self.assertAlmostEqual(result["estimates"]["recovery_percent"]["mean"], 50.0)
        self.assertNotIn("demo-", str(result))

    def test_arms_remain_distinct(self):
        result = self.run_summary(list(records("state")), "state")
        self.assertEqual(result["draws"], 20000)
        for metric, factor in zip(METRICS, (1, 0.01)):
            for control, expected in (("no_edit", factor), ("matched_random", -2 * factor)):
                for value in result["estimates"][f"{metric}:targeted-{control}"].values():
                    self.assertAlmostEqual(value, expected)

    def test_integrity(self):
        rows = list(records("readout"))
        for bad in (rows + rows[:1], rows[1:], rows[10:]):
            with self.assertRaises(ValueError):
                self.run_summary(bad)
        for changes in (dict(seed="unknown"), dict(windows=88), dict(loss="nan"), dict(subset="other"),
                        dict(condition="intact"), dict(person=" "), dict(readout="other")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_summary([dict(rows[0], **changes), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "positive"):
            self.run_summary([dict(r, loss=0) if r["readout"] == "fixed" else r for r in rows])
        state = list(records("state"))
        state[0]["condition"] = "targeted"
        with self.assertRaises(ValueError):
            self.run_summary(state, "state")
