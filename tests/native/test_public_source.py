from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

from examples.plot_contrasts import TABLE, contrasts, render
from examples.check_forecast import check_gain


class SourceTableTests(unittest.TestCase):
    def test_horizon_weighting_and_scope(self):
        record = dict(horizons_s=[1, 5, 15], weights=[0.2, 0.3, 0.5], minimum_relative_gain=0.05,
                      protected_test_opened=False, coupled_horizon_crps=[1, 2, 3],
                      neural_history_horizon_crps=[2, 2, 2],
                      coupled_relative_improvement_over_neural_history=-0.15)
        self.assertFalse(check_gain(record)["meets_gain_threshold"])
        for change in (dict(weights=[0.5, 0.3, 0.2]), dict(protected_test_opened=True),
                       dict(neural_history_horizon_crps=[0, 0, 0]), dict(horizons_s=[15, 5, 1]),
                       dict(coupled_relative_improvement_over_neural_history=0)):
            with self.assertRaises(ValueError):
                check_gain({**record, **change})

    def test_public_table_reproduces_preview(self):
        svg = render()
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (TABLE.parents[1] / "docs" / "contrast-check.svg").read_text(encoding="utf-8"))
        rows = contrasts(TABLE)
        low, point, high = rows["1s_eeg_crps", "matched_random"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertEqual(round(point, 8), 0.00000349)
        self.assertEqual(round(rows["current_eeg_standardized_mae", "matched_random"][1], 5), 0.07635)

    def test_duplicate_incomplete_and_changed_scope_are_rejected(self):
        lines = TABLE.read_text(encoding="utf-8").splitlines()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.csv"
            for invalid in (lines[0:-1], lines + lines[-1:], [line.replace("1437", "1438") for line in lines]):
                path.write_text("\n".join(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    render(path)
