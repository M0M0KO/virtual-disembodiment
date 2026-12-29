import json
from pathlib import Path
import unittest

from virtual_disembodiment.bounded_search import plan


class BoundedSearch(unittest.TestCase):
    def test_plan_and_selection(self):
        cfg = json.loads((Path(__file__).parents[1] / "configs/retrospective.json").read_text())
        trials = list(plan(cfg))
        self.assertEqual(len(trials), 216)
        scores = {}
        for row in trials:
            seeds = scores.setdefault(row["id"], {}).setdefault(row["candidate"], {})
            seeds[str(row["spec"]["seed"])] = {"selection_scores": {"neural_crps": 0.5}}
        self.assertEqual(len(scores), 12)
        self.assertTrue(all(len(group) == 6 for group in scores.values()))
        final = list(plan(cfg, scores))
        self.assertEqual(len(final), 24)
        self.assertFalse({t["spec"]["seed"] for t in final} & set(cfg["screening_seeds"]))
        self.assertTrue(all(t["candidate"] == min(scores[t["id"]]) for t in final))
        seeds.popitem()
        with self.assertRaises(ValueError):
            list(plan(cfg, scores))
