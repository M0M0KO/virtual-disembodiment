import json
import tempfile
import unittest
from pathlib import Path

from virtual_disembodiment.retrospective_protocol import create_intake


class IntakeBoundary(unittest.TestCase):
    def test_incomplete_or_untrusted_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'data/manifests/sources.json'
            path.parent.mkdir(parents=True)
            jobs = []
            for name in ('metadata', 'static', 'data'):
                rel = f'dose_i/18483292/{name}.zip'
                target = root / 'data/raw' / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
                jobs.append(dict(dataset='dose_i', relative_path=rel, bytes=0))
            for rows, error in [([], 'three'), (jobs + jobs, 'three'),
                                (jobs, 'checksum'), (jobs[:2] + [dict(jobs[2], relative_path='../x')], 'three')]:
                path.write_text(json.dumps({'jobs': rows}))
                with self.assertRaisesRegex(ValueError, error):
                    create_intake(root, {}, root / 'results')
            self.assertFalse((root / 'results').exists())
