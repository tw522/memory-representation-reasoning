"""Public aggregate consistency checks. No inference or private answers."""
import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from memory_generation import fingerprint
from prepare_dataset import OUTPUT_PATH, verified_dataset
from secondary_f1 import holm, sign_tests
import numpy as np

TABLES = ROOT / 'evaluation/final-report-v1'
CONFIG = json.loads((ROOT / 'config/formal-v1.json').read_text())


def rows(name):
    with (TABLES / (name + '.csv')).open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


class PublicResults(unittest.TestCase):
    def test_paired_design(self):
        self.assertEqual(sum(CONFIG['by_category'].values()), 1428)
        self.assertEqual(CONFIG['questions'] * len(CONFIG['representations']), 4284)
        for scope, size in [('full', 1428), ('sensitivity', 755)]:
            for memory in CONFIG['representations']:
                cells = [r for r in rows('cells') if r['scope'] == scope and r['memory'] == memory]
                self.assertEqual({r['category'] for r in cells}, set(CONFIG['by_category']))
                self.assertEqual(sum(int(r['n']) for r in cells), size)
                pooled = sum(float(r['pooled']) * int(r['n']) for r in cells) / size
                total, = [r for r in rows('summary') if r['memory'] == memory
                          and r['category'] == 'All' and int(r['n']) == size]
                self.assertAlmostEqual(pooled, float(total['f1']))
                self.assertEqual(sum(int(r['valid']) for r in cells), int(total['valid_ids']))

    def test_adjustment_and_clusters(self):
        for table in ['paired', 'interaction']:
            for scope in ['full', 'sensitivity']:
                contrasts = [r for r in rows(table) if r['scope'] == scope]
                self.assertEqual(len(contrasts), 9)
                np.testing.assert_allclose(holm([float(r['equal_cluster_p']) for r in contrasts]),
                                           [float(r['holm']) for r in contrasts])
        self.assertEqual(sign_tests(np.ones((5, 1)))[1], 2 / 32)

    @unittest.skipUnless(OUTPUT_PATH.exists(), 'optional LoCoMo data not prepared')
    def test_frozen_selection_from_original(self):
        excluded = {tuple(p) for group in CONFIG['exclusions'].values() for p in group}
        self.assertEqual(len(excluded), 16)
        pairs = [(s['sample_id'], i) for s in verified_dataset() for i, q in enumerate(s['qa'])
                 if str(q['category']) in CONFIG['categories'] and (s['sample_id'], i) not in excluded]
        self.assertEqual(len(pairs), CONFIG['questions'])
        self.assertEqual(fingerprint(pairs), CONFIG['selection_sha256'])
