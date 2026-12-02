import json
from pathlib import Path
import unittest

from backtest import evaluate, load, probability
from build_dataset import team_key

HERE = Path(__file__).parent


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load(HERE / 'swiss.csv')
        cls.report = evaluate(cls.rows)

    def test_pinned_match_counts(self):
        self.assertEqual(self.report['matches'], 363)
        self.assertEqual(self.report['format_counts'], {1: 200, 3: 163})
        self.assertEqual(len({(r.event, r.stage) for r in self.rows}), 11)

    def test_austin_rounds_against_existing_fixture(self):
        fixture = json.loads((HERE.parent / 'internal/major/testdata/austin-2025-stage-1.json').read_text())
        expected = {(rd, team_key(r['winner']), team_key(r['loser']))
                    for rd, matches in enumerate(fixture['rounds'], 1) for r in matches}
        actual = {(r.round, r.winner, r.b if r.outcome else r.a)
                  for r in self.rows if r.event == 'austin-2025' and r.stage == 1}
        self.assertEqual(actual, expected)

    def test_chronological_and_held_out(self):
        for fold in self.report['leave_one_major_out']['folds']:
            self.assertNotIn(fold['event'], fold['training'])
            self.assertLess(fold['models']['shared']['log_loss'], fold['models']['current']['log_loss'])
        folds = self.report['forward']['folds']
        self.assertEqual(folds[0]['training'], ['shanghai-2024'])
        self.assertEqual(folds[-1]['training'], ['shanghai-2024', 'austin-2025', 'budapest-2025'])
        self.assertEqual(self.report['fit_all']['shared'], {1: .26, 3: .26})

    def test_probability_math(self):
        self.assertAlmostEqual(probability(400, 1), 10 / 11)
        self.assertAlmostEqual(probability(400, 3), 1300 / 1331)
        self.assertAlmostEqual(probability(400, 3, 0), .5)
        self.assertAlmostEqual(probability(400, 3, .26) + probability(-400, 3, .26), 1)
