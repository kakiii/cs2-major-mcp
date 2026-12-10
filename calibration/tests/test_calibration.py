import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mwparserfromhell import parse

from backtest import evaluate, load, probability
from build_dataset import series_result, team_key

CALIBRATION_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = CALIBRATION_DIR / "data"
SRC_DIR = CALIBRATION_DIR / "src"


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load(DATA_DIR / "swiss.csv")
        cls.report = evaluate(cls.rows)

    def test_pinned_match_counts(self):
        self.assertEqual(self.report["matches"], 363)
        self.assertEqual(self.report["format_counts"], {1: 200, 3: 163})
        self.assertEqual(len({(r.event, r.stage) for r in self.rows}), 11)

    def test_austin_rounds_against_existing_fixture(self):
        fixture = json.loads(
            (
                CALIBRATION_DIR.parent
                / "internal/major/testdata/austin-2025-stage-1.json"
            ).read_text()
        )
        expected = {
            (rd, team_key(r["winner"]), team_key(r["loser"]))
            for rd, matches in enumerate(fixture["rounds"], 1)
            for r in matches
        }
        actual = {
            (r.round, r.winner, r.b if r.outcome else r.a)
            for r in self.rows
            if r.event == "austin-2025" and r.stage == 1
        }
        self.assertEqual(actual, expected)

    def test_chronological_and_held_out(self):
        for fold in self.report["leave_one_major_out"]["folds"]:
            self.assertNotIn(fold["event"], fold["training"])
            self.assertLess(
                fold["models"]["shared"]["log_loss"],
                fold["models"]["current"]["log_loss"],
            )
        folds = self.report["forward"]["folds"]
        self.assertEqual(folds[0]["training"], ["shanghai-2024"])
        self.assertEqual(
            folds[-1]["training"], ["shanghai-2024", "austin-2025", "budapest-2025"]
        )
        self.assertEqual(self.report["fit_all"]["shared"], {1: 0.26, 3: 0.26})

    def test_probability_math(self):
        self.assertAlmostEqual(probability(400, 1), 10 / 11)
        self.assertAlmostEqual(probability(400, 3), 1300 / 1331)
        self.assertAlmostEqual(probability(400, 3, 0), 0.5)
        self.assertAlmostEqual(
            probability(400, 3, 0.26) + probability(-400, 3, 0.26), 1
        )


class TestInput(unittest.TestCase):
    def test_backtest_imports_without_wiki_parser(self):
        subprocess.run(
            [sys.executable, "-E", "-S", "-c", "import backtest"],
            cwd=SRC_DIR,
            check=True,
        )

    def test_csv_rejects_winner_outside_pair(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "swiss.csv"
            path.write_text(
                "event,stage,round,best_of,team_a,team_b,winner,vrs_a,vrs_b\n"
                "austin-2025,1,1,1,alpha,beta,typo,1000,900\n"
            )
            with self.assertRaisesRegex(ValueError, r"swiss\.csv:2: winner 'typo'"):
                load(path)

    def test_series_uses_only_scores_inside_map_templates(self):
        (match,) = parse("""{{Match
|opponent1={{TeamOpponent|furia}}
|opponent2={{TeamOpponent|gamerlegion}}
|map1={{Map|map=Vertigo|t1t=6|t1ct=6|t2t=6|t2ct=6|o1t1t=4|o1t2t=1}}
<!-- |t1t=6| example; outside the Map template -->
|map2={{Map|map=Dust II|t1t=8|t1ct=5|t2t=4|t2ct=4}}
|map3={{Map|map=Mirage|finished=skip}}
}}""").filter_templates(recursive=False)
        self.assertEqual(series_result(match), (3, "furia", "gamerlegion", "furia"))

    def test_series_rejects_malformed_overtime_score(self):
        (match,) = parse("""{{Match
|opponent1={{TeamOpponent|furia}}
|opponent2={{TeamOpponent|gamerlegion}}
|map1={{Map|map=Vertigo|t1t=6|t1ct=6|t2t=6|t2ct=6|o1t1t=invalid|o1t2t=1}}
}}""").filter_templates(recursive=False)
        with self.assertRaisesRegex(ValueError, "Invalid map score:.*o1t1t='invalid'"):
            series_result(match)
