import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.data.prepare_data import DataPrepare


class TestTimeBasedSplit(unittest.TestCase):
    def setUp(self):
        self.dp = DataPrepare(train_seasons=["2425", "2526"], predict_season="2627")

    def test_last_season_goes_to_test(self):
        self.dp.train_data = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2024-08-01", "2025-01-01", "2025-08-01", "2026-01-01"]
                ),
                "season": ["2425", "2425", "2526", "2526"],
                "home_team": ["A", "B", "A", "B"],
                "away_team": ["B", "A", "B", "A"],
                "result": [0, 1, 2, 0],
            }
        )

        train_raw, test_raw = self.dp.time_based_split()

        self.assertEqual(sorted(train_raw["season"].unique()), ["2425"])
        self.assertEqual(sorted(test_raw["season"].unique()), ["2526"])
        self.assertLess(
            train_raw["date"].max(), test_raw["date"].min()
        )


class TestFitAndTransform(unittest.TestCase):
    def setUp(self):
        self.dp = DataPrepare(train_seasons=["2425", "2526"], predict_season="2627")

    def _row(self, date, season, home, away, result):
        row = {
            "date": pd.Timestamp(date),
            "season": season,
            "home_team": home,
            "away_team": away,
            "result": result,
        }
        for column in self.dp.numerical_cols:
            row[column] = 1.0
        return row

    def test_encoder_and_scaler_fit_on_train_only(self):
        self.dp.train_data = pd.DataFrame(
            [
                self._row("2024-08-01", "2425", "A", "B", 0),
                self._row("2024-08-08", "2425", "B", "A", 1),
                self._row("2025-08-01", "2526", "A", "C", 2),
                self._row("2025-08-08", "2526", "C", "A", 0),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self.dp.train_data_dir = tmp_path
            self.dp.encoder_path = tmp_path / "encoder.pkl"
            self.dp.scaler_path = tmp_path / "scaler.pkl"

            train_raw, test_raw = self.dp.time_based_split()
            X_train, X_test, y_train, y_test = self.dp.fit_and_transform(
                train_raw, test_raw
            )

            self.assertEqual(X_train.isna().sum().sum(), 0)
            self.assertEqual(X_test.isna().sum().sum(), 0)
            self.assertEqual(len(X_train), 2)
            self.assertEqual(len(X_test), 2)

            encoder = joblib.load(self.dp.encoder_path)
            # C есть только в test — encoder не должен знать эту категорию.
            self.assertNotIn("C", list(encoder.categories_[0]))
            self.assertNotIn("C", list(encoder.categories_[1]))

            numerical_cols = [
                c for c in self.dp.numerical_cols if c in X_train.columns
            ]
            self.assertLess(
                float(X_train[numerical_cols].mean().abs().max()), 1e-9
            )


class TestTeamStats(unittest.TestCase):
    def setUp(self):
        self.dp = DataPrepare(train_seasons=["2425"], predict_season="2627")

    def test_form_and_ratings(self):
        self.dp.match_results = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2024-01-01"),
                    "season": "2425",
                    "home_team": "A",
                    "away_team": "B",
                    "score": "2\u20131",
                },
                {
                    "date": pd.Timestamp("2024-01-08"),
                    "season": "2425",
                    "home_team": "A",
                    "away_team": "C",
                    "score": "1\u20131",
                },
                {
                    "date": pd.Timestamp("2024-01-15"),
                    "season": "2425",
                    "home_team": "A",
                    "away_team": "B",
                    "score": "0\u20133",
                },
            ]
        )
        self.dp.team_stats = pd.DataFrame(
            [
                {
                    "season": "2425",
                    "team": "A",
                    "Poss_": 55.0,
                    "Per 90 Minutes_G+A": 1.5,
                    "Performance_G+A": 40.0,
                }
            ]
        )
        self.dp.team_ratings = pd.DataFrame(
            [
                {
                    "season": "2425",
                    "team": "A",
                    "attack": "80",
                    "midfield": "75",
                    "defence": "70",
                    "overall": "78",
                }
            ]
        )
        self.dp._team_stats_cache = {}
        self.dp._index_data()
        self.dp._matches_by_team = None

        stats = self.dp.calculate_team_stats(
            "A", pd.Timestamp("2024-01-20"), "2425"
        )

        self.assertEqual(stats["goals_last_5"], 3)
        self.assertEqual(stats["conceded_goals_last_5"], 5)
        self.assertEqual(stats["wins_last_5"], 1)
        self.assertEqual(stats["draws_last_5"], 1)
        self.assertEqual(stats["losses_last_5"], 1)
        self.assertEqual(stats["attack_rating"], 80.0)
        self.assertEqual(stats["overall_rating"], 78.0)
        self.assertEqual(stats["days_since_last_match"], 5)


if __name__ == "__main__":
    unittest.main()
