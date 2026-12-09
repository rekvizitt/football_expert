import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ConfigManager
from src.data.utils import save_data, load_data
from src.logger import logger


class DataPrepare:
    """Подготовка признаков для обучения и инференса.

    Признаки считаются относительно сезона матча: статистика команды и
    рейтинги SoFIFA берутся из того же сезона, что и сам матч. Форма
    (последние 5 матчей) считается по всем завершённым матчам до даты.
    """

    def __init__(self, train_seasons=None, predict_season=None, train_leagues=None):
        config_manager = ConfigManager()

        self.train_seasons = [
            str(season) for season in (train_seasons or config_manager.train_seasons)
        ]
        self.predict_season = str(predict_season or config_manager.predict_season)
        self.train_leagues = list(train_leagues or config_manager.leagues)

        self.train_data_dir = config_manager.train_data_dir
        self.processed_data_dir = config_manager.processed_dir

        self.team_ratings_path = Path(self.processed_data_dir) / "team_ratings.json"
        self.team_stats_path = Path(self.processed_data_dir) / "team_stats.json"
        self.match_results_path = Path(self.processed_data_dir) / "match_results.json"

        self.encoder_path = Path(self.train_data_dir) / "onehot_encoder.pkl"
        self.scaler_path = Path(self.train_data_dir) / "standard_scaler.pkl"

        self.save_data = save_data
        self.load_data = load_data

        self.team_ratings = self.load_data(self.team_ratings_path)
        self.team_stats = self.load_data(self.team_stats_path)
        self.match_results = self.load_data(self.match_results_path)

        self._team_stats_cache = {}
        self._stats_by_season_team = {}
        self._ratings_by_season_team = {}
        self._matches_by_team = None
        self._encoder = None
        self._scaler = None
        self._index_data()

        self.categorical_cols = config_manager.categorical_cols
        self.numerical_cols = config_manager.numerical_cols
        self.leaky_cols = list(getattr(config_manager, "leaky_cols", []))

    # ------------------------------------------------------------------ #
    # Индексация
    # ------------------------------------------------------------------ #
    def _index_data(self):
        if not self.match_results.empty:
            self.match_results["date"] = pd.to_datetime(
                self.match_results["date"], errors="coerce"
            )

        if not self.team_stats.empty and "team" in self.team_stats.columns:
            for _, row in self.team_stats.iterrows():
                key = (str(row.get("season")), row.get("team"))
                self._stats_by_season_team.setdefault(key, row)

        if not self.team_ratings.empty and "team" in self.team_ratings.columns:
            for _, row in self.team_ratings.iterrows():
                key = (str(row.get("season")), row.get("team"))
                self._ratings_by_season_team.setdefault(key, row)

        self._matches_by_team = None

    def _get_team_matches(self, team_name):
        if self._matches_by_team is None:
            self._matches_by_team = {}
            if not self.match_results.empty:
                for team in set(self.match_results["home_team"]).union(
                    set(self.match_results["away_team"])
                ):
                    team_matches = self.match_results[
                        (self.match_results["home_team"] == team)
                        | (self.match_results["away_team"] == team)
                    ]
                    self._matches_by_team[team] = (
                        team_matches.dropna(subset=["date"]).sort_values("date")
                    )
        return self._matches_by_team.get(team_name, pd.DataFrame())

    # ------------------------------------------------------------------ #
    # Признаки одной команды
    # ------------------------------------------------------------------ #
    def calculate_team_stats(self, team_name, date, season):
        date = pd.to_datetime(date, errors="coerce")
        cache_key = (team_name, date, str(season))
        if cache_key in self._team_stats_cache:
            return self._team_stats_cache[cache_key]

        team_matches = self._get_team_matches(team_name)
        if team_matches.empty:
            logger.warning("No matches for team %s", team_name)
            self._team_stats_cache[cache_key] = {}
            return {}

        previous_matches = team_matches[team_matches["date"] < date]

        def summarize(matches_slice):
            goals = conceded = wins = draws = losses = 0
            for _, row in matches_slice.iterrows():
                if pd.isna(row.get("score")):
                    continue
                score_parts = str(row["score"]).split("\u2013")
                if len(score_parts) != 2:
                    continue
                try:
                    home_score, away_score = int(score_parts[0]), int(score_parts[1])
                except ValueError:
                    continue

                if row["home_team"] == team_name:
                    goals += home_score
                    conceded += away_score
                    if home_score > away_score:
                        wins += 1
                    elif home_score == away_score:
                        draws += 1
                    else:
                        losses += 1
                else:
                    goals += away_score
                    conceded += home_score
                    if away_score > home_score:
                        wins += 1
                    elif away_score == home_score:
                        draws += 1
                    else:
                        losses += 1

            return {
                "goals": goals,
                "conceded": conceded,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "points": wins * 3 + draws,
            }

        last_5 = summarize(previous_matches.tail(5))
        last_10 = summarize(previous_matches.tail(10))

        season_key = (str(season), team_name)
        stats_row = self._stats_by_season_team.get(season_key)
        ratings_row = self._ratings_by_season_team.get(season_key)

        def value(row, column, default=0.0):
            if row is None:
                return default
            raw = row.get(column, default)
            if pd.isna(raw):
                return default
            try:
                return float(raw)
            except (TypeError, ValueError):
                return default

        result = {
            # Форма: только матчи до прогнозируемого (без утечки).
            "goals_last_5": last_5["goals"],
            "conceded_goals_last_5": last_5["conceded"],
            "wins_last_5": last_5["wins"],
            "draws_last_5": last_5["draws"],
            "losses_last_5": last_5["losses"],
            "points_last_5": last_5["points"],
            "goals_last_10": last_10["goals"],
            "conceded_goals_last_10": last_10["conceded"],
            "points_last_10": last_10["points"],
            "goal_diff_last_10": last_10["goals"] - last_10["conceded"],
            "matches_played": min(len(previous_matches), 10),
            # Сезонные итоги — только для базы/UI, в признаки не входят.
            "possession": value(stats_row, "Poss_", 0.0),
            "ga_per_90": value(stats_row, "Per 90 Minutes_G+A", 0.0),
            "performance_ga": value(stats_row, "Performance_G+A", 0.0),
            # Рейтинги состава — предсезонная оценка, утечки нет.
            "attack_rating": value(ratings_row, "attack", 0.0),
            "midfield_rating": value(ratings_row, "midfield", 0.0),
            "defence_rating": value(ratings_row, "defence", 0.0),
            "overall_rating": value(ratings_row, "overall", 0.0),
            "days_since_last_match": self.days_since_last_match(date, team_matches),
        }

        self._team_stats_cache[cache_key] = result
        return result

    @staticmethod
    def days_since_last_match(current_date, matches):
        if matches.empty:
            return None
        previous = matches[matches["date"] < current_date]
        if previous.empty:
            return None
        return (current_date - previous["date"].max()).days

    # ------------------------------------------------------------------ #
    # Обучение
    # ------------------------------------------------------------------ #
    def get_train_data(self):
        if self.match_results.empty:
            self.train_data = pd.DataFrame()
            logger.error("No match results to build training data from")
            return

        matches = self.match_results.dropna(subset=["score"]).copy()
        matches = matches[matches["season"].astype(str).isin(self.train_seasons)]
        matches = matches.sort_values("date")

        rows = []
        for _, match in matches.iterrows():
            date = match["date"]
            season = str(match["season"])
            home_team = match["home_team"]
            away_team = match["away_team"]

            score_parts = str(match["score"]).split("\u2013")
            if len(score_parts) != 2:
                continue
            try:
                home_score, away_score = int(score_parts[0]), int(score_parts[1])
            except ValueError:
                continue

            if home_score > away_score:
                result = 0
            elif home_score == away_score:
                result = 1
            else:
                result = 2

            home_stats = self.calculate_team_stats(home_team, date, season)
            away_stats = self.calculate_team_stats(away_team, date, season)
            if not home_stats or not away_stats:
                continue

            row = {
                "date": date,
                "season": season,
                "home_team": home_team,
                "away_team": away_team,
                "result": result,
            }
            row.update({f"home_{key}": val for key, val in home_stats.items()})
            row.update({f"away_{key}": val for key, val in away_stats.items()})
            rows.append(row)

        self.train_data = pd.DataFrame(rows)
        logger.debug("Train data prepared with %s records", len(self.train_data))

    def clean_data(self):
        if self.train_data.empty:
            return
        # reset_index обязателен: иначе после dropna остаются «дырки» в
        # индексе, и последующий concat с one-hot выравнивается по ним,
        # добавляя NaN.
        self.train_data = (
            self.train_data.dropna().fillna(0).reset_index(drop=True)
        )

    def time_based_split(self):
        """Делит данные по времени: последний train-сезон идёт в test.

        Так мы имитируем реальный сценарий: обучаемся на прошлых сезонах
        и проверяем на следующем завершённом.
        """
        test_season = self.train_seasons[-1]
        seasons = self.train_data["season"].astype(str)
        test_mask = seasons == test_season

        if test_mask.all() or not test_mask.any():
            # Запасной вариант: хронологический split 80/20.
            dates = pd.to_datetime(self.train_data["date"])
            cutoff = dates.quantile(0.8)
            test_mask = dates > cutoff
            logger.info(
                "Season split not possible; using chronological split at %s",
                cutoff,
            )

        train_raw = self.train_data[~test_mask].reset_index(drop=True)
        test_raw = self.train_data[test_mask].reset_index(drop=True)
        logger.info(
            "Time split: train=%s rows, test=%s rows (test season %s)",
            len(train_raw),
            len(test_raw),
            test_season,
        )
        return train_raw, test_raw

    def fit_and_transform(self, train_raw, test_raw):
        """Обучает encoder/scaler только на train и преобразует оба набора."""
        drop_columns = ["date", "season", "result", *self.leaky_cols]
        X_train_raw = train_raw.drop(columns=drop_columns, errors="ignore")
        X_test_raw = test_raw.drop(columns=drop_columns, errors="ignore")
        y_train = train_raw["result"].reset_index(drop=True)
        y_test = test_raw["result"].reset_index(drop=True)

        # One-hot: fit только на train, незнакомые команды в test дают нули.
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(X_train_raw[self.categorical_cols])
        train_encoded = pd.DataFrame(
            encoder.transform(X_train_raw[self.categorical_cols]),
            columns=encoder.get_feature_names_out(self.categorical_cols),
            index=X_train_raw.index,
        )
        test_encoded = pd.DataFrame(
            encoder.transform(X_test_raw[self.categorical_cols]),
            columns=encoder.get_feature_names_out(self.categorical_cols),
            index=X_test_raw.index,
        )
        X_train = pd.concat(
            [X_train_raw.drop(columns=self.categorical_cols), train_encoded],
            axis=1,
        )
        X_test = pd.concat(
            [X_test_raw.drop(columns=self.categorical_cols), test_encoded],
            axis=1,
        )

        # StandardScaler: fit только на train.
        numerical_cols = [
            column for column in self.numerical_cols if column in X_train.columns
        ]
        scaler = StandardScaler()
        X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

        self.encoder_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(encoder, self.encoder_path)
        joblib.dump(scaler, self.scaler_path)

        self._save_split_info(train_raw, test_raw)
        self.save_train_data(X_train, X_test, y_train, y_test)
        return X_train, X_test, y_train, y_test

    def _save_split_info(self, train_raw, test_raw):
        import json

        split_info = {
            "train_seasons": sorted(
                train_raw["season"].astype(str).unique().tolist()
            ),
            "test_seasons": sorted(
                test_raw["season"].astype(str).unique().tolist()
            ),
            "train_date_min": str(train_raw["date"].min()),
            "train_date_max": str(train_raw["date"].max()),
            "test_date_min": str(test_raw["date"].min()),
            "test_date_max": str(test_raw["date"].max()),
            "train_rows": len(train_raw),
            "test_rows": len(test_raw),
        }
        path = Path(self.train_data_dir) / "split_info.json"
        path.write_text(json.dumps(split_info, indent=4, ensure_ascii=False))
        logger.info("Split info saved to %s: %s", path, split_info)

    def save_train_data(self, X_train, X_test, y_train, y_test):
        try:
            X_train.to_json(self.train_data_dir / "X_train.json", orient="records", indent=4)
            X_test.to_json(self.train_data_dir / "X_test.json", orient="records", indent=4)
            y_train.to_json(self.train_data_dir / "y_train.json", orient="records", indent=4)
            y_test.to_json(self.train_data_dir / "y_test.json", orient="records", indent=4)
            logger.debug("Train/test data saved")
        except Exception as e:
            logger.warning("Error saving train data: %s", e)

    def prepare_train_data(self):
        logger.info("Starting train data preparation")
        self.get_train_data()
        self.clean_data()
        if self.train_data.empty:
            logger.error("No training data to prepare")
            return
        train_raw, test_raw = self.time_based_split()
        self.fit_and_transform(train_raw, test_raw)
        logger.info("Train data preparation finished")

    # ------------------------------------------------------------------ #
    # Инференс
    # ------------------------------------------------------------------ #
    def fetch_match_data(self, home_team, away_team, date, season=None):
        date = pd.to_datetime(date, errors="coerce")
        if pd.isnull(date):
            logger.error("Invalid match date")
            return None

        season = str(season or self.predict_season)
        home_stats = self.calculate_team_stats(home_team, date, season)
        away_stats = self.calculate_team_stats(away_team, date, season)
        if not home_stats or not away_stats:
            logger.error("Could not compute stats for %s vs %s", home_team, away_team)
            return None

        match_data = {"home_team": home_team, "away_team": away_team}
        match_data.update({f"home_{key}": val for key, val in home_stats.items()})
        match_data.update({f"away_{key}": val for key, val in away_stats.items()})
        # Для инференса None (например, у команды ещё не было матчей)
        # заменяем на 0, иначе scaler не сможет преобразовать значение.
        match_data = {
            key: (0 if value is None else value)
            for key, value in match_data.items()
        }

        match_data_df = pd.DataFrame([match_data])
        encoded_match_data_df = self.encode_match_data(match_data_df)
        if encoded_match_data_df is None:
            return None
        return match_data_df, encoded_match_data_df

    def encode_match_data(self, match_data_df):
        if self._encoder is None or self._scaler is None:
            try:
                self._encoder = joblib.load(self.encoder_path)
                self._scaler = joblib.load(self.scaler_path)
            except Exception as e:
                logger.warning("Error loading encoder/scaler: %s", e)
                return None

        encoder = self._encoder
        scaler = self._scaler

        match_data_df = match_data_df.drop(
            columns=[col for col in self.leaky_cols if col in match_data_df.columns],
            errors="ignore",
        )

        categorical_cols = [
            col for col in match_data_df.columns if col in self.categorical_cols
        ]
        encoded_data = pd.DataFrame(
            encoder.transform(match_data_df[categorical_cols]),
            columns=encoder.get_feature_names_out(self.categorical_cols),
        )
        encoded_match_data_df = pd.concat(
            [match_data_df.drop(categorical_cols, axis=1), encoded_data], axis=1
        )

        numerical_cols = [
            col for col in self.numerical_cols if col in match_data_df.columns
        ]
        encoded_match_data_df[numerical_cols] = scaler.transform(
            match_data_df[numerical_cols]
        )
        return encoded_match_data_df


if __name__ == "__main__":
    dp = DataPrepare()
    dp.prepare_train_data()

    home_team = "Manchester United"
    away_team = "Liverpool"
    date = datetime(2025, 3, 1)
    match_data, encoded_match_data = dp.fetch_match_data(home_team, away_team, date)
    logger.debug("Fetched match data: %s", match_data)
