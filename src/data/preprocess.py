from pathlib import Path

import pandas as pd
from fuzzywuzzy import process

from src.config import ConfigManager
from src.data.utils import save_data, load_data
from src.logger import logger


class DataPreprocess:
    """Приведение сырых данных FBref/SoFIFA к единому виду.

    Конструктор только настраивает пути. Вся работа выполняется в ``run()``,
    поэтому импорт модуля не пишет файлы и не падает на пустых данных.
    """

    # Явные соответствия для случаев, где нечёткое сопоставление
    # FBref → SoFIFA может промахнуться.
    TEAM_ALIASES = {
        "Wolves": "Wolverhampton Wanderers",
        "Bayern Munich": "FC Bayern München",
        "Bochum": "VfL Bochum 1848",
        "Heidenheim": "1. FC Heidenheim 1846",
        "Mainz": "1. FSV Mainz 05",
        "Brest": "Stade Brestois 29",
        "Lyon": "Olympique Lyonnais",
        "Rennes": "Stade Rennais",
        "Celta Vigo": "RC Celta",
        "Ath Bilbao": "Athletic Club",
        "Manchester Utd": "Manchester United",
        "Newcastle Utd": "Newcastle United",
        "Nott'ham Forest": "Nottingham Forest",
        "Tottenham": "Tottenham Hotspur",
        "West Ham": "West Ham United",
        "Brighton": "Brighton & Hove Albion",
        "Bournemouth": "AFC Bournemouth",
        "Arsenal": "Arsenal FC",
        "Chelsea": "Chelsea FC",
        "Everton": "Everton FC",
        "Fulham": "Fulham FC",
        "Liverpool": "Liverpool FC",
        "Southampton": "Southampton FC",
        "Milan": "AC Milan",
    }

    def __init__(self, predict_season=None):
        config_manager = ConfigManager()

        self.raw_data_dir = config_manager.raw_data_dir
        self.processed_data_dir = config_manager.processed_dir
        self.predict_season = predict_season or config_manager.predict_season
        self.extra_leagues = list(config_manager.extra_leagues)

        self.raw_match_results_path = Path(self.raw_data_dir) / "match_results.json"
        self.raw_team_stats_path = Path(self.raw_data_dir) / "team_stats.json"
        self.raw_team_ratings_path = Path(self.raw_data_dir) / "team_ratings.json"

        self.processed_match_results_path = (
            Path(self.processed_data_dir) / "match_results.json"
        )
        self.processed_team_stats_path = (
            Path(self.processed_data_dir) / "team_stats.json"
        )
        self.processed_team_ratings_path = (
            Path(self.processed_data_dir) / "team_ratings.json"
        )
        self.upcoming_matches_path = (
            Path(self.processed_data_dir) / "upcoming_matches.json"
        )

        self.save_data = save_data
        self.load_data = load_data

        self.team_ratings = pd.DataFrame()
        self.team_stats = pd.DataFrame()
        self.match_results = pd.DataFrame()
        self.team_names_list = []
        self._name_cache = {}

    def run(self):
        logger.info("Starting to preprocess data")
        self.team_ratings = self.load_data(self.raw_team_ratings_path)
        self.team_stats = self.load_data(self.raw_team_stats_path)
        self.match_results = self.load_data(self.raw_match_results_path)

        if self.team_ratings.empty:
            logger.warning("Team ratings are empty; run DataWrapper.fetch_all() first")
        if self.team_stats.empty:
            logger.warning("Team stats are empty; run DataWrapper.fetch_all() first")
        if self.match_results.empty:
            logger.warning("Match results are empty; run DataWrapper.fetch_all() first")

        self.team_names_list = sorted(
            self.team_ratings.get("team", pd.Series(dtype=str))
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        logger.debug("Canonical team names: %s", len(self.team_names_list))

        self._map_team_names()
        self.create_upcoming_matches()

        self.save_data(self.team_ratings, self.processed_team_ratings_path)
        self.save_data(self.team_stats, self.processed_team_stats_path)
        self.save_data(self.match_results, self.processed_match_results_path)
        logger.debug("Preprocessed data saved")

    # ------------------------------------------------------------------ #
    # Имена команд
    # ------------------------------------------------------------------ #
    def _map_name(self, name):
        if pd.isna(name):
            return None
        name = str(name)
        if name in self._name_cache:
            return self._name_cache[name]
        if not self.team_names_list:
            self._name_cache[name] = name
            return name

        # Явный alias, если он есть в канонических именах.
        alias = self.TEAM_ALIASES.get(name)
        if alias and alias in self.team_names_list:
            self._name_cache[name] = alias
            return alias

        # Точное совпадение без учёта регистра.
        lower_to_canonical = {n.lower(): n for n in self.team_names_list}
        if name.lower() in lower_to_canonical:
            result = lower_to_canonical[name.lower()]
            self._name_cache[name] = result
            return result

        # Вхождение подстроки.
        for canonical in self.team_names_list:
            if canonical.lower() in name.lower() or name.lower() in canonical.lower():
                self._name_cache[name] = canonical
                return canonical

        # Нечёткое сопоставление.
        best_match, score = process.extractOne(name, self.team_names_list)
        result = best_match if score >= 70 else name
        self._name_cache[name] = result
        return result

    def _map_team_names(self):
        if not self.team_stats.empty and "team" in self.team_stats.columns:
            self.team_stats["team"] = self.team_stats["team"].map(self._map_name)
            self.team_stats = self.team_stats.drop(columns=["url_"], errors="ignore")

        if not self.match_results.empty:
            for column in ("home_team", "away_team"):
                if column in self.match_results.columns:
                    self.match_results[column] = self.match_results[column].map(
                        self._map_name
                    )

        logger.debug("Mapped team names to canonical SoFIFA names")

    # ------------------------------------------------------------------ #
    # Предстоящие матчи
    # ------------------------------------------------------------------ #
    def create_upcoming_matches(self):
        if self.match_results.empty:
            logger.warning("No match results to build upcoming matches from")
            self.save_data(pd.DataFrame(), self.upcoming_matches_path)
            return

        matches = self.match_results.copy()
        matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
        today = pd.Timestamp.now().normalize()

        mask = (
            (matches["season"].astype(str) == str(self.predict_season))
            & (matches["date"] >= today)
            & (matches["score"].isna())
        )
        columns = [
            column
            for column in ("date", "time", "home_team", "away_team", "league", "season")
            if column in matches.columns
        ]
        upcoming_matches = matches.loc[mask, columns].copy()
        upcoming_matches = upcoming_matches.sort_values("date")

        # Еврокубки: оставляем только матчи, где обе команды есть в наших
        # рейтингах (топ-5). Остальные клубы мы не знаем.
        if (
            not self.team_ratings.empty
            and "league" in upcoming_matches.columns
            and self.extra_leagues
        ):
            known_teams = set(self.team_ratings["team"].dropna())
            is_extra = upcoming_matches["league"].isin(self.extra_leagues)
            known_mask = (
                upcoming_matches["home_team"].isin(known_teams)
                & upcoming_matches["away_team"].isin(known_teams)
            )
            upcoming_matches = upcoming_matches[(~is_extra) | known_mask]
            logger.info(
                "European matches filtered to known teams: %s left",
                int((is_extra & known_mask).sum()),
            )

        self.save_data(upcoming_matches, self.upcoming_matches_path)
        logger.info(
            "Saved %s upcoming matches for season %s to %s",
            len(upcoming_matches),
            self.predict_season,
            self.upcoming_matches_path,
        )


if __name__ == "__main__":
    DataPreprocess().run()
