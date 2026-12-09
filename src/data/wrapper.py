import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

import soccerdata as sd

from src.config import ConfigManager
from src.data import league_config  # noqa: F401  (регистрирует еврокубки)
from src.data.sofifa_reader import SoFIFAReader
from src.logger import logger


class DataWrapper:
    """Загрузка сырых данных FBref и SoFIFA.

    Конструктор больше не ходит в сеть: данные скачиваются явным вызовом
    ``fetch_all()``. Это позволяет импортировать проект и запускать скрипты
    без обязательного сетевого запроса.
    """

    def __init__(
        self,
        leagues=None,
        train_seasons=None,
        predict_season=None,
        extra_leagues=None,
        fetch=False,
    ):
        config_manager = ConfigManager()

        self.leagues = list(leagues or config_manager.leagues)
        self.extra_leagues = list(
            extra_leagues or config_manager.extra_leagues
        )
        self.train_seasons = list(train_seasons or config_manager.train_seasons)
        self.predict_season = predict_season or config_manager.predict_season
        # Уникальные сезоны: сначала тренировочные, затем текущий.
        self.seasons = list(
            dict.fromkeys([*self.train_seasons, self.predict_season])
        )
        self.sofifa_editions = config_manager.sofifa_editions

        self.raw_data_dir = config_manager.raw_data_dir
        self.fbref_data_dir = config_manager.fbref_data_dir
        self.sofifa_data_dir = config_manager.sofifa_data_dir
        self.sofifa_profile_dir = config_manager.sofifa_profile_dir

        self.fbref = None
        self.fbref_europe = None
        self.sofifa = None

        logger.debug(
            "DataWrapper: leagues=%s, extra_leagues=%s, "
            "train_seasons=%s, predict_season=%s",
            self.leagues,
            self.extra_leagues,
            self.train_seasons,
            self.predict_season,
        )

        if fetch:
            self.fetch_all()

    # ------------------------------------------------------------------ #
    # Публичный API
    # ------------------------------------------------------------------ #
    def fetch_all(self):
        """Скачать все источники и обновить кэш."""
        logger.info("Fetching FBref schedule")
        self.fetch_match_results()
        logger.info("Fetching FBref team season stats")
        self.fetch_team_stats()
        logger.info("Fetching SoFIFA team ratings")
        self.fetch_team_ratings()

    # ------------------------------------------------------------------ #
    # Источники
    # ------------------------------------------------------------------ #
    def _get_fbref(self):
        if self.fbref is None:
            self.fbref = sd.FBref(
                leagues=self.leagues,
                seasons=self.seasons,
                data_dir=self.fbref_data_dir,
                headless=True,
            )
        return self.fbref

    def _get_fbref_europe(self):
        if not self.extra_leagues:
            return None
        if self.fbref_europe is None:
            self.fbref_europe = sd.FBref(
                leagues=self.extra_leagues,
                seasons=[self.predict_season],
                data_dir=self.fbref_data_dir,
                headless=True,
            )
        return self.fbref_europe

    def _get_sofifa(self):
        if self.sofifa is None:
            self.sofifa = SoFIFAReader(
                leagues=self.leagues,
                versions="latest",
                data_dir=self.sofifa_data_dir,
                headless=False,
                user_data_dir=self.sofifa_profile_dir,
            )
        return self.sofifa

    @staticmethod
    def _cache_is_fresh(path: Path, ttl: timedelta) -> bool:
        if not path.exists():
            return False
        modified = datetime.fromtimestamp(path.stat().st_mtime)
        return datetime.now() - modified < ttl

    # ------------------------------------------------------------------ #
    # FBref
    # ------------------------------------------------------------------ #
    def fetch_match_results(self, ttl_hours=8, force=False):
        cache_path = Path(self.raw_data_dir) / "match_results.json"
        if not force and self._cache_is_fresh(cache_path, timedelta(hours=ttl_hours)):
            logger.debug("Using cached match results")
            return

        try:
            frames = [self._get_fbref().read_schedule()]
            europe = self._get_fbref_europe()
            if europe is not None:
                logger.info("Fetching European competitions schedule")
                frames.append(europe.read_schedule())
            match_results = pd.concat(frames)
            # Сохраняем league/season/game из индекса в колонки.
            match_results = match_results.reset_index()
            fields_to_drop = [
                "attendance", "venue", "referee", "match_report",
                "notes", "game_id", "game",
            ]
            match_results = match_results.drop(columns=fields_to_drop, errors="ignore")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            match_results.to_json(
                cache_path, orient="records", indent=4, date_format="iso"
            )
            logger.info("Saved %s matches to %s", len(match_results), cache_path)
        except Exception as e:
            logger.error("Error while fetching match results: %s", e)

    def fetch_team_stats(self, ttl_hours=8):
        cache_path = Path(self.raw_data_dir) / "team_stats.json"
        if self._cache_is_fresh(cache_path, timedelta(hours=ttl_hours)):
            logger.debug("Using cached team stats")
            return

        try:
            team_stats = self._get_fbref().read_team_season_stats()
            if isinstance(team_stats.columns, pd.MultiIndex):
                team_stats.columns = [
                    "_".join(map(str, col)).strip()
                    for col in team_stats.columns
                ]
            # Сохраняем league/season/team из индекса в колонки.
            team_stats = team_stats.reset_index()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            team_stats.to_json(
                cache_path, orient="records", indent=4, date_format="iso"
            )
            logger.info("Saved %s team stat rows to %s", len(team_stats), cache_path)
        except Exception as e:
            logger.error("Error while fetching team stats: %s", e)

    # ------------------------------------------------------------------ #
    # SoFIFA
    # ------------------------------------------------------------------ #
    def fetch_team_ratings(self, ttl_hours=168):
        cache_path = Path(self.raw_data_dir) / "team_ratings.json"
        if self._cache_is_fresh(cache_path, timedelta(hours=ttl_hours)):
            logger.debug("Using cached team ratings")
            return

        sofifa = None
        try:
            sofifa = self._get_sofifa()
            versions = sofifa.read_versions()

            frames = []
            for season in self.seasons:
                edition = self.sofifa_editions.get(season)
                if not edition:
                    logger.warning("No SoFIFA edition configured for season %s", season)
                    continue

                subset = versions[
                    versions["fifa_edition"].astype(str).str.upper()
                    == edition.upper()
                ]
                if subset.empty:
                    logger.warning(
                        "SoFIFA edition %s for season %s not found", edition, season
                    )
                    continue

                sofifa.versions = subset.tail(1)
                ratings = sofifa.read_team_ratings().reset_index()
                ratings["season"] = season
                ratings["fifa_edition"] = edition
                frames.append(ratings)
                logger.info(
                    "Fetched %s rating rows for %s (%s)",
                    len(ratings), season, edition,
                )

            if not frames:
                raise RuntimeError("No SoFIFA ratings were fetched")

            ratings = pd.concat(frames, ignore_index=True)
            fields_to_drop = [
                "update", "transfer_budget", "build_up_speed",
                "build_up_dribbling", "build_up_passing",
                "build_up_positioning", "chance_creation_crossing",
                "chance_creation_passing", "chance_creation_shooting",
                "chance_creation_positioning", "defence_aggression",
                "defence_pressure", "defence_team_width",
                "defence_defender_line", "defence_domestic_prestige",
                "international_prestige", "players",
                "starting_xi_average_age", "whole_team_average_age",
            ]
            ratings = ratings.drop(columns=fields_to_drop, errors="ignore")

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            ratings.to_json(cache_path, orient="records", indent=4)
            logger.info("Saved %s rating rows to %s", len(ratings), cache_path)
        except Exception as e:
            logger.error("Error while fetching team ratings: %s", e)
        finally:
            if sofifa is not None and hasattr(sofifa, "_driver"):
                try:
                    sofifa._driver.quit()
                except Exception:
                    pass


if __name__ == "__main__":
    DataWrapper(fetch=True)
