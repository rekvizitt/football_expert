from pathlib import Path

import pandas as pd
from fuzzywuzzy import process

from src.config import ConfigManager
from src.logger import logger


def load_data(path):
    if not path.exists():
        logger.error(f"File not found: {path}")
        return pd.DataFrame()
    try:
        return pd.read_json(path)
    except Exception as e:
        logger.error(f"Error while loading data from {path}: {e}")
        return pd.DataFrame()


def save_data(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data.to_json(path, orient="records", indent=4, date_format="iso")
        logger.debug(f"Data saved to {path}")
    except Exception as e:
        logger.error(f"Error while saving data to {path}: {e}")


def _load_team_ratings(season=None):
    config_manager = ConfigManager()
    ratings_path = Path(config_manager.raw_data_dir) / "team_ratings.json"
    team_ratings = load_data(ratings_path)
    if (
        season is not None
        and not team_ratings.empty
        and "season" in team_ratings.columns
    ):
        team_ratings = team_ratings[
            team_ratings["season"].astype(str) == str(season)
        ]
    return team_ratings


def create_team_names_list(season=None):
    team_ratings = _load_team_ratings(season)
    if team_ratings.empty or "team" not in team_ratings.columns:
        return []
    return team_ratings["team"].dropna().unique().tolist()


def create_team_league_dict(season=None):
    team_ratings = _load_team_ratings(season)
    if team_ratings.empty:
        return {}
    return {
        row["team"]: row["league"]
        for _, row in team_ratings.dropna(subset=["team", "league"]).iterrows()
    }


def find_team_name(team_name: str):
    team_names_list = create_team_names_list()

    if pd.isna(team_name):
        return None

    for name in team_names_list:
        if name.lower() in team_name.lower():
            return name

    best_match, score = process.extractOne(team_name, team_names_list)
    if score > 60:
        return best_match

    return None


if __name__ == "__main__":
    team_name = find_team_name("dorntumnt")
    logger.debug(team_name)
