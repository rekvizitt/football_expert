"""Коэффициенты букмекеров Football-Data.co.uk и справедливые цены модели."""

import io
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests

from src.config import ConfigManager
from src.data.preprocess import DataPreprocess
from src.data.utils import load_data, save_data
from src.logger import logger

DIVISIONS = {
    "E0": "ENG-Premier League",
    "SP1": "ESP-La Liga",
    "I1": "ITA-Serie A",
    "D1": "GER-Bundesliga",
    "F1": "FRA-Ligue 1",
}
ODDS_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
OPENING_COLUMNS = (
    ("B365H", "B365D", "B365A"),
    ("AvgH", "AvgD", "AvgA"),
    ("BFDH", "BFDD", "BFDA"),
)
CLOSING_COLUMNS = (
    ("B365CH", "B365CD", "B365CA"),
    ("AvgCH", "AvgCD", "AvgCA"),
)
TOTALS_OPENING = ("B365>2.5", "B365<2.5")
TOTALS_CLOSING = ("B365C>2.5", "B365C<2.5")


def _cache_path(season: str) -> Path:
    config = ConfigManager()
    return Path(config.processed_dir) / f"odds_{season}.json"


def _name_mapper():
    config = ConfigManager()
    ratings = load_data(Path(config.processed_dir) / "team_ratings.json")
    if ratings.empty:
        ratings = load_data(Path(config.raw_data_dir) / "team_ratings.json")

    preprocess = DataPreprocess()
    preprocess.team_names_list = sorted(
        ratings.get("team", pd.Series(dtype=str)).dropna().astype(str).unique()
    )
    return preprocess._map_name


def _pick_values(row, columns) -> Optional[tuple]:
    """Возвращает числа по колонкам или None, если хоть одной нет."""
    values = []
    for column in columns:
        value = row.get(column)
        if pd.isna(value):
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if value <= 1.0:
            return None
        values.append(value)
    return tuple(values)


def _pick_odds(row, variants) -> Optional[tuple]:
    for columns in variants:
        values = _pick_values(row, columns)
        if values is not None:
            return values
    return None


def market_probabilities(
    odd_home: float, odd_draw: float, odd_away: float
) -> Dict[str, float]:
    """Вероятности рынка без маржи (нормируем обратные коэффициенты)."""
    inverse = [1 / float(value) for value in (odd_home, odd_draw, odd_away)]
    total = sum(inverse)
    return {
        "home": inverse[0] / total,
        "draw": inverse[1] / total,
        "away": inverse[2] / total,
        "overround": total - 1,
    }


def fetch_season_odds(season: str) -> pd.DataFrame:
    """Скачивает коэффициенты лиг и приводит имена команд к каноническим."""
    mapper = _name_mapper()
    rows = []

    for division, league in DIVISIONS.items():
        url = ODDS_URL.format(season=season, div=division)
        try:
            response = requests.get(
                url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}
            )
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text))
            frame.columns = frame.columns.str.replace("\ufeff", "", regex=False)
        except Exception as error:
            logger.warning("Не удалось скачать коэффициенты %s: %s", division, error)
            continue

        for _, row in frame.iterrows():
            odds = _pick_odds(row, OPENING_COLUMNS)
            if odds is None:
                continue

            closing = _pick_odds(row, CLOSING_COLUMNS) or odds
            totals = _pick_values(row, TOTALS_OPENING) or (None, None)
            totals_closing = _pick_values(row, TOTALS_CLOSING) or totals
            actual = row.get("FTR")
            actual = str(actual).strip() if pd.notna(actual) else None

            date = pd.to_datetime(row.get("Date"), dayfirst=True, errors="coerce")
            if pd.isna(date):
                continue

            home = mapper(str(row.get("HomeTeam")))
            away = mapper(str(row.get("AwayTeam")))
            if not home or not away:
                continue

            rows.append(
                {
                    "date": date.normalize(),
                    "league": league,
                    "home_team": home,
                    "away_team": away,
                    "odd_home": odds[0],
                    "odd_draw": odds[1],
                    "odd_away": odds[2],
                    "close_home": closing[0],
                    "close_draw": closing[1],
                    "close_away": closing[2],
                    "over25": totals[0],
                    "under25": totals[1],
                    "close_over25": totals_closing[0],
                    "close_under25": totals_closing[1],
                    "actual": actual if actual in ("H", "D", "A") else None,
                }
            )

    return pd.DataFrame(rows)


def build_odds_cache(season: str, force: bool = False) -> pd.DataFrame:
    """Скачивает коэффициенты и сохраняет их в data/processed."""
    path = _cache_path(season)
    if path.exists() and not force:
        return load_odds(season)

    frame = fetch_season_odds(season)
    if frame.empty:
        logger.warning("Коэффициенты для сезона %s не найдены", season)
        return frame

    save_data(frame, path)
    logger.info("Коэффициенты сохранены: %s (%s матчей)", path, len(frame))
    return frame


def load_odds(season: Optional[str] = None) -> pd.DataFrame:
    """Читает кэш коэффициентов; пустой DataFrame, если кэша нет."""
    config = ConfigManager()
    season = str(season or config.predict_season)
    path = _cache_path(season)
    if not path.exists():
        return pd.DataFrame()

    frame = load_data(path)
    if frame.empty:
        return frame

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame.dropna(subset=["date"])


def odds_for_match(
    home_team: str,
    away_team: str,
    date,
    season: Optional[str] = None,
) -> Optional[Dict]:
    """Коэффициенты на конкретный матч и вероятности рынка без маржи."""
    frame = load_odds(season)
    if frame.empty:
        return None

    match_date = pd.to_datetime(date, errors="coerce")
    if pd.isna(match_date):
        return None
    match_date = match_date.normalize()

    day = (frame["date"] - match_date).abs().dt.days
    rows = frame[
        (frame["home_team"] == home_team)
        & (frame["away_team"] == away_team)
        & (day <= 1)
    ]
    if rows.empty:
        return None

    row = rows.iloc[0]
    odd_home = float(row["odd_home"])
    odd_draw = float(row["odd_draw"])
    odd_away = float(row["odd_away"])
    market = market_probabilities(odd_home, odd_draw, odd_away)

    return {
        "bookmaker": "B365",
        "odd_home": odd_home,
        "odd_draw": odd_draw,
        "odd_away": odd_away,
        "implied_home": market["home"],
        "implied_draw": market["draw"],
        "implied_away": market["away"],
        "overround": market["overround"],
    }


def fair_odds(probability: float) -> Optional[float]:
    if not probability or probability <= 0:
        return None
    return round(1 / probability, 2)
