"""Датасет бэктеста: вероятности моделей и рынка по завершённым матчам.

Считаем один раз на сезон, сохраняем в CSV. Стратегии потом читают файл
мгновенно, без повторного инференса 1700 матчей.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ConfigManager
from src.data.odds import load_odds, market_probabilities
from src.logger import logger

OUTCOMES = ("home", "draw", "away")
ACTUAL_MAP = {"H": "home", "D": "draw", "A": "away"}
MODEL_KEYS = {
    "logistic_regression": "lr",
    "random_forest": "rf",
    "gradient_boosting": "gb",
    "xgboost": "xgb",
}


def dataset_path(season: str) -> Path:
    config = ConfigManager()
    return Path(config.data_dir) / "backtest" / f"predictions_{season}.csv"


def load_dataset(season: str) -> pd.DataFrame:
    """Читает готовый датасет; пустой DataFrame, если его нет."""
    path = dataset_path(season)
    if not path.exists():
        return pd.DataFrame()

    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame.dropna(subset=["date"])


def _market_row(row) -> dict:
    market = market_probabilities(
        row["odd_home"], row["odd_draw"], row["odd_away"]
    )
    return {
        "market_home": market["home"],
        "market_draw": market["draw"],
        "market_away": market["away"],
        "overround": market["overround"],
    }


def build_dataset(season: str, api=None, limit: int = 0) -> pd.DataFrame:
    """Считает вероятности моделей для всех матчей сезона с коэффициентами.

    ``limit`` нужен для быстрой проверки пайплайна на первых N матчах.
    """
    if api is None:
        from src.api import FootballExpertApi

        # Тестовый сезон не должен быть виден модели.
        api = FootballExpertApi(validation_models=True)

    odds = load_odds(season)
    if odds.empty:
        logger.warning("Нет коэффициентов для сезона %s", season)
        return pd.DataFrame()

    finished = odds[odds["actual"].notna()]
    logger.info(
        "Сезон %s: %s матчей с коэффициентами и результатом",
        season,
        len(finished),
    )

    rows = []
    skipped = 0
    for processed, (_, match) in enumerate(finished.iterrows(), start=1):
        home = match["home_team"]
        away = match["away_team"]
        date = match["date"]

        try:
            result = api.get_match_data(home, away, date, season=season)
        except Exception as error:
            logger.warning("Не удалось посчитать %s — %s: %s", home, away, error)
            result = None

        if result is None:
            skipped += 1
            continue

        match_data, encoded = result
        raw = api.predictor.predict(encoded)
        model_probas = raw["prediction_probas"]
        combined = np.mean(list(model_probas.values()), axis=0)[0]
        probs = {
            "home": float(combined[0]),
            "draw": float(combined[1]),
            "away": float(combined[2]),
        }

        row = {
            "date": date.date(),
            "league": match["league"],
            "home_team": home,
            "away_team": away,
            "p_home": probs["home"],
            "p_draw": probs["draw"],
            "p_away": probs["away"],
            "odd_home": match["odd_home"],
            "odd_draw": match["odd_draw"],
            "odd_away": match["odd_away"],
            "close_home": match["close_home"],
            "close_draw": match["close_draw"],
            "close_away": match["close_away"],
            "over25": match["over25"],
            "under25": match["under25"],
            "close_over25": match["close_over25"],
            "close_under25": match["close_under25"],
            "actual": ACTUAL_MAP.get(str(match["actual"]).strip(), None),
        }
        row.update(_market_row(match))

        # Вероятности отдельных моделей: пригодятся для проверки блендинга.
        for key, short in MODEL_KEYS.items():
            if key in model_probas:
                values = np.asarray(model_probas[key]).ravel()
                row[f"p_{short}_home"] = float(values[0])
                row[f"p_{short}_draw"] = float(values[1])
                row[f"p_{short}_away"] = float(values[2])

        rows.append(row)

        if processed % 100 == 0:
            logger.info(
                "Сезон %s: обработано %s/%s матчей", season, processed, len(finished)
            )

        if limit and len(rows) >= limit:
            break

    frame = pd.DataFrame(rows)
    logger.info(
        "Сезон %s: готово %s матчей, пропущено %s", season, len(frame), skipped
    )
    return frame


def save_dataset(frame: pd.DataFrame, season: str) -> Path:
    path = dataset_path(season)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    logger.info("Датасет сохранён: %s", path)
    return path
