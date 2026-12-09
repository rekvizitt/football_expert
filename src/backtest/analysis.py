"""Аналитика датасета бэктеста: модель против рынка, EV-бакеты, лиги.

Функции возвращают обычные dict/list — их используют и консольный отчёт,
и JSON для страницы сайта.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.backtest.metrics import (
    accuracy,
    brier,
    expected_calibration_error,
    log_loss,
    probability_matrix,
    roi,
)

OUTCOMES = ("home", "draw", "away")
ODDS_COLUMNS = ("odd_home", "odd_draw", "odd_away")
MARKET_COLUMNS = ("market_home", "market_draw", "market_away")
MODEL_COLUMNS = ("p_home", "p_draw", "p_away")


def model_probabilities(frame: pd.DataFrame) -> np.ndarray:
    return probability_matrix(*[frame[column] for column in MODEL_COLUMNS])


def market_probabilities(frame: pd.DataFrame) -> np.ndarray:
    return probability_matrix(*[frame[column] for column in MARKET_COLUMNS])


def quality(probabilities: np.ndarray, actuals) -> Dict[str, float]:
    return {
        "accuracy": accuracy(probabilities, actuals),
        "log_loss": log_loss(probabilities, actuals),
        "brier": brier(probabilities, actuals),
        "ece": expected_calibration_error(probabilities, actuals),
    }


def compare_with_market(frame: pd.DataFrame) -> Dict[str, object]:
    actuals = frame["actual"].to_numpy()
    model = quality(model_probabilities(frame), actuals)
    market = quality(market_probabilities(frame), actuals)
    return {
        "matches": len(frame),
        "overround": float(frame["overround"].mean()),
        "model": model,
        "market": market,
        "log_loss_gap": model["log_loss"] - market["log_loss"],
        "accuracy_gap": model["accuracy"] - market["accuracy"],
    }


def ev_buckets(frame: pd.DataFrame) -> List[Dict[str, object]]:
    """ROI в бакетах EV модели: проверка монотонности «больше EV → лучше»."""
    odds = frame[list(ODDS_COLUMNS)].to_numpy()
    model = model_probabilities(frame)
    market = market_probabilities(frame)
    actuals = frame["actual"].to_numpy()

    ev = model * odds - 1
    rows = []
    for outcome, name in enumerate(OUTCOMES):
        profit = np.where(actuals == name, odds[:, outcome] - 1, -1.0)
        mask = ~np.isnan(ev[:, outcome])
        rows.append(
            np.column_stack(
                [ev[mask, outcome], profit[mask], market[mask, outcome]]
            )
        )
    data = np.vstack(rows)

    edges = [
        (-np.inf, 0.0, "EV < 0"),
        (0.0, 0.02, "0–2%"),
        (0.02, 0.05, "2–5%"),
        (0.05, 0.10, "5–10%"),
        (0.10, 0.20, "10–20%"),
        (0.20, np.inf, "> 20%"),
    ]

    buckets = []
    for low, high, label in edges:
        mask = (data[:, 0] >= low) & (data[:, 0] < high)
        if not mask.any():
            continue
        buckets.append(
            {
                "label": label,
                "bets": int(mask.sum()),
                "roi": roi(data[mask, 1]),
                "market_prob": float(data[mask, 2].mean()),
            }
        )
    return buckets


def best_ev_by_threshold(frame: pd.DataFrame) -> List[Dict[str, object]]:
    """Если брать один самый выгодный исход матча при разных порогах EV."""
    odds = frame[list(ODDS_COLUMNS)].to_numpy()
    model = model_probabilities(frame)
    ev = model * odds - 1
    best = ev.argmax(axis=1)
    best_ev = ev[np.arange(len(frame)), best]
    best_odds = odds[np.arange(len(frame)), best]
    actuals = frame["actual"].to_numpy()

    result = []
    for threshold in (0.0, 0.02, 0.05, 0.10):
        mask = best_ev >= threshold
        if not mask.any():
            continue
        hits = np.array([OUTCOMES[index] for index in best])[mask] == actuals[mask]
        profit = np.where(hits, best_odds[mask] - 1, -1.0)
        result.append(
            {
                "threshold": threshold,
                "bets": int(mask.sum()),
                "roi": roi(profit),
                "hit_rate": float(hits.mean()),
            }
        )
    return result


def league_table(frame: pd.DataFrame, min_matches: int = 30) -> List[Dict]:
    rows = []
    for league, part in frame.groupby("league"):
        if len(part) < min_matches:
            continue
        actuals = part["actual"].to_numpy()
        rows.append(
            {
                "league": league,
                "matches": len(part),
                "model_log_loss": log_loss(model_probabilities(part), actuals),
                "market_log_loss": log_loss(market_probabilities(part), actuals),
            }
        )
    rows.sort(key=lambda item: item["model_log_loss"] - item["market_log_loss"])
    return rows


def curve_points(values, limit: int = 200) -> List[float]:
    """Прореживает кривую банкролла для графика на сайте."""
    values = np.asarray(values, float)
    if len(values) <= limit:
        return [round(float(value), 2) for value in values]
    step = max(1, len(values) // limit)
    points = values[::step]
    if points[-1] != values[-1]:
        points = np.append(points, values[-1])
    return [round(float(value), 2) for value in points]
