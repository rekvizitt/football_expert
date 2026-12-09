"""Тесты метрик и value-стратегии на синтетических данных."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.metrics import (
    accuracy,
    brier,
    expected_calibration_error,
    log_loss,
    max_drawdown,
    probability_matrix,
    roi,
)
from src.backtest.strategy import (
    build_bets,
    simulate_flat,
    simulate_kelly,
    summarize,
)


def _uniform(n):
    return probability_matrix([1 / 3] * n, [1 / 3] * n, [1 / 3] * n)


def test_uniform_log_loss_and_brier():
    actuals = ["home", "draw", "away"]
    probabilities = _uniform(3)
    assert log_loss(probabilities, actuals) == pytest.approx(np.log(3))
    assert brier(probabilities, actuals) == pytest.approx(2 / 3)
    assert accuracy(probabilities, actuals) == pytest.approx(1 / 3)


def test_perfect_prediction_scores_zero():
    probabilities = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    actuals = ["home", "draw", "away"]
    assert log_loss(probabilities, actuals) == pytest.approx(0.0, abs=1e-9)
    assert brier(probabilities, actuals) == pytest.approx(0.0)
    assert accuracy(probabilities, actuals) == 1.0


def test_ece_zero_for_calibrated_uniform():
    # У равномерного прогноза каждая вероятность 1/3, и каждый исход
    # случается ровно в трети случаев → калибровка идеальна.
    probabilities = _uniform(3)
    actuals = ["home", "draw", "away"]
    assert expected_calibration_error(probabilities, actuals) == pytest.approx(
        0.0, abs=1e-9
    )


def test_roi_and_drawdown():
    assert roi([1.0, -1.0, 1.0]) == pytest.approx(1 / 3)
    assert roi([]) != roi([])  # nan
    assert max_drawdown([100, 120, 80, 130]) == pytest.approx(40)
    assert max_drawdown([100, 110, 120]) == 0.0


def _match(date, home, away, p, odds, actual, close=None):
    close = close or odds
    market = [1 / value for value in odds]
    total = sum(market)
    market = [value / total for value in market]
    return {
        "date": pd.Timestamp(date),
        "league": "Test League",
        "home_team": home,
        "away_team": away,
        "p_home": p[0],
        "p_draw": p[1],
        "p_away": p[2],
        "odd_home": odds[0],
        "odd_draw": odds[1],
        "odd_away": odds[2],
        "close_home": close[0],
        "close_draw": close[1],
        "close_away": close[2],
        "market_home": market[0],
        "market_draw": market[1],
        "market_away": market[2],
        "actual": actual,
    }


def _frame():
    return pd.DataFrame(
        [
            # Модель сильно верит в хозяев, коэффициент выгодный.
            _match(
                "2026-01-01",
                "A",
                "B",
                (0.6, 0.2, 0.2),
                (2.0, 3.4, 5.0),
                "home",
            ),
            # Никакого value: вероятность ровно как у рынка.
            _match(
                "2026-01-02",
                "C",
                "D",
                (0.5, 0.25, 0.25),
                (2.0, 4.0, 4.0),
                "away",
            ),
            # Высокий EV, но коэффициент выше лимита — отсечётся фильтром.
            _match(
                "2026-01-03",
                "E",
                "F",
                (0.2, 0.2, 0.6),
                (6.0, 6.0, 4.0),
                "away",
            ),
        ]
    )


def test_build_bets_applies_ev_and_odds_filters():
    bets = build_bets(_frame(), min_ev=0.1, max_odds=3.0)
    assert len(bets) == 1
    assert bets.iloc[0]["home_team"] == "A"
    assert bets.iloc[0]["outcome"] == "home"
    assert bets.iloc[0]["ev"] == pytest.approx(0.2)
    assert bets.iloc[0]["profit"] == pytest.approx(1.0)

    # Без порога EV проходят два матча: третий дороже 3.0.
    loose = build_bets(_frame(), min_ev=0.0, max_odds=3.0)
    assert len(loose) == 2


def test_build_bets_best_pick_and_clv():
    bets = build_bets(_frame(), min_ev=-1.0, max_odds=20.0, pick="best")
    assert len(bets) == 3
    assert bets.iloc[0]["clv"] == pytest.approx(0.0)
    # На третьем матче лучший EV — победа гостей.
    assert bets.iloc[2]["outcome"] == "away"
    assert bets.iloc[2]["ev"] == pytest.approx(1.4)


def test_simulate_flat_bankroll():
    bets = pd.DataFrame(
        {
            "odd": [2.0, 2.0],
            "prob": [0.6, 0.6],
            "outcome": ["home", "home"],
            "actual": ["home", "away"],
            "profit": [1.0, -1.0],
        }
    )
    result = simulate_flat(bets, stake=10.0, bankroll=100.0)
    assert result["final"] == pytest.approx(100.0)
    assert result["profit"] == pytest.approx(0.0)
    assert result["staked"] == pytest.approx(20.0)
    assert result["losing_streak"] == 1


def test_simulate_kelly_caps_stake_share():
    bets = pd.DataFrame(
        {
            "odd": [3.0],
            "prob": [0.9],
            "outcome": ["home"],
            "actual": ["home"],
        }
    )
    result = simulate_kelly(bets, fraction=1.0, bankroll=100.0)
    # Потолок 5% банкролла: прибыль не больше 0.05 * 100 * (3 - 1).
    assert result["profit"] <= 10.0 + 1e-9
    assert result["profit"] > 0


def test_summarize_counts():
    bets = build_bets(_frame(), min_ev=0.0, max_odds=3.0)
    result = simulate_flat(bets, stake=1.0, bankroll=100.0)
    summary = summarize(bets, result)
    assert summary["bets"] == len(bets)
    assert summary["hit_rate"] == pytest.approx(0.5)
    assert summary["roi"] == pytest.approx(0.0)
