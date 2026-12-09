"""Отбор value-ставок и симуляция банкролла.

Модуль без побочных эффектов: принимает датасет бэктеста, возвращает
таблицу ставок и кривую банкролла. Так проще тестировать и подбирать
пороги на отдельном сезоне.
"""

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from src.backtest.metrics import bootstrap_roi_ci, max_drawdown

OUTCOMES = ("home", "draw", "away")
ODD_COLUMNS = {"home": "odd_home", "draw": "odd_draw", "away": "odd_away"}
CLOSE_COLUMNS = {
    "home": "close_home",
    "draw": "close_draw",
    "away": "close_away",
}


def build_bets(
    frame: pd.DataFrame,
    min_ev: float = 0.0,
    max_odds: float = 10.0,
    outcomes: Iterable[str] = OUTCOMES,
    pick: str = "best",
    max_bets_per_day: int = 0,
) -> pd.DataFrame:
    """Отбирает ставки с положительным ожиданием.

    ``pick="best"`` — один самый выгодный по EV исход матча;
    ``pick="prob"`` — самый вероятный исход (baseline «фаворит»);
    ``pick="all"`` — все исходы, прошедшие фильтр (обычно не нужно).
    """
    outcomes = tuple(outcomes)
    records = []

    for _, match in frame.iterrows():
        candidates = []
        for outcome in outcomes:
            odd = match.get(ODD_COLUMNS[outcome])
            prob = match.get(f"p_{outcome}")
            market = match.get(f"market_{outcome}")
            if pd.isna(odd) or pd.isna(prob):
                continue
            if float(odd) > max_odds:
                continue
            ev = float(prob) * float(odd) - 1
            if ev < min_ev:
                continue
            candidates.append(
                {
                    "date": match["date"],
                    "league": match["league"],
                    "home_team": match["home_team"],
                    "away_team": match["away_team"],
                    "outcome": outcome,
                    "prob": float(prob),
                    "market_prob": float(market) if not pd.isna(market) else np.nan,
                    "odd": float(odd),
                    "close_odd": match.get(CLOSE_COLUMNS[outcome]),
                    "actual": match["actual"],
                    "ev": ev,
                }
            )

        if not candidates:
            continue

        if pick == "best":
            candidates = [max(candidates, key=lambda item: item["ev"])]
        elif pick == "prob":
            candidates = [max(candidates, key=lambda item: item["prob"])]

        records.extend(candidates)

    bets = pd.DataFrame(records)
    if bets.empty:
        return bets

    bets = bets.sort_values("date").reset_index(drop=True)
    if max_bets_per_day:
        bets = (
            bets.groupby("date", group_keys=False)
            .head(max_bets_per_day)
            .reset_index(drop=True)
        )
    bets["profit"] = np.where(
        bets["outcome"] == bets["actual"], bets["odd"] - 1.0, -1.0
    )
    close = pd.to_numeric(bets["close_odd"], errors="coerce")
    bets["clv"] = np.where(
        close.notna() & (close > 1), bets["odd"] / close - 1.0, np.nan
    )
    return bets


def simulate_flat(
    bets: pd.DataFrame, stake: float = 1.0, bankroll: float = 100.0
) -> Dict[str, object]:
    """Флэт-ставки с остановкой при обнулении банкролла."""
    balance = bankroll
    curve = [balance]
    profits = []
    placed = 0

    for profit in bets["profit"].to_numpy() * stake:
        if balance <= 0:
            break
        # Нельзя поставить больше, чем есть: при нехватке — всё до нуля.
        stake_now = min(stake, balance)
        profit_now = profit / stake * stake_now
        balance += profit_now
        profits.append(profit_now)
        curve.append(balance)
        placed += 1

    return {
        "stake_mode": "flat",
        "curve": np.asarray(curve, float),
        "placed": placed,
        "ruined": balance <= 0,
        "staked": placed * stake,
        "profit": float(balance - bankroll),
        "final": float(max(balance, 0.0)),
        "max_drawdown": max_drawdown(curve),
        "losing_streak": _longest_losing_streak(profits),
    }


def simulate_kelly(
    bets: pd.DataFrame,
    fraction: float = 0.25,
    bankroll: float = 100.0,
    max_stake_share: float = 0.05,
) -> Dict[str, object]:
    """Дробный Келли: доля банкролла от полного Келли, с потолком."""
    balance = bankroll
    curve = [balance]
    profits = []
    losing_streak = best_streak = 0

    for _, bet in bets.iterrows():
        odd = float(bet["odd"])
        prob = float(bet["prob"])
        kelly = (prob * odd - 1) / (odd - 1) if odd > 1 else 0.0
        share = min(max(kelly, 0.0) * fraction, max_stake_share)
        stake = balance * share
        if bet["outcome"] == bet["actual"]:
            profit = stake * (odd - 1)
            best_streak += 1
            losing_streak = 0
        else:
            profit = -stake
            losing_streak += 1
            best_streak = 0
        balance += profit
        profits.append(profit)
        curve.append(balance)

    profits_array = np.asarray(profits, float)
    return {
        "stake_mode": f"kelly x{fraction}",
        "curve": np.asarray(curve, float),
        "staked": float(np.abs(profits_array).sum()),
        "profit": float(balance - bankroll),
        "final": float(balance),
        "max_drawdown": max_drawdown(curve),
        "losing_streak": _longest_losing_streak(profits_array),
    }


def _longest_losing_streak(profits) -> int:
    longest = current = 0
    for profit in profits:
        if profit < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def summarize(bets: pd.DataFrame, result: Dict[str, object]) -> Dict[str, object]:
    profits = bets["profit"].to_numpy()
    low, high = bootstrap_roi_ci(profits)
    clv = bets["clv"].dropna()
    return {
        "bets": len(bets),
        "roi": float(profits.sum() / len(profits)) if len(profits) else np.nan,
        "roi_ci_low": low,
        "roi_ci_high": high,
        "hit_rate": float((bets["outcome"] == bets["actual"]).mean()),
        "avg_odd": float(bets["odd"].mean()),
        "avg_ev": float(bets["ev"].mean()),
        "avg_clv": float(clv.mean()) if len(clv) else np.nan,
        "final": result["final"],
        "profit": result["profit"],
        "max_drawdown": result["max_drawdown"],
        "losing_streak": result["losing_streak"],
        "stake_mode": result["stake_mode"],
    }


def print_summary(summary: Dict[str, object], start_bankroll: float) -> None:
    print(f"  ставка: {summary['stake_mode']}")
    print(f"  ставок: {summary['bets']}")
    print(
        f"  банкролл: ${start_bankroll:.2f} → ${summary['final']:.2f} "
        f"(прибыль ${summary['profit']:+.2f})"
    )
    if np.isnan(summary["roi_ci_low"]):
        print(f"  ROI: {summary['roi']:+.2%} (95% CI: мало ставок)")
    else:
        print(
            f"  ROI: {summary['roi']:+.2%} "
            f"(95% CI {summary['roi_ci_low']:+.2%} … {summary['roi_ci_high']:+.2%})"
        )
    print(
        f"  попаданий: {summary['hit_rate']:.1%} | "
        f"средний коэффициент: {summary['avg_odd']:.2f} | "
        f"средний EV: {summary['avg_ev']:+.1%}"
    )
    if not np.isnan(summary["avg_clv"]):
        print(f"  средний CLV: {summary['avg_clv']:+.2%}")
    print(
        f"  макс. просадка: ${summary['max_drawdown']:.2f} | "
        f"серия проигрышей: {summary['losing_streak']}"
    )
