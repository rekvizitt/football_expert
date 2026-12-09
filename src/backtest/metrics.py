"""Метрики качества вероятностей: log-loss, Brier, ECE, ROI.

Считаем вручную, без sklearn, чтобы отчёт можно было проверить формулами.
"""

from typing import Iterable, Tuple

import numpy as np

EPS = 1e-12


def outcome_index(actual: str) -> int:
    """'home' → 0, 'draw' → 1, 'away' → 2."""
    mapping = {"home": 0, "draw": 1, "away": 2}
    if actual not in mapping:
        raise ValueError(f"Неизвестный исход: {actual}")
    return mapping[actual]


def probability_matrix(
    home: Iterable[float], draw: Iterable[float], away: Iterable[float]
) -> np.ndarray:
    matrix = np.column_stack(
        [np.asarray(home, float), np.asarray(draw, float), np.asarray(away, float)]
    )
    # На всякий случай нормируем: сумма должна быть 1.
    totals = matrix.sum(axis=1, keepdims=True)
    return matrix / np.clip(totals, EPS, None)


def log_loss(probabilities: np.ndarray, actuals: Iterable[str]) -> float:
    """Средний −ln(p) выбранного исхода."""
    indices = np.array([outcome_index(actual) for actual in actuals])
    picked = probabilities[np.arange(len(indices)), indices]
    return float(-np.mean(np.log(np.clip(picked, EPS, 1.0))))


def brier(probabilities: np.ndarray, actuals: Iterable[str]) -> float:
    """Средняя сумма квадратов ошибок по трём исходам."""
    indices = np.array([outcome_index(actual) for actual in actuals])
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(indices)), indices] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def accuracy(probabilities: np.ndarray, actuals: Iterable[str]) -> float:
    indices = np.array([outcome_index(actual) for actual in actuals])
    predicted = probabilities.argmax(axis=1)
    return float(np.mean(predicted == indices))


def expected_calibration_error(
    probabilities: np.ndarray, actuals: Iterable[str], bins: int = 10
) -> float:
    """Средневзвешенная разница между заявленной и фактической частотой.

    Вероятности всех исходов складываем в один список: для каждой
    «заявленной» вероятности смотрим, случился ли исход.
    """
    indices = np.array([outcome_index(actual) for actual in actuals])
    flat = probabilities.ravel()
    hits = np.zeros_like(probabilities)
    hits[np.arange(len(indices)), indices] = 1.0
    hits = hits.ravel()

    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(flat)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (flat >= low) & (flat < high)
        if not mask.any():
            continue
        gap = abs(flat[mask].mean() - hits[mask].mean())
        error += mask.sum() / total * gap
    return float(error)


def roi(profits: Iterable[float], stake: float = 1.0) -> float:
    values = np.asarray(list(profits), float)
    if len(values) == 0:
        return float("nan")
    return float(values.sum() / (len(values) * stake))


def max_drawdown(bankroll: Iterable[float]) -> float:
    """Максимальная просадка банкролла в деньгах."""
    values = np.asarray(list(bankroll), float)
    if len(values) == 0:
        return 0.0
    peak = np.maximum.accumulate(values)
    return float((peak - values).max())


def bootstrap_roi_ci(
    profits: Iterable[float],
    stake: float = 1.0,
    rounds: int = 2000,
    level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """95% интервал ROI через бутстрэп ставок."""
    values = np.asarray(list(profits), float)
    if len(values) < 2:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(rounds, len(values)), replace=True)
    rois = samples.sum(axis=1) / (len(values) * stake)
    alpha = (1 - level) / 2
    lower, upper = np.quantile(rois, [alpha, 1 - alpha])
    return (float(lower), float(upper))
