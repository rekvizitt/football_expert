"""Победитель по вероятностям: максимум, без ручных порогов."""

import pytest

from src.models.predict import winner_from_probabilities


def test_home_win_when_highest():
    assert winner_from_probabilities([0.5, 0.3, 0.2]) == "Победа хозяев"


def test_draw_when_highest():
    assert winner_from_probabilities([0.3, 0.4, 0.3]) == "Ничья"


def test_away_win_when_highest():
    assert winner_from_probabilities([0.2, 0.3, 0.5]) == "Победа гостей"


def test_no_default_draw_for_flat_distribution():
    # Старая эвристика вернула бы «Ничья»: ни одно правило не сработало.
    assert winner_from_probabilities([0.4, 0.32, 0.28]) == "Победа хозяев"


def test_requires_three_probabilities():
    with pytest.raises(ValueError):
        winner_from_probabilities([0.5, 0.5])
