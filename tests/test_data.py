"""Тесты обёртки данных: пути и ленивая инициализация без сети."""

from src.config import ConfigManager
from src.data.wrapper import DataWrapper

LEAGUES = ["ENG-Premier League", "ESP-La Liga"]


def test_wrapper_uses_config_directories():
    wrapper = DataWrapper(leagues=LEAGUES, train_seasons=["2425"])
    config = ConfigManager()
    assert wrapper.raw_data_dir == config.raw_data_dir
    assert wrapper.raw_data_dir.exists()
    assert wrapper.fbref_data_dir.exists()
    assert wrapper.sofifa_data_dir.exists()


def test_wrapper_builds_season_list():
    wrapper = DataWrapper(
        leagues=LEAGUES, train_seasons=["2425", "2526"], predict_season="2627"
    )
    assert wrapper.train_seasons == ["2425", "2526"]
    assert wrapper.predict_season == "2627"
    assert wrapper.seasons == ["2425", "2526", "2627"]


def test_wrapper_does_not_fetch_on_init():
    # Конструктор не должен ходить в сеть: источники появляются в fetch_all.
    wrapper = DataWrapper(leagues=LEAGUES, train_seasons=["2425"], fetch=False)
    assert wrapper.fbref is None
    assert wrapper.fbref_europe is None
    assert wrapper.sofifa is None
