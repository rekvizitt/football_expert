import datetime
from pathlib import Path

from src.config import ConfigManager
from src.data.wrapper import DataWrapper
from src.data.preprocess import DataPreprocess
from src.data.prepare_data import DataPrepare
from src.data.utils import (
    load_data,
    find_team_name,
    create_team_names_list,
    create_team_league_dict,
)
from src.models.train import ModelTrainer
from src.models.predict import MatchPredictor
from src.logger import logger


class FootballExpertApi:
    """Высокоуровневый API проекта.

    Конструктор не ходит в сеть и не пишет файлы: данные скачиваются и
    готовятся явными вызовами ``fetch_data`` / ``preprocess_data`` /
    ``prepare_train_data`` / ``train_models``.
    """

    def __init__(
        self,
        leagues=None,
        train_seasons=None,
        predict_season=None,
        validation_models=False,
    ):
        self.config_manager = ConfigManager()
        self.domestic_leagues = list(leagues or self.config_manager.leagues)
        self.extra_leagues = list(self.config_manager.extra_leagues)
        # Для отображения в вебе/боте показываем и еврокубки.
        self.leagues = self.domestic_leagues + self.extra_leagues
        self.train_seasons = list(
            train_seasons or self.config_manager.train_seasons
        )
        self.predict_season = predict_season or self.config_manager.predict_season

        self.data_wrapper = DataWrapper(
            leagues=self.domestic_leagues,
            extra_leagues=self.extra_leagues,
            train_seasons=self.train_seasons,
            predict_season=self.predict_season,
        )
        self.data_preprocess = DataPreprocess(self.predict_season)
        self.processed_data_dir = self.config_manager.processed_dir
        self.metrics_dir = self.config_manager.metrics_dir
        self.upcoming_matches_path = (
            Path(self.processed_data_dir) / "upcoming_matches.json"
        )
        self.upcoming_matches = load_data(self.upcoming_matches_path)
        self.dp = DataPrepare(
            self.train_seasons,
            self.predict_season,
            train_leagues=self.domestic_leagues,
        )
        self.trainer = ModelTrainer()
        # Бэктест обязан видеть только модели, не знакомые с тестовым
        # сезоном. Для прогнозов берём дообученные на всех данных.
        models_dir = None
        if validation_models:
            candidate = self.config_manager.validation_models_dir
            if candidate.exists() and any(candidate.glob("*.pkl")):
                models_dir = candidate
            else:
                logger.warning(
                    "Нет валидационных моделей в %s — бэктест возьмёт "
                    "основные (тестовый сезон может быть им знаком)",
                    candidate,
                )
        self.predictor = MatchPredictor(models_dir=models_dir)
        self.find_team_name = find_team_name
        self.create_team_names_list = create_team_names_list
        self.create_team_league_dict = create_team_league_dict

    # ------------------------------------------------------------------ #
    # Пайплайн
    # ------------------------------------------------------------------ #
    def fetch_data(self):
        self.data_wrapper.fetch_all()

    def preprocess_data(self):
        self.data_preprocess.run()
        # DataPrepare загружает processed-данные в конструкторе, поэтому
        # после препроцессинга его нужно пересоздать.
        self.dp = DataPrepare(
            self.train_seasons,
            self.predict_season,
            train_leagues=self.domestic_leagues,
        )
        self.reload_upcoming_matches()

    def prepare_train_data(self):
        self.dp.prepare_train_data()

    def train_models(self):
        self.trainer.train_and_save_models()

    def reload_upcoming_matches(self):
        self.upcoming_matches = load_data(self.upcoming_matches_path)
        return self.upcoming_matches

    # ------------------------------------------------------------------ #
    # Инференс
    # ------------------------------------------------------------------ #
    def get_match_data(self, home_team, away_team, date, season=None):
        return self.dp.fetch_match_data(home_team, away_team, date, season)

    def get_match_date_or_today(self, home_team, away_team):
        if self.upcoming_matches is not None and not self.upcoming_matches.empty:
            matches = self.upcoming_matches
            match = matches[
                (matches["home_team"] == home_team) & (matches["away_team"] == away_team)
            ]
            if not match.empty:
                return match.iloc[0]["date"]

        # Если пары нет в календаре, берём их последний завершённый матч.
        results = getattr(self.dp, "match_results", None)
        if results is not None and not results.empty:
            played = results[
                (results["home_team"] == home_team)
                & (results["away_team"] == away_team)
            ].dropna(subset=["score"])
            if not played.empty:
                return played.sort_values("date").iloc[-1]["date"]

        return datetime.date.today()

    def predict_match(self, home_team, away_team, date, season=None):
        _, encoded_match_data = self.get_match_data(
            home_team, away_team, date, season
        )
        return self.predictor.predict_and_determine_winner(encoded_match_data)

    def calculate_poisson_probabilities(self, match_data):
        home_attack = match_data["home_goals_last_5"].iloc[0] / 5
        away_attack = match_data["away_goals_last_5"].iloc[0] / 5
        home_defence = match_data["home_conceded_goals_last_5"].iloc[0] / 5
        away_defence = match_data["away_conceded_goals_last_5"].iloc[0] / 5
        home_team_avg_goals = (home_attack + away_defence) / 2
        away_team_avg_goals = (away_attack + home_defence) / 2
        return self.predictor.poisson_distribution(
            home_team_avg_goals, away_team_avg_goals
        )

    def print_prediction_results(self, home_team, away_team, results):
        print("\n=== Результаты предсказаний ===")
        for model_name, prediction in results["predictions"].items():
            print(
                f"{model_name}: "
                f"{self.predictor.interpret_prediction(prediction, home_team, away_team)}"
            )

        print("\n=== Средние вероятности ===")
        print(f"Победа {home_team}: {results['combined_probabilities']['home_win']:.2%}")
        print(f"Ничья: {results['combined_probabilities']['draw']:.2%}")
        print(f"Победа {away_team}: {results['combined_probabilities']['away_win']:.2%}")

        print("\n=== Победитель матча ===")
        print(f"Результат: {results['winner']}")

    def print_poisson_probabilities(self, poisson_probabilities):
        print("\n=== Вероятности точного счета (распределение Пуассона) ===")
        sorted_probabilities = sorted(
            poisson_probabilities.items(), key=lambda x: x[1], reverse=True
        )
        for score, probability in sorted_probabilities:
            if probability > 0.05:
                print(f"{score[0]}:{score[1]} - {probability*100:.2f}%")
            else:
                break


if __name__ == "__main__":
    api = FootballExpertApi()

    # Полный пайплайн:
    # api.fetch_data()
    # api.preprocess_data()
    # api.prepare_train_data()
    # api.train_models()

    # Пример предсказания:
    # home_team = find_team_name("Leverkusen")
    # away_team = find_team_name("Liverpool")
    # results = api.predict_match(home_team, away_team, datetime.date.today())
    # api.print_prediction_results(home_team, away_team, results)
