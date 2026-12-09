from pathlib import Path


class ConfigManager:
    def __init__(self):
        # Определение базовых путей
        self.project_root = Path(__file__).resolve().parent.parent
        self.data_dir = self.project_root / 'data'
        self.models_dir = self.data_dir / 'models'
        # Модели, обученные только на train-сезоне. Их использует бэктест,
        # чтобы тестовый сезон оставался невидимым.
        self.validation_models_dir = self.models_dir / 'validation'
        self.metrics_dir = self.data_dir / 'metrics'
        self.raw_data_dir = self.data_dir / 'raw'
        self.processed_dir = self.data_dir / 'processed'
        self.train_data_dir = self.data_dir / 'train'
        self.fbref_data_dir = self.raw_data_dir / 'fbref'
        self.sofifa_data_dir = self.raw_data_dir / 'sofifa'

        # Создание директорий, если они не существуют
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.validation_models_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.train_data_dir.mkdir(parents=True, exist_ok=True)
        self.fbref_data_dir.mkdir(parents=True, exist_ok=True)
        self.sofifa_data_dir.mkdir(parents=True, exist_ok=True)

        # Лиги, с которыми работает проект
        self.leagues = [
            "ENG-Premier League",
            "ESP-La Liga",
            "FRA-Ligue 1",
            "GER-Bundesliga",
            "ITA-Serie A",
        ]

        # Еврокубки: расписание берём, а статистику/рейтинги — из домашних лиг.
        self.extra_leagues = [
            "UEFA-Champions League",
            "UEFA-Europa League",
            "UEFA-Conference League",
        ]

        # Завершённые сезоны для обучения модели.
        # Формат soccerdata: "2425" = сезон 2024/25.
        self.train_seasons = ["2425", "2526"]

        # Сезон, для которого строятся прогнозы на предстоящие матчи.
        self.predict_season = "2627"

        # Какое издание SoFIFA соответствует какому сезону.
        # FC25 — сезон 2024/25, FC26 — 2025/26, FC27 — 2026/27.
        self.sofifa_editions = {
            "2425": "FC25",
            "2526": "FC26",
            "2627": "FC27",
        }

        # Профиль Chrome для SoFIFA. Нужен, чтобы Cloudflare решался один раз,
        # а cookies переиспользовались между запусками.
        self.sofifa_profile_dir = (
            Path.home() / '.cache' / 'football_expert' / 'sofifa_profile'
        )
        self.sofifa_profile_dir.mkdir(parents=True, exist_ok=True)

        # Дополнительные настройки
        self.logging_level = 'DEBUG'

        # Конфигурация полей.
        # xG/xAG/PrgC/PrgP убраны: FBref team season stats их не отдаёт,
        # поэтому эти признаки всегда были нулевыми.
        self.categorical_cols = ['home_team', 'away_team']
        self.numerical_cols = [
            'home_goals_last_5', 'away_goals_last_5',
            'home_conceded_goals_last_5', 'away_conceded_goals_last_5',
            'home_wins_last_5', 'away_wins_last_5',
            'home_draws_last_5', 'away_draws_last_5',
            'home_losses_last_5', 'away_losses_last_5',
            'home_points_last_5', 'away_points_last_5',
            'home_goals_last_10', 'away_goals_last_10',
            'home_conceded_goals_last_10', 'away_conceded_goals_last_10',
            'home_points_last_10', 'away_points_last_10',
            'home_goal_diff_last_10', 'away_goal_diff_last_10',
            'home_matches_played', 'away_matches_played',
            'home_attack_rating', 'away_attack_rating',
            'home_midfield_rating', 'away_midfield_rating',
            'home_defence_rating', 'away_defence_rating',
            'home_overall_rating', 'away_overall_rating',
            'home_days_since_last_match', 'away_days_since_last_match',
        ]

        # Утечка: это итоги всего сезона, включая сам матч и будущие игры.
        # Оставляем для базы/UI, но модель их не видит.
        self.leaky_cols = [
            'home_possession', 'away_possession',
            'home_ga_per_90', 'away_ga_per_90',
            'home_performance_ga', 'away_performance_ga',
        ]
