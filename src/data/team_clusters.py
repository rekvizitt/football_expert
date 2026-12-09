"""Кластеризация команд по данным рейтингов и статистики.

K-means реализован вручную в ``src.database.clustering`` — здесь только
подготовка признаков из JSON-файлов проекта.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import ConfigManager
from src.data.utils import load_data
from src.database.clustering import KMeansClustering
from src.logger import logger

# Все признаки в одной шкале (0–100), поэтому нормализация не нужна.
CLUSTER_METRICS = ["overall", "attack", "defence"]
CLUSTER_LABELS = {
    "best": "Лучшие команды",
    "middle": "Средние команды",
    "worst": "Слабейшие команды",
}


def _to_float(value, default=0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def load_cluster_teams(season=None) -> List[Dict]:
    """Собирает команды сезона с рейтингами и статистикой."""
    config = ConfigManager()
    season = str(season or config.predict_season)
    raw_dir = Path(config.raw_data_dir)
    processed_dir = Path(config.processed_dir)

    ratings_path = processed_dir / "team_ratings.json"
    if not ratings_path.exists():
        ratings_path = raw_dir / "team_ratings.json"

    stats_path = processed_dir / "team_stats.json"
    if not stats_path.exists():
        stats_path = raw_dir / "team_stats.json"

    ratings = load_data(ratings_path)
    if ratings.empty:
        logger.error("team_ratings.json пуст — кластеризация невозможна")
        return []

    ratings = ratings[ratings["season"].astype(str) == season].copy()
    if ratings.empty:
        logger.error("Нет рейтингов для сезона %s", season)
        return []

    stats = load_data(stats_path)
    if not stats.empty:
        stats = stats[stats["season"].astype(str) == season].copy()
        stats = stats.rename(
            columns={
                "Performance_Gls": "goals",
                "Poss_": "possession",
                "Age_": "age",
            }
        )
        keep = [
            column
            for column in ("team", "goals", "possession", "age")
            if column in stats.columns
        ]
        stats = stats[keep].drop_duplicates(subset=["team"])
        ratings = ratings.merge(stats, on="team", how="left")

    teams = []
    for _, row in ratings.iterrows():
        teams.append(
            {
                "name": row["team"],
                "league": row.get("league"),
                "overall": _to_float(row.get("overall")),
                "attack": _to_float(row.get("attack")),
                "midfield": _to_float(row.get("midfield")),
                "defence": _to_float(row.get("defence")),
                "goals": _to_float(row.get("goals")),
                "possession": _to_float(row.get("possession")),
                "age": _to_float(row.get("age")),
            }
        )
    return teams


def build_clusters(
    season=None,
    n_clusters: int = 3,
    random_state: int = 42,
) -> Tuple[Dict[str, List[Dict]], KMeansClustering]:
    """Кластеризует команды сезона и сортирует их по силе."""
    teams = load_cluster_teams(season)
    if len(teams) < n_clusters:
        raise ValueError(
            f"Мало данных для {n_clusters} кластеров: найдено {len(teams)} команд"
        )

    model = KMeansClustering(
        metrics=CLUSTER_METRICS,
        n_clusters=n_clusters,
        random_state=random_state,
    )
    model.fit(teams)
    clusters = model.cluster_teams(teams)

    for name, group in clusters.items():
        group.sort(key=lambda team: team["overall"], reverse=True)
        clusters[name] = group

    return clusters, model
