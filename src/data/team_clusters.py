"""Кластеризация команд по данным рейтингов и статистики.

K-means реализован вручную в ``src.database.clustering`` — здесь только
подготовка признаков, оценка качества и подписи кластеров.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.config import ConfigManager
from src.data.utils import load_data
from src.database.clustering import KMeansClustering
from src.logger import logger

# Все признаки в одной шкале (0–100), поэтому нормализация не нужна.
CLUSTER_METRICS = ["overall", "attack", "defence"]
CLUSTER_STYLES = ["emerald", "sky", "amber", "orange", "rose"]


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


def _rank_label(rank: int, total: int) -> str:
    if total == 2:
        return ["Сильные команды", "Слабые команды"][rank - 1]
    if total == 3:
        return ["Лучшие команды", "Средние команды", "Слабейшие команды"][rank - 1]
    if rank == 1:
        return "Уровень 1 · сильнейшие"
    if rank == total:
        return f"Уровень {rank} · слабейшие"
    return f"Уровень {rank}"


def _style_for(rank: int, total: int) -> str:
    if total <= len(CLUSTER_STYLES):
        if total == 3:
            return CLUSTER_STYLES[[0, 2, 4][rank - 1]]
        if total == 2:
            return CLUSTER_STYLES[[0, 4][rank - 1]]
        return CLUSTER_STYLES[rank - 1]
    return CLUSTER_STYLES[min(rank - 1, len(CLUSTER_STYLES) - 1)]


def cluster_teams(
    teams: List[Dict],
    n_clusters: int = 3,
    random_state: int = 42,
) -> Tuple[List[Dict], KMeansClustering]:
    """Кластеризует команды и возвращает уровни от сильнейшего к слабейшему."""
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
    groups = model.cluster_groups(teams)

    levels = []
    for rank, group in enumerate(groups, start=1):
        group = sorted(group, key=lambda team: team["overall"], reverse=True)
        mean_overall = (
            sum(team["overall"] for team in group) / len(group) if group else 0.0
        )
        levels.append(
            {
                "rank": rank,
                "label": _rank_label(rank, n_clusters),
                "style": _style_for(rank, n_clusters),
                "teams": group,
                "mean_overall": round(mean_overall, 1),
            }
        )
    return levels, model


def build_clusters(
    season=None,
    n_clusters: int = 3,
    random_state: int = 42,
) -> Tuple[List[Dict], KMeansClustering]:
    """Загружает команды сезона и кластеризует их."""
    teams = load_cluster_teams(season)
    if not teams:
        raise ValueError("Нет данных о командах за текущий сезон")
    return cluster_teams(teams, n_clusters=n_clusters, random_state=random_state)


def silhouette_score(
    teams: List[Dict],
    levels: List[Dict],
    metrics: Optional[List[str]] = None,
) -> Optional[float]:
    """Средний silhouette score: насколько кластеры плотные и разделённые.

    Считается вручную: для каждой команды a — среднее расстояние до своих,
    b — до ближайшего чужого кластера; s = (b - a) / max(a, b).
    """
    metrics = metrics or CLUSTER_METRICS
    points = {
        team["name"]: [float(team[metric]) for metric in metrics]
        for team in teams
    }
    labels = {}
    for level in levels:
        for team in level["teams"]:
            labels[team["name"]] = level["rank"]

    names = list(points)
    if len(names) < 2 or len(set(labels.values())) < 2:
        return None

    def distance(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

    scores = []
    for name in names:
        own = [n for n in names if n != name and labels[n] == labels[name]]
        if not own:
            continue
        a = sum(distance(points[name], points[n]) for n in own) / len(own)

        b = None
        for label in set(labels.values()):
            if label == labels[name]:
                continue
            other = [n for n in names if labels[n] == label]
            if not other:
                continue
            mean = sum(distance(points[name], points[n]) for n in other) / len(other)
            b = mean if b is None else min(b, mean)

        if b is None:
            continue
        denominator = max(a, b)
        scores.append((b - a) / denominator if denominator else 0.0)

    return round(sum(scores) / len(scores), 3) if scores else None


def evaluate_k(
    teams: List[Dict],
    ks=(2, 3, 4, 5),
    random_state: int = 42,
) -> Dict[int, Optional[float]]:
    """Silhouette score для разных чисел кластеров."""
    results = {}
    for k in ks:
        try:
            levels, _ = cluster_teams(teams, n_clusters=k, random_state=random_state)
            results[k] = silhouette_score(teams, levels)
        except ValueError:
            results[k] = None
    return results
