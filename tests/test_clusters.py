from src.database.clustering import KMeansClustering


def _teams():
    return [
        {"name": "Elite A", "overall": 90, "attack": 91, "defence": 89},
        {"name": "Elite B", "overall": 88, "attack": 90, "defence": 86},
        {"name": "Mid A", "overall": 78, "attack": 78, "defence": 78},
        {"name": "Mid B", "overall": 76, "attack": 75, "defence": 77},
        {"name": "Low A", "overall": 65, "attack": 64, "defence": 66},
        {"name": "Low B", "overall": 63, "attack": 62, "defence": 64},
    ]

def test_clusters_are_ordered_by_strength():
    teams = _teams()
    model = KMeansClustering(
        metrics=["overall", "attack", "defence"],
        n_clusters=3,
        random_state=42,
    )
    model.fit(teams)
    clusters = model.cluster_teams(teams)

    assert set(clusters) == {"best", "middle", "worst"}
    assert {team["name"] for group in clusters.values() for team in group} == {
        team["name"] for team in teams
    }
    assert clusters["best"][0]["overall"] >= clusters["middle"][0]["overall"]
    assert clusters["middle"][0]["overall"] >= clusters["worst"][0]["overall"]


def test_same_seed_gives_same_result():
    teams = _teams()

    def labels(seed):
        model = KMeansClustering(
            metrics=["overall", "attack", "defence"],
            n_clusters=3,
            random_state=seed,
        )
        model.fit(teams)
        clusters = model.cluster_teams(teams)
        return {
            name: sorted(team["name"] for team in group)
            for name, group in clusters.items()
        }

    assert labels(7) == labels(7)


def test_cluster_teams_supports_any_k():
    from src.data.team_clusters import cluster_teams, silhouette_score

    teams = _teams()
    for k in (2, 3):
        levels, _ = cluster_teams(teams, n_clusters=k)
        assert len(levels) == k
        assert levels[0]["mean_overall"] >= levels[-1]["mean_overall"]
        assert {team["name"] for level in levels for team in level["teams"]} == {
            team["name"] for team in teams
        }

        score = silhouette_score(teams, levels)
        assert score is not None
        assert -1.0 <= score <= 1.0
