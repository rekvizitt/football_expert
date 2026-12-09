"""Метаданные лиг для отображения в UI."""

LEAGUE_META = {
    "ENG-Premier League": {
        "name": "Премьер-лига",
        "country": "Англия",
        "flag": "🇬🇧",
        "accent": "purple",
    },
    "ESP-La Liga": {
        "name": "Ла Лига",
        "country": "Испания",
        "flag": "🇪🇸",
        "accent": "orange",
    },
    "ITA-Serie A": {
        "name": "Серия А",
        "country": "Италия",
        "flag": "🇮🇹",
        "accent": "green",
    },
    "GER-Bundesliga": {
        "name": "Бундеслига",
        "country": "Германия",
        "flag": "🇩🇪",
        "accent": "red",
    },
    "FRA-Ligue 1": {
        "name": "Лига 1",
        "country": "Франция",
        "flag": "🇫🇷",
        "accent": "blue",
    },
    "UEFA-Champions League": {
        "name": "Лига чемпионов",
        "country": "Европа",
        "flag": "🇪🇺",
        "accent": "indigo",
    },
    "UEFA-Europa League": {
        "name": "Лига Европы",
        "country": "Европа",
        "flag": "🇪🇺",
        "accent": "amber",
    },
    "UEFA-Conference League": {
        "name": "Лига конференций",
        "country": "Европа",
        "flag": "🇪🇺",
        "accent": "lime",
    },
}


def league_info(league: str) -> dict:
    return LEAGUE_META.get(
        league,
        {"name": league, "country": "", "flag": "⚽", "accent": "slate"},
    )
