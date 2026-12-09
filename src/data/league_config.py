"""Регистрация еврокубков в словаре лиг soccerdata.

FBref поддерживает Лигу чемпионов, Лигу Европы и Лигу конференций, но
``soccerdata`` не включает их в стандартный ``LEAGUE_DICT``. Добавляем
канонические ID и source-названия FBref.
"""

import soccerdata as sd
from soccerdata import _config

EUROPEAN_LEAGUES = {
    "UEFA-Champions League": {
        "FBref": "UEFA Champions League",
        "season_start": "Sep",
        "season_end": "May",
    },
    "UEFA-Europa League": {
        "FBref": "UEFA Europa League",
        "season_start": "Sep",
        "season_end": "May",
    },
    "UEFA-Conference League": {
        "FBref": "UEFA Conference League",
        "season_start": "Sep",
        "season_end": "May",
    },
}


def register_european_leagues():
    _config.LEAGUE_DICT.update(EUROPEAN_LEAGUES)
    # Сбрасываем кэш, если он уже был построен.
    if hasattr(sd.FBref, "_all_leagues_dict"):
        del sd.FBref._all_leagues_dict


register_european_leagues()
