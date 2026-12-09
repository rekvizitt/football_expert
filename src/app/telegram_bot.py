import datetime
import json
import math
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fuzzywuzzy import process
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from telegram.helpers import escape

from src.api import FootballExpertApi
from src.app.league_meta import league_info
from src.data.odds import fair_odds, odds_for_match
from src.logger import logger

api = FootballExpertApi()

PAGE_SIZE = 5
_TEAMS_BY_LEAGUE = None

PREDICT_STEP1_TEXT = (
    "🔮 <b>Прогноз матча</b>\n\n"
    "Шаг 1 из 2 — выберите лигу <b>первой</b> команды:"
)


# --------------------------------------------------------------------------- #
# Вспомогательные функции
# --------------------------------------------------------------------------- #
def teams_by_league():
    global _TEAMS_BY_LEAGUE
    if _TEAMS_BY_LEAGUE is None:
        mapping = api.create_team_league_dict(season=api.predict_season)
        grouped = {}
        for team, league in mapping.items():
            grouped.setdefault(league, []).append(team)
        for league in grouped:
            grouped[league].sort()
        _TEAMS_BY_LEAGUE = grouped
    return _TEAMS_BY_LEAGUE


def team_league(team: str):
    for league, teams in teams_by_league().items():
        if team in teams:
            return league
    return None


def league_label(league) -> str:
    if not league:
        return ""
    info = league_info(league)
    return f"{info['flag']} {info['country']} · {info['name']}"


def bar(probability: float, width: int = 10) -> str:
    filled = max(0, min(width, round(probability * width)))
    return "▓" * filled + "░" * (width - filled)


def main_menu_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🔮 Прогноз", callback_data="menu:predict"),
                InlineKeyboardButton("📅 Матчи", callback_data="menu:matches"),
            ],
            [
                InlineKeyboardButton("🏆 Лиги", callback_data="menu:leagues"),
                InlineKeyboardButton("📊 Метрики", callback_data="menu:metrics"),
            ],
        ]
    )


def prediction_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton("🔮 Ещё прогноз", callback_data="menu:predict")],
            [InlineKeyboardButton("🏠 В меню", callback_data="menu:main")],
        ]
    )


def league_keyboard(leagues, prefix: str, back_callback: str = None) -> InlineKeyboardMarkup:
    rows = []
    for index, league in enumerate(leagues):
        info = league_info(league)
        rows.append(
            [
                InlineKeyboardButton(
                    f"{info['flag']} {info['country']} · {info['name']}",
                    callback_data=f"{prefix}:{index}",
                )
            ]
        )
    if back_callback:
        rows.append(
            [InlineKeyboardButton("◀️ Назад", callback_data=back_callback)]
        )
    rows.append([InlineKeyboardButton("🏠 В меню", callback_data="menu:main")])
    return InlineKeyboardMarkup(rows)


def team_keyboard(
    teams,
    action_prefix: str,
    page_prefix: str,
    page: int,
    back_callback: str = None,
    search_callback: str = None,
) -> InlineKeyboardMarkup:
    total_pages = max(1, math.ceil(len(teams) / PAGE_SIZE))
    page = max(0, min(page, total_pages - 1))
    start = page * PAGE_SIZE
    chunk = teams[start:start + PAGE_SIZE]

    rows = [
        [
            InlineKeyboardButton(
                team,
                callback_data=f"{action_prefix}:{start + offset}",
            )
        ]
        for offset, team in enumerate(chunk)
    ]

    nav = []
    if page > 0:
        nav.append(
            InlineKeyboardButton(
                "◀️", callback_data=f"{page_prefix}:{page - 1}"
            )
        )
    if page < total_pages - 1:
        nav.append(
            InlineKeyboardButton(
                "▶️", callback_data=f"{page_prefix}:{page + 1}"
            )
        )
    if nav:
        rows.append(nav)

    if search_callback:
        rows.append(
            [
                InlineKeyboardButton(
                    "🔍 Поиск по названию", callback_data=search_callback
                )
            ]
        )
    if back_callback:
        rows.append(
            [InlineKeyboardButton("◀️ Назад", callback_data=back_callback)]
        )
    rows.append([InlineKeyboardButton("🏠 В меню", callback_data="menu:main")])
    return InlineKeyboardMarkup(rows)


def search_teams(query: str, limit: int = 8):
    """Ищет команды по подстроке, затем по нечёткому совпадению."""
    normalized = (query or "").strip().lower().replace("ё", "е")
    if not normalized:
        return []

    all_teams = sorted(
        (team for teams in teams_by_league().values() for team in teams),
        key=lambda name: name.lower(),
    )

    substring = [
        team for team in all_teams if normalized in team.lower().replace("ё", "е")
    ]
    if substring:
        return substring[:limit]

    matches = process.extract(normalized, all_teams, limit=limit)
    return [team for team, score in matches if score >= 55]


def search_results_keyboard(results, side: str) -> InlineKeyboardMarkup:
    rows = []
    for index, team in enumerate(results):
        league = team_league(team)
        label = league_label(league)
        flag = label.split(" ")[0] if label else ""
        rows.append(
            [
                InlineKeyboardButton(
                    f"{flag} {team}".strip(),
                    callback_data=f"pred_pick:{index}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                "◀️ Назад",
                callback_data=f"pred_search_back:{side}",
            )
        ]
    )
    rows.append([InlineKeyboardButton("🏠 В меню", callback_data="menu:main")])
    return InlineKeyboardMarkup(rows)


def metrics_text() -> str:
    metrics_files = {
        "Gradient Boosting": "gradient_boosting_metrics.json",
        "Logistic Regression": "logistic_regression_metrics.json",
        "Random Forest": "random_forest_metrics.json",
        "XGBoost": "xgboost_metrics.json",
    }
    lines = ["<b>📊 Метрики моделей</b>", "train 24/25 → test 25/26", ""]
    for model, filename in metrics_files.items():
        try:
            with open(f"{api.metrics_dir}/{filename}", "r") as handle:
                metrics = json.load(handle)
            lines.append(f"<b>{model}</b>")
            lines.append(f"  accuracy: <code>{metrics.get('accuracy', 0):.3f}</code>")
            lines.append(f"  F1: <code>{metrics.get('f1', 0):.3f}</code>")
            lines.append(f"  ROC-AUC: <code>{metrics.get('roc_auc', 0):.3f}</code>")
            if metrics.get("log_loss") is not None:
                lines.append(
                    f"  log-loss: <code>{metrics['log_loss']:.3f}</code>"
                )
            if metrics.get("brier") is not None:
                brier = f"{metrics['brier']:.3f}"
                if metrics.get("brier_raw") is not None:
                    brier += f" (было {metrics['brier_raw']:.3f})"
                lines.append(f"  Brier: <code>{brier}</code>")
            if metrics.get("calibration"):
                lines.append(
                    f"  калибровка: <code>{escape(str(metrics['calibration']))}</code>"
                )
            lines.append("")
        except FileNotFoundError:
            lines.append(f"❌ <b>{model}</b>: метрики не найдены")
            lines.append("")

    lines.append(
        "Для сравнения: у «равномерного» прогноза log-loss ≈ 1.099, Brier ≈ 0.667."
    )
    return "\n".join(lines)


def find_league(home_team: str, away_team: str):
    matches = api.upcoming_matches
    if matches is None or matches.empty:
        return None
    row = matches[
        (matches["home_team"] == home_team) & (matches["away_team"] == away_team)
    ]
    if row.empty:
        return None
    return row.iloc[0].get("league")


async def format_prediction(home_team: str, away_team: str, date=None) -> str:
    if home_team == away_team:
        return (
            "❌ Для прогноза нужны две разные команды. "
            "Выберите соперника ещё раз."
        )

    scheduled = date is not None
    if date is None:
        matches = api.upcoming_matches
        if matches is not None and not matches.empty:
            row = matches[
                (matches["home_team"] == home_team)
                & (matches["away_team"] == away_team)
            ]
            if not row.empty:
                date = row.iloc[0]["date"]
                scheduled = True

    match_date = pd.to_datetime(date).date() if date else datetime.date.today()
    if not scheduled:
        # Пары нет в календаре: берём их последний завершённый матч,
        # иначе у коэффициентов и формы будет «сегодня».
        fallback = api.get_match_date_or_today(home_team, away_team)
        match_date = pd.to_datetime(fallback).date()
    try:
        match_result = api.get_match_data(home_team, away_team, match_date)
    except Exception as e:
        logger.exception("Prediction failed")
        return f"❌ Не удалось построить прогноз: {escape(str(e))}"

    if match_result is None:
        return (
            f"❌ Не удалось получить данные для матча "
            f"<b>{escape(home_team)}</b> — <b>{escape(away_team)}</b>.\n"
            "Возможно, у одной из команд ещё нет матчей в текущем сезоне."
        )
    match_data, encoded = match_result

    results = api.predictor.predict_and_determine_winner(encoded)
    probabilities = results["combined_probabilities"]
    p_home = probabilities["home_win"]
    p_draw = probabilities["draw"]
    p_away = probabilities["away_win"]

    home_attack = match_data["home_goals_last_5"].iloc[0] / 5
    away_attack = match_data["away_goals_last_5"].iloc[0] / 5
    home_defence = match_data["home_conceded_goals_last_5"].iloc[0] / 5
    away_defence = match_data["away_conceded_goals_last_5"].iloc[0] / 5
    poisson = api.predictor.poisson_distribution(
        (home_attack + away_defence) / 2,
        (away_attack + home_defence) / 2,
    )
    top_scores = sorted(poisson.items(), key=lambda item: item[1], reverse=True)[:3]

    home_display = escape(home_team)
    away_display = escape(away_team)
    winner = results["winner"]
    if winner == "Победа хозяев":
        winner_display = home_display
    elif winner == "Победа гостей":
        winner_display = away_display
    else:
        winner_display = "Ничья"

    league = find_league(home_team, away_team)
    if league:
        header_league = f"{league_label(league)}\n"
    else:
        home_league = team_league(home_team)
        away_league = team_league(away_team)
        if home_league and away_league and home_league != away_league:
            header_league = (
                f"{league_label(home_league)}\n"
                f"↔ {league_label(away_league)}\n"
            )
        elif home_league:
            header_league = f"{league_label(home_league)}\n"
        else:
            header_league = ""

    if scheduled:
        date_line = f"<i>{match_date.strftime('%d.%m.%Y')}</i>"
    else:
        date_line = "<i>Нет в календаре — прогноз для выбранной пары</i>"

    lines = [
        f"🔮 <b>Прогноз матча</b>",
        header_league
        + f"<b>{home_display}</b> 🆚 <b>{away_display}</b>",
        date_line,
        "",
        f"🏠 {bar(p_home)} <b>{p_home:.0%}</b>  {home_display}",
        f"🤝 {bar(p_draw)} <b>{p_draw:.0%}</b>  Ничья",
        f"✈️ {bar(p_away)} <b>{p_away:.0%}</b>  {away_display}",
        "",
        f"🏆 <b>Наиболее вероятный исход:</b> {winner_display}",
        "",
        "🎯 <b>Топ-3 счёта:</b> "
        + ", ".join(
            f"{home}:{away} ({probability * 100:.1f}%)"
            for (home, away), probability in top_scores
        ),
        "<i>Счёт считается по последним 5 матчам и может отличаться от исхода.</i>",
        "",
    ]

    market = odds_for_match(
        home_team, away_team, match_date, season=api.predict_season
    )
    fair = [
        fair_odds(p_home),
        fair_odds(p_draw),
        fair_odds(p_away),
    ]
    home_played = int(match_data["home_matches_played"].iloc[0])
    away_played = int(match_data["away_matches_played"].iloc[0])
    low_history = min(home_played, away_played) < 3

    lines.append("💰 <b>Справедливые коэффициенты</b> (1 / вероятность)")
    lines.append(
        f"  🏠 <b>{fair[0]}</b> · 🤝 <b>{fair[1]}</b> · ✈️ <b>{fair[2]}</b>"
    )
    if market:
        lines.append(
            f"  🏦 {market['bookmaker']}: {market['odd_home']} / "
            f"{market['odd_draw']} / {market['odd_away']} "
            f"(маржа {market['overround'] * 100:.1f}%)"
        )
        if not low_history:
            outcomes = [
                ("Победа " + home_team, p_home, market["odd_home"]),
                ("Ничья", p_draw, market["odd_draw"]),
                ("Победа " + away_team, p_away, market["odd_away"]),
            ]
            best = max(outcomes, key=lambda item: item[1] * item[2])
            ev = best[1] * best[2] - 1
            lines.append(
                f"  value: {escape(best[0])} {ev * 100:+.1f}%"
            )
    if low_history:
        lines.append(
            "<i>У одной из команд меньше 3 матчей в топ-5 — "
            "коэффициенты и value ненадёжны.</i>"
        )

    lines.extend(["", "🤖 <b>Модели:</b>"])
    for model_name, prediction in results["predictions"].items():
        verdict = api.predictor.interpret_prediction(
            prediction, home_team, away_team
        )
        model_display = (
            "XGBoost"
            if model_name == "xgboost"
            else model_name.replace("_", " ").title()
        )
        lines.append(
            f"  • {escape(model_display)}: {escape(verdict)}"
        )

    lines.append("")
    lines.append(
        "<i>Прогноз основан на статистических моделях и имеет информационный характер.</i>"
    )
    return "\n".join(lines)


async def show_leagues(query) -> None:
    matches = api.upcoming_matches
    counts = (
        matches["league"].value_counts().to_dict()
        if matches is not None and not matches.empty
        else {}
    )
    lines = ["🏆 <b>Турниры</b>", ""]
    for league in api.leagues:
        info = league_info(league)
        lines.append(
            f"{info["flag"]} <b>{info["country"]} · {info["name"]}</b> — "
            f"{counts.get(league, 0)} матчей"
        )
    await query.edit_message_text(
        "\n".join(lines),
        parse_mode="HTML",
        reply_markup=main_menu_keyboard(),
    )


async def show_matches(query, league_index: int, page: int) -> None:
    league = api.leagues[league_index]
    info = league_info(league)
    matches = api.upcoming_matches
    if matches is None or matches.empty:
        await query.edit_message_text(
            "Нет предстоящих матчей.",
            reply_markup=main_menu_keyboard(),
        )
        return

    league_matches = matches[matches["league"] == league].sort_values("date")
    if league_matches.empty:
        await query.edit_message_text(
            f"{info["flag"]} <b>{info["name"]}</b>\nПока нет предстоящих матчей.",
            parse_mode="HTML",
            reply_markup=main_menu_keyboard(),
        )
        return

    total_pages = max(1, math.ceil(len(league_matches) / PAGE_SIZE))
    page = max(0, min(page, total_pages - 1))
    start = page * PAGE_SIZE
    chunk = league_matches.iloc[start:start + PAGE_SIZE]

    rows = []
    for index, match in chunk.iterrows():
        date = pd.to_datetime(match["date"]).strftime("%d.%m")
        rows.append(
            [
                InlineKeyboardButton(
                    f"{match['home_team']} — {match['away_team']} ({date})",
                    callback_data=f"match:{index}",
                )
            ]
        )

    nav = []
    if page > 0:
        nav.append(
            InlineKeyboardButton(
                "◀️",
                callback_data=f"matches_league:{league_index}:{page - 1}",
            )
        )
    if page < total_pages - 1:
        nav.append(
            InlineKeyboardButton(
                "▶️",
                callback_data=f"matches_league:{league_index}:{page + 1}",
            )
        )
    if nav:
        rows.append(nav)
    rows.append([InlineKeyboardButton("🏠 В меню", callback_data="menu:main")])

    await query.edit_message_text(
        f"{info["flag"]} <b>{info["country"]} · {info["name"]}</b>\n"
        f"Страница {page + 1} из {total_pages}. Выберите матч:",
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(rows),
    )


# --------------------------------------------------------------------------- #
# Команды
# --------------------------------------------------------------------------- #
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    context.user_data.pop("pred_search", None)
    context.user_data.pop("pred_results", None)
    context.user_data.pop("pred", None)
    await update.message.reply_html(
        f"Привет, {user.mention_html()}! 👋\n\n"
        "Я предсказываю исходы футбольных матчей топ-5 лиг и еврокубков.\n"
        "Выбери действие кнопкой ниже.",
        reply_markup=main_menu_keyboard(),
    )


async def matches_command(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_html(
        "📅 Выберите турнир:",
        reply_markup=league_keyboard(api.leagues, "matches_league"),
    )


async def leagues_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    matches = api.upcoming_matches
    counts = (
        matches["league"].value_counts().to_dict()
        if matches is not None and not matches.empty
        else {}
    )
    lines = ["🏆 <b>Турниры</b>", ""]
    for league in api.leagues:
        info = league_info(league)
        lines.append(
            f"{info["flag"]} <b>{info["country"]} · {info["name"]}</b> — "
            f"{counts.get(league, 0)} матчей"
        )
    await update.message.reply_html(
        "\n".join(lines),
        reply_markup=main_menu_keyboard(),
    )


async def metrics_command(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_html(
        metrics_text(),
        reply_markup=main_menu_keyboard(),
    )


async def help_command(update: Update, _: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_html(
        "<b>Как пользоваться</b>\n\n"
        "• «🔮 Прогноз» — шаг 1: лига первой команды, шаг 2: лига второй.\n"
        "  Команды могут быть из разных лиг и стран.\n"
        "• «🔍 Поиск по названию» — написать часть имени вместо листания.\n"
        "• «📅 Матчи» — ближайшие матчи по турнирам.\n"
        "• «🏆 Лиги» — список турниров.\n"
        "• «📊 Метрики» — качество моделей.\n\n"
        "В карточке прогноза есть справедливые коэффициенты (1 / вероятность)\n"
        "и value, если есть коэффициенты букмекера.\n\n"
        "Можно и текстом: <code>/predict Liverpool Leeds</code> "
        "или <code>/predict Liverpool vs Leeds</code>.\n"
        "Отменить выбор — /cancel.",
        reply_markup=main_menu_keyboard(),
    )


async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data.pop("pred_search", None)
    context.user_data.pop("pred_results", None)
    context.user_data.pop("pred", None)
    await update.message.reply_html(
        "Отменено. Выберите действие:",
        reply_markup=main_menu_keyboard(),
    )


async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = context.args
    if not args:
        context.user_data.pop("pred", None)
        await update.message.reply_html(
            PREDICT_STEP1_TEXT,
            reply_markup=league_keyboard(
                api.domestic_leagues, "pred_home_league"
            ),
        )
        return

    text = " ".join(args)
    home = away = None
    for separator in (" vs ", " - ", " — ", " – ", ":"):
        if separator in text:
            left, right = text.split(separator, 1)
            home = api.find_team_name(left.strip())
            away = api.find_team_name(right.strip())
            break

    if home is None or away is None:
        # Пробуем все варианты разбиения по словам.
        for index in range(1, len(args)):
            left = api.find_team_name(" ".join(args[:index]))
            right = api.find_team_name(" ".join(args[index:]))
            if left and right:
                home, away = left, right
                break

    if not home or not away:
        await update.message.reply_text(
            "Не нашёл команды. Пример: /predict Liverpool Leeds "
            "или /predict Liverpool vs Leeds."
        )
        return

    if home == away:
        await update.message.reply_text(
            f"Это одна и та же команда — {home}. "
            "Для прогноза нужны две разные команды."
        )
        return

    await update.message.reply_chat_action("typing")
    text = await format_prediction(home, away)
    await update.message.reply_html(
        text,
        reply_markup=prediction_keyboard(),
        disable_web_page_preview=True,
    )


# --------------------------------------------------------------------------- #
# Шаги мастера
# --------------------------------------------------------------------------- #
async def show_away_leagues(query, context) -> None:
    state = context.user_data.get("pred", {})
    home = state.get("home")
    await query.edit_message_text(
        f"✅ Первая команда: <b>{escape(home or '')}</b>\n"
        f"{league_label(state.get('home_league'))}\n\n"
        "Шаг 2 из 2 — выберите лигу <b>второй</b> команды.\n"
        "Она может быть из любой лиги, даже другой страны.",
        parse_mode="HTML",
        reply_markup=league_keyboard(
            api.domestic_leagues,
            "pred_away_league",
            back_callback="pred_start",
        ),
    )


async def show_prediction(query, home: str, away: str) -> None:
    await query.answer("Считаю прогноз…")
    text = await format_prediction(home, away)
    await query.edit_message_text(
        text,
        parse_mode="HTML",
        reply_markup=prediction_keyboard(),
    )


async def ask_team_search(query, context, side: str) -> None:
    context.user_data["pred_search"] = side
    context.user_data.pop("pred_results", None)
    label = "первой" if side == "home" else "второй"
    back = "pred_start" if side == "home" else "pred_step2"
    await query.edit_message_text(
        f"🔍 <b>Поиск команды</b>\n\n"
        f"Напишите название {label} команды — можно часть:\n"
        "<i>барселона, bayern, манчестер</i>",
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(
            [
                [InlineKeyboardButton("◀️ Назад", callback_data=back)],
                [InlineKeyboardButton("🏠 В меню", callback_data="menu:main")],
            ]
        ),
    )


async def search_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    side = context.user_data.get("pred_search")
    if not side:
        return

    query_text = (update.message.text or "").strip()
    results = search_teams(query_text)

    if side == "away":
        home = (context.user_data.get("pred") or {}).get("home")
        if home:
            results = [team for team in results if team != home]

    if not results:
        await update.message.reply_html(
            "Ничего не нашёл. Попробуйте другое написание или /cancel."
        )
        return

    context.user_data["pred_results"] = results
    await update.message.reply_html(
        f"Найдено команд: <b>{len(results)}</b>. Выберите нужную:",
        reply_markup=search_results_keyboard(results, side),
    )


# --------------------------------------------------------------------------- #
# Callback-кнопки
# --------------------------------------------------------------------------- #
async def button_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    data = query.data or ""
    parts = data.split(":")
    action = parts[0]

    if action == "menu":
        sub = parts[1] if len(parts) > 1 else "main"
        if sub == "main":
            await query.edit_message_text(
                "🏠 <b>Главное меню</b>\nВыбери действие:",
                parse_mode="HTML",
                reply_markup=main_menu_keyboard(),
            )
        elif sub == "predict":
            context.user_data.pop("pred", None)
            await query.edit_message_text(
                PREDICT_STEP1_TEXT,
                parse_mode="HTML",
                reply_markup=league_keyboard(
                    api.domestic_leagues, "pred_home_league"
                ),
            )
        elif sub == "matches":
            await query.edit_message_text(
                "📅 Выберите турнир:",
                reply_markup=league_keyboard(api.leagues, "matches_league"),
            )
        elif sub == "leagues":
            await show_leagues(query)
        elif sub == "metrics":
            await query.edit_message_text(
                metrics_text(),
                parse_mode="HTML",
                reply_markup=main_menu_keyboard(),
            )
        await query.answer()
        return

    if action == "pred_start":
        context.user_data.pop("pred", None)
        await query.edit_message_text(
            PREDICT_STEP1_TEXT,
            parse_mode="HTML",
            reply_markup=league_keyboard(
                api.domestic_leagues, "pred_home_league"
            ),
        )
        await query.answer()
        return

    if action == "pred_home_league":
        league_index = int(parts[1])
        league = api.domestic_leagues[league_index]
        context.user_data["pred"] = {"home_league": league}
        teams = teams_by_league().get(league, [])
        await query.edit_message_text(
            f"{league_label(league)}\n"
            "Выберите <b>первую</b> команду:",
            parse_mode="HTML",
            reply_markup=team_keyboard(
                teams,
                "pred_home",
                "pred_home_page",
                0,
                back_callback="pred_start",
                search_callback="pred_search:home",
            ),
        )
        await query.answer()
        return

    if action == "pred_home_page":
        page = int(parts[1])
        state = context.user_data.get("pred", {})
        league = state.get("home_league")
        teams = teams_by_league().get(league, [])
        await query.edit_message_text(
            f"{league_label(league)}\n"
            "Выберите <b>первую</b> команду:",
            parse_mode="HTML",
            reply_markup=team_keyboard(
                teams,
                "pred_home",
                "pred_home_page",
                page,
                back_callback="pred_start",
                search_callback="pred_search:home",
            ),
        )
        await query.answer()
        return

    if action == "pred_home":
        index = int(parts[1])
        state = context.user_data.get("pred", {})
        teams = teams_by_league().get(state.get("home_league"), [])
        if index >= len(teams):
            await query.answer("Команда не найдена", show_alert=True)
            return
        home = teams[index]
        state["home"] = home
        context.user_data["pred"] = state
        await show_away_leagues(query, context)
        await query.answer()
        return

    if action == "pred_step2":
        state = context.user_data.get("pred", {})
        home = state.get("home")
        if not home:
            await query.edit_message_text(
                PREDICT_STEP1_TEXT,
                parse_mode="HTML",
                reply_markup=league_keyboard(
                    api.domestic_leagues, "pred_home_league"
                ),
            )
            await query.answer()
            return
        await show_away_leagues(query, context)
        await query.answer()
        return

    if action == "pred_away_league":
        league_index = int(parts[1])
        league = api.domestic_leagues[league_index]
        state = context.user_data.get("pred", {})
        home = state.get("home")
        if not home:
            await query.answer("Сначала выберите первую команду", show_alert=True)
            return
        state["away_league"] = league
        context.user_data["pred"] = state
        teams = [
            team for team in teams_by_league().get(league, []) if team != home
        ]
        await query.edit_message_text(
            f"Первая: <b>{escape(home)}</b>\n"
            f"{league_label(league)}\n\n"
            "Выберите <b>вторую</b> команду:",
            parse_mode="HTML",
            reply_markup=team_keyboard(
                teams,
                "pred_away",
                "pred_away_page",
                0,
                back_callback="pred_step2",
                search_callback="pred_search:away",
            ),
        )
        await query.answer()
        return

    if action == "pred_away_page":
        page = int(parts[1])
        state = context.user_data.get("pred", {})
        home = state.get("home")
        teams = [
            team
            for team in teams_by_league().get(state.get("away_league"), [])
            if team != home
        ]
        await query.edit_message_text(
            f"Первая: <b>{escape(home or '')}</b>\n"
            f"{league_label(state.get('away_league'))}\n\n"
            "Выберите <b>вторую</b> команду:",
            parse_mode="HTML",
            reply_markup=team_keyboard(
                teams,
                "pred_away",
                "pred_away_page",
                page,
                back_callback="pred_step2",
                search_callback="pred_search:away",
            ),
        )
        await query.answer()
        return

    if action == "pred_away":
        index = int(parts[1])
        state = context.user_data.get("pred", {})
        home = state.get("home")
        teams = [
            team
            for team in teams_by_league().get(state.get("away_league"), [])
            if team != home
        ]
        if not home or index >= len(teams):
            await query.answer("Команда не найдена", show_alert=True)
            return
        away = teams[index]
        await show_prediction(query, home, away)
        return

    if action == "pred_search":
        side = parts[1] if len(parts) > 1 else "home"
        await ask_team_search(query, context, side)
        await query.answer()
        return

    if action == "pred_search_back":
        side = parts[1] if len(parts) > 1 else "home"
        context.user_data.pop("pred_search", None)
        context.user_data.pop("pred_results", None)
        if side == "home":
            await query.edit_message_text(
                PREDICT_STEP1_TEXT,
                parse_mode="HTML",
                reply_markup=league_keyboard(
                    api.domestic_leagues, "pred_home_league"
                ),
            )
        else:
            await show_away_leagues(query, context)
        await query.answer()
        return

    if action == "pred_pick":
        index = int(parts[1])
        results = context.user_data.get("pred_results") or []
        side = context.user_data.get("pred_search")
        if not results or side is None or index >= len(results):
            await query.answer(
                "Результат устарел, повторите поиск", show_alert=True
            )
            return

        team = results[index]
        context.user_data.pop("pred_search", None)
        context.user_data.pop("pred_results", None)
        state = context.user_data.get("pred", {})

        if side == "home":
            state["home"] = team
            if not state.get("home_league"):
                state["home_league"] = team_league(team)
            context.user_data["pred"] = state
            await show_away_leagues(query, context)
            await query.answer()
        else:
            home = state.get("home")
            if not home:
                await query.answer(
                    "Сначала выберите первую команду", show_alert=True
                )
                return
            if team == home:
                await query.answer(
                    "Это та же команда. Выберите другую.", show_alert=True
                )
                return
            await show_prediction(query, home, team)
        return

    if action == "matches_league":
        league_index = int(parts[1])
        page = int(parts[2]) if len(parts) > 2 else 0
        await show_matches(query, league_index, page)
        await query.answer()
        return

    if action == "match":
        index = int(parts[1])
        matches = api.upcoming_matches
        if matches is None or index not in matches.index:
            await query.answer("Матч не найден", show_alert=True)
            return
        match = matches.loc[index]
        await query.answer("Считаю прогноз…")
        text = await format_prediction(
            match["home_team"], match["away_team"], match["date"]
        )
        await query.edit_message_text(
            text,
            parse_mode="HTML",
            reply_markup=prediction_keyboard(),
        )
        return

    await query.answer()


# --------------------------------------------------------------------------- #
# Запуск
# --------------------------------------------------------------------------- #
async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Exception while handling an update:", exc_info=context.error)
    if update and hasattr(update, "message") and update.message:
        await update.message.reply_text(
            "Произошла ошибка. Попробуйте ещё раз или вернитесь в меню /start."
        )
    elif update and hasattr(update, "callback_query") and update.callback_query:
        await update.callback_query.answer(
            "Произошла ошибка. Попробуйте ещё раз.", show_alert=True
        )


def main() -> None:
    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN не задан. "
            "Скопируй .env.example в .env и укажи токен от @BotFather."
        )

    application = Application.builder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("leagues", leagues_command))
    application.add_handler(CommandHandler("matches", matches_command))
    application.add_handler(CommandHandler("predict", predict_command))
    application.add_handler(CommandHandler("metrics", metrics_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("cancel", cancel_command))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, search_message)
    )
    application.add_handler(CallbackQueryHandler(button_handler))
    application.add_error_handler(error_handler)

    logger.info("Starting the bot...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
