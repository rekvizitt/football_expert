import json
import math
import os
from pathlib import Path

import pandas as pd
from flask import Flask, request, render_template, redirect, url_for

from src.api import FootballExpertApi
from src.app.league_meta import LEAGUE_META, league_info
from src.data.odds import fair_odds, odds_for_match
from src.data.team_clusters import (
    CLUSTER_METRICS,
    cluster_teams,
    evaluate_k,
    load_cluster_teams,
)
from src.config import ConfigManager
from src.logger import logger
from src.database.db_manager import DataBaseManager

api = FootballExpertApi()

app = Flask(__name__)
database = DataBaseManager()


@app.context_processor
def inject_league_meta():
    return {"league_info": league_info, "league_meta": LEAGUE_META}


# Главная страница
@app.route('/')
def index():
    upcoming = api.upcoming_matches
    upcoming_count = 0 if upcoming is None else len(upcoming)
    next_matches = []
    if upcoming_count:
        upcoming = upcoming.copy()
        upcoming["date"] = pd.to_datetime(upcoming["date"], errors="coerce")
        upcoming = upcoming.sort_values("date").head(5)
        upcoming["date"] = upcoming["date"].dt.strftime("%d.%m")
        next_matches = upcoming.to_dict(orient="records")
    return render_template(
        "index.html",
        upcoming_count=upcoming_count,
        domestic_count=len(api.domestic_leagues),
        extra_count=len(api.extra_leagues),
        next_matches=next_matches,
    )

# Страница лиг
@app.route('/leagues', methods=['GET'])
def leagues_page():
    upcoming = api.upcoming_matches
    counts = (
        upcoming["league"].value_counts().to_dict()
        if upcoming is not None and not upcoming.empty
        else {}
    )
    return render_template(
        'leagues.html',
        domestic_leagues=api.domestic_leagues,
        extra_leagues=api.extra_leagues,
        league_counts=counts,
    )

# Страница матчей выбранной лиги
@app.route('/leagues/<league>', methods=['GET'])
def league_matches_page(league):
    upcoming = api.upcoming_matches
    if upcoming is None or upcoming.empty:
        return render_template('error.html', message="Нет предстоящих матчей"), 404
    matches = upcoming[upcoming['league'] == league]
    if matches.empty:
        return render_template('error.html', message="Нет предстоящих матчей"), 404
    matches = matches.copy()
    matches['date'] = pd.to_datetime(matches['date'], errors='coerce')
    matches = matches.sort_values('date').head(30)
    matches['date'] = matches['date'].dt.strftime('%d.%m.%Y')
    return render_template(
        'league_matches.html',
        league=league,
        matches=matches.to_dict(orient='records'),
    )

# Страница со всеми матчами
@app.route('/matches', methods=['GET'])
def matches_page():
    upcoming = api.upcoming_matches
    if upcoming is None or upcoming.empty:
        return render_template(
            'matches.html',
            matches=[],
            leagues=api.leagues,
            selected_league='',
            days='',
            page=1,
            total_pages=1,
            total=0,
        )

    matches = upcoming.copy()
    matches['date'] = pd.to_datetime(matches['date'], errors='coerce')

    selected_league = request.args.get('league', '')
    if selected_league:
        matches = matches[matches['league'] == selected_league]

    days = request.args.get('days', '')
    if days.isdigit():
        limit = pd.Timestamp.now().normalize() + pd.Timedelta(days=int(days))
        matches = matches[matches['date'] <= limit]

    matches = matches.sort_values('date')
    total = len(matches)
    per_page = 20
    total_pages = max(1, math.ceil(total / per_page))

    try:
        page = max(1, int(request.args.get('page', 1)))
    except ValueError:
        page = 1
    page = min(page, total_pages)

    start = (page - 1) * per_page
    page_matches = matches.iloc[start:start + per_page].copy()
    page_matches['date'] = page_matches['date'].dt.strftime('%d.%m.%Y')

    return render_template(
        'matches.html',
        matches=page_matches.to_dict(orient='records'),
        leagues=api.leagues,
        selected_league=selected_league,
        days=days,
        page=page,
        total_pages=total_pages,
        total=total,
    )

# Страница для предсказания результата любого матча
@app.route('/predict', methods=['GET', 'POST'])
def predict_page():
    if request.method == 'POST':
        home_team = request.form['home_team']
        away_team = request.form['away_team']
        return redirect(url_for('predict_match_page', home_team=home_team, away_team=away_team))
    leagues = api.domestic_leagues
    teams = api.create_team_league_dict(season=api.predict_season)
    return render_template('predict.html', leagues=leagues, teams=teams)

# Предсказание матча
@app.route('/predict_match/<home_team>/<away_team>', methods=['GET'])
def predict_match_page(home_team, away_team):

    if not home_team:
        return render_template('error.html', message=f"Команда дома '{home_team}' не найдена"), 400
    if not away_team:
        return render_template('error.html', message=f"Команда гостей '{away_team}' не найдена"), 400
    if home_team == away_team:
        return render_template(
            'error.html',
            message=(
                f"«{home_team}» выбрана дважды. Для прогноза нужны "
                "две разные команды."
            ),
        ), 400
    try:
        # Генерируем данные матча
        match_date = api.get_match_date_or_today(home_team, away_team)
        match_data, encoded_match_data = api.get_match_data(home_team, away_team, match_date)
        if match_data is None:
            return render_template('error.html', message=f"Не удалось сгенерировать данные для матча {home_team} vs {away_team}"), 400

        # Predict match results
        results = api.predictor.predict_and_determine_winner(encoded_match_data)
        combined_prediction_proba = results["combined_probabilities"]
        winner = results["winner"]

        # Ожидаемые голы: смесь атаки команды и обороны соперника.
        home_attack = match_data['home_goals_last_5'].iloc[0] / 5
        away_attack = match_data['away_goals_last_5'].iloc[0] / 5
        home_defence = match_data['home_conceded_goals_last_5'].iloc[0] / 5
        away_defence = match_data['away_conceded_goals_last_5'].iloc[0] / 5
        home_team_avg_goals = (home_attack + away_defence) / 2
        away_team_avg_goals = (away_attack + home_defence) / 2
        poisson_probabilities = api.predictor.poisson_distribution(home_team_avg_goals, away_team_avg_goals)

        top_scores = sorted(poisson_probabilities.items(), key=lambda x: x[1], reverse=True)[:5]

        league = None
        upcoming = api.upcoming_matches
        if upcoming is not None and not upcoming.empty:
            row = upcoming[
                (upcoming["home_team"] == home_team)
                & (upcoming["away_team"] == away_team)
            ]
            if not row.empty:
                league = row.iloc[0].get("league")

        odds = odds_for_match(
            home_team, away_team, match_date, season=api.predict_season
        )

        # Формируем ответ
        response = {
            "home_team": home_team,
            "away_team": away_team,
            "league": league,
            "match_date": pd.to_datetime(match_date).strftime('%d.%m.%Y'),
            "odds": odds,
            "predictions": {
                "home_win": float(combined_prediction_proba['home_win']),
                "draw": float(combined_prediction_proba['draw']),
                "away_win": float(combined_prediction_proba['away_win']),
            },
            "winner": winner,
            "model_predictions": {
                name: api.predictor.interpret_prediction(
                    prediction, home_team, away_team
                )
                for name, prediction in results["predictions"].items()
            },
            "top_scores": [
                {"score": f"{home}:{away}", "probability": float(probability)}
                for (home, away), probability in top_scores
            ],
            "fair_odds": {
                "home_win": fair_odds(float(combined_prediction_proba["home_win"])),
                "draw": fair_odds(float(combined_prediction_proba["draw"])),
                "away_win": fair_odds(float(combined_prediction_proba["away_win"])),
            },
            "history": {
                "home": int(match_data["home_matches_played"].iloc[0]),
                "away": int(match_data["away_matches_played"].iloc[0]),
            },
        }
        # Сохраняем предсказание в базу данных
        db_result = database.add_match_prediction(home_team, away_team, response)
        if not db_result['success']:
            logger.warning(f"Failed to save prediction to DB: {db_result.get('error')}")
        return render_template('predict_match.html', prediction=response)
    except Exception as e:
        logger.error(f"Error predicting match: {e}")
        return render_template('error.html', message="Ошибка при предсказании матча"), 500

# Страница с метриками моделей
@app.route('/metrics', methods=['GET'])
def metrics_page():
    metrics_files = {
        "Gradient Boosting": "gradient_boosting_metrics.json",
        "Logistic Regression": "logistic_regression_metrics.json",
        "Random Forest": "random_forest_metrics.json",
        "XGBoost": "xgboost_metrics.json",
    }
    metrics_data = {}
    for model, file in metrics_files.items():
        try:
            with open(f"{api.metrics_dir}/{file}", "r") as f:
                metrics = json.load(f)
                metrics_data[model] = {
                    "accuracy": metrics.get("accuracy", 0),
                    "f1_score": metrics.get("f1", 0),
                    "roc_auc": metrics.get("roc_auc", 0),
                    "log_loss": metrics.get("log_loss"),
                    "brier": metrics.get("brier"),
                    "log_loss_raw": metrics.get("log_loss_raw"),
                    "brier_raw": metrics.get("brier_raw"),
                    "calibration": metrics.get("calibration"),
                }
        except FileNotFoundError:
            metrics_data[model] = {"error": "Metrics not found"}
        except Exception as e:
            logger.error(f"Error loading metrics for {model}: {e}")
            metrics_data[model] = {"error": "Error loading metrics"}

    valid_metrics = {
        name: data for name, data in metrics_data.items() if "accuracy" in data
    }
    best_model = (
        max(valid_metrics, key=lambda name: valid_metrics[name]["accuracy"])
        if valid_metrics
        else None
    )
    return render_template(
        'metrics.html', metrics=metrics_data, best_model=best_model
    )

# Страница справки
@app.route('/help', methods=['GET'])
def help_page():
    return render_template('help.html')

@app.route('/database', methods=['GET', 'POST'])
def database_page():
    if request.method == 'POST':
        try:
            action = request.form.get('action')
            if action == 'fill_default':
                result = database.fill_from_project_data()
                if result['success']:
                    logger.info("Database filled from project data: %s", result)
                else:
                    return render_template('error.html', message=f"Ошибка при заполнении базы данных: {result.get('error', 'Неизвестная ошибка')}")
            elif action == 'fill_custom':
                return redirect(url_for('fill_database_page'))
            elif action == 'backup':
                result = database.backup_database()
                if result['success']:
                    logger.info("Database backuped")
                else:
                    return render_template('error.html', message=f"Ошибка при создании резервной копии: {result.get('error', 'Неизвестная ошибка')}")
            elif action == 'optimize':
                result = database.optimize_database()
                if result['success']:
                    logger.info("Database optimized")
                else:
                    return render_template('error.html', message=f"Ошибка при оптимизации базы данных: {result.get('error', 'Неизвестная ошибка')}")
            elif action == 'view_table':
                table_name = request.form.get('table_name')
                if not table_name:
                    return render_template('error.html', message="Не указано имя таблицы")
                return redirect(url_for('view_table_page', table=table_name))
            else:
                return render_template('error.html', message="Неизвестное действие")
                
        except Exception as e:
            logger.error(f"Error processing database action: {e}")
            
        return redirect(url_for('database_page'))
        
    # Получаем информацию о базе данных    
    db_size = os.path.getsize(database.db_path) if os.path.exists(database.db_path) else 0
    db_tables = database.get_total_tables_count()
    db_records = database.get_total_records_count()
    db_tables_info = database.get_tables_info()
    
    return render_template('database.html',
                          db_size=db_size,
                          db_path=database.db_path,
                          db_tables=db_tables,
                          db_records=db_records,
                          db_tables_info=db_tables_info)

@app.route('/table_view/<table>')
def view_table_page(table):
    try:
        page = max(1, int(request.args.get('page', 1)))
    except (TypeError, ValueError):
        page = 1
    per_page = 100
    sort_column = request.args.get('sort')
    sort_order = request.args.get('order', 'asc')
    filter_column = request.args.get('filter_col')
    filter_value = request.args.get('filter_val')
    filter_strict = request.args.get('filter_strict') == 'on'
    
    result = database.get_table_data(
        table_name=table,
        page=page,
        per_page=per_page,
        sort_column=sort_column,
        sort_order=sort_order,
        filter_column=filter_column,
        filter_value=filter_value,
        filter_strict=filter_strict
    )
    
    if not result['success']:
         return render_template('error.html', message=f"Ошибка при получении данных: {result.get('error')}")
    
    total_records = result['total_records']
    total_pages = (total_records + per_page - 1) // per_page

    if total_pages and page > total_pages:
        page = total_pages
        result = database.get_table_data(
            table_name=table,
            page=page,
            per_page=per_page,
            sort_column=sort_column,
            sort_order=sort_order,
            filter_column=filter_column,
            filter_value=filter_value,
            filter_strict=filter_strict
        )
        data = result['data']
    else:
        data = result['data']

    return render_template('table_view.html',
                           table_name=table,
                           columns=result['columns'],
                           data=data,
                           total_records=total_records,
                           current_page=page,
                           total_pages=total_pages,
                           sort_column=sort_column,
                           sort_order=sort_order,
                           filter_column=filter_column,
                           filter_value=filter_value,
                           filter_strict=filter_strict)

@app.route('/fill_database', methods=['GET', 'POST'])
def fill_database_page():
    if request.method == 'POST':
        try:
            # Получаем данные из формы
            data_type = request.form.get('data_type')
            data_content = request.form.get('data_content')

            # Здесь должна быть логика обработки пользовательских данных
            logger.debug(f"{data_type}: {data_content}")
            database.fill_database(custom_data=[data_type, data_content])
            
            # Временная заглушка для примера
            result = {
                'success': True,
                'message': 'База данных успешно заполнена пользовательскими данными'
            }
            
            if result['success']:
                return redirect(url_for('database_page'))
            else:
                return render_template('error.html', message=result.get('error', 'Неизвестная ошибка'))
                
        except Exception as e:
            logger.error(f"Error filling database with custom data: {e}")
            return render_template('error.html', message=f"Ошибка при обработке данных: {str(e)}")
    
    return render_template('fill_database.html')

@app.route('/clustering', methods=['GET'])
def clustering_page():
    try:
        k = int(request.args.get('k', 3))
    except (TypeError, ValueError):
        k = 3
    k = max(2, min(5, k))

    try:
        teams = load_cluster_teams(season=api.predict_season)
        levels, model = cluster_teams(teams, n_clusters=k)
        scores = evaluate_k(teams)
        best_k = max(
            (value for value, score in scores.items() if score is not None),
            key=lambda value: scores[value],
            default=None,
        )
    except Exception as e:
        logger.error("Ошибка при кластеризации: %s", e)
        return render_template(
            "clustering.html",
            levels=None,
            error=str(e),
            season=api.predict_season,
            metrics=CLUSTER_METRICS,
            k=k,
            scores={},
            best_k=None,
        )

    return render_template(
        "clustering.html",
        levels=levels,
        error=None,
        season=api.predict_season,
        metrics=CLUSTER_METRICS,
        k=k,
        n_clusters=model.n_clusters,
        scores=scores,
        best_k=best_k,
    )

def _sparkline(values, width=600, height=180):
    """Готовит координаты ломаной для SVG-графика банкролла."""
    if not values:
        return None
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    step = width / max(len(values) - 1, 1)
    points = " ".join(
        f"{index * step:.1f},{height - (value - low) / span * height:.1f}"
        for index, value in enumerate(values)
    )
    return {"points": points, "low": low, "high": high, "width": width, "height": height}


@app.route('/strategy')
def strategy_page():
    reports_dir = Path(ConfigManager().data_dir) / "backtest"
    report_path = reports_dir / f"report_{api.predict_season}.json"
    if not report_path.exists():
        # Для текущего сезона отчёта может не быть: показываем последний
        # собранный, обычно это последний завершённый сезон.
        candidates = sorted(
            reports_dir.glob("report_*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        report_path = candidates[0] if candidates else report_path

    try:
        report = json.loads(report_path.read_text())
    except (OSError, json.JSONDecodeError):
        report = None

    chart = None
    if report:
        preferred = next(
            (item for item in report["strategies"] if item["name"] == "Value ≥ 5%"),
            None,
        )
        source = preferred or report["strategies"][0] if report["strategies"] else None
        if source:
            chart = _sparkline(source["curve"])
            chart["name"] = source["name"]
            chart["start"] = source["curve"][0]

    return render_template(
        "strategy.html",
        report=report,
        chart=chart,
        season=api.predict_season,
    )


@app.errorhandler(404)
def not_found(e):
    return render_template('error.html', message=e), 404

if __name__ == '__main__':
    # debug по умолчанию выключен: при шаринге наружу Werkzeug debugger
    # опасен. Включается явно: DEBUG=1.
    debug = os.getenv("DEBUG", "0").lower() in ("1", "true", "yes")
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5000")),
        debug=debug,
    )