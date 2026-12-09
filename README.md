<div align="center">

# Football Expert ⚽

Прогнозирование результатов футбольных матчей с использованием машинного обучения

</div>

---

## О проекте

Проект собирает данные о матчах топ-5 европейских лиг, считает признаки
команд, обучает несколько ML-моделей и предсказывает исходы предстоящих
матчей текущего сезона.

Поддерживаются:

- **CLI-прогнозы** на ближайшие матчи;
- **веб-приложение** на Flask;
- **Telegram-бот**;
- **сравнение метрик** нескольких моделей;
- **кластеризация команд** и работа с локальной SQLite-базой.

## Стек

- Python 3.12
- Flask
- pandas / numpy / scikit-learn / xgboost
- [soccerdata](https://pypi.org/project/soccerdata/) — FBref и SoFIFA
- python-telegram-bot
- SQLite

## Установка (Linux Mint / Python 3.12)

```bash
git clone https://github.com/rekvizitt/football_expert.git
cd football_expert

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> На Linux Mint команды `python` по умолчанию нет — используйте `python3`
> для создания venv. Внутри активированного окружения `python` работает.

## Быстрый старт

### 1. Данные и модели

```bash
python scripts/bootstrap.py
```

Скрипт последовательно:

1. скачивает расписания и статистику команд с FBref;
2. скачивает рейтинги клубов с SoFIFA;
3. приводит имена команд к единому виду;
4. считает признаки и делит данные на train/test;
5. обучает 4 модели и сохраняет их в `data/models/`.

**Первый запуск SoFIFA открывает окно Chrome.** Cloudflare иногда показывает
«Verify you are human» — кликните чекбокс один раз, скрипт продолжит сам.
Повторные запуски используют кэш и проходят без браузера.

### 2. Прогнозы в консоли

```bash
python scripts/predict_upcoming.py
```

Скрипт печатает ближайшие матчи текущего сезона, вероятности исходов и
наиболее вероятного победителя.

### 3. Веб-приложение

```bash
python -m src.app.flask_app
```

Откройте `http://localhost:5000`.

Страницы: лиги, матчи, прогноз конкретного матча, метрики моделей,
база данных, кластеризация.

### 4. Telegram-бот

Скопируйте пример окружения и укажите токен от [@BotFather](https://t.me/BotFather):

```bash
cp .env.example .env
# откройте .env и заполните TELEGRAM_BOT_TOKEN
python -m src.app.telegram_bot
```

Токен **не хранится в коде** и не попадает в git: `.env` добавлен в
`.gitignore`.

Команды бота:

- `/start` — приветствие;
- `/leagues` — список лиг;
- `/matches` — ближайшие 30 матчей;
- `/predict <дома> <гости>` — прогноз по названиям команд;
- `/metrics` — метрики моделей;
- `/help` — справка.

## Как поделиться приложением

### Друзьям в той же Wi-Fi

Приложение слушает `0.0.0.0:5000`. Узнайте локальный IP:

```bash
hostname -I
```

и дайте ссылку вида `http://192.168.x.x:5000`.

### Удалённо — localhost.run

Самый простой вариант без установки и аккаунта:

```bash
bash scripts/share.sh
```

Скрипт поднимет Flask и SSH-туннель, а в выводе появится ссылка
`https://....app.lhr.life`. Пока терминал открыт — ссылка работает.

Либо вручную, в двух терминалах:

```bash
# терминал 1
python -m src.app.flask_app

# терминал 2
ssh -R 80:localhost:5000 nokey@localhost.run
```

> В приложении нет авторизации. Не оставляйте публичную ссылку открытой
> надолго: страницы `/database` и `/clustering` могут менять данные.

### Cloudflare Tunnel

Если `cloudflared` установлен, можно использовать:

```bash
cloudflared tunnel --url http://localhost:5000
```

На некоторых системах quick tunnel падает из-за устаревшего CA-сертификата —
тогда используйте `localhost.run` выше.

## Иконки клубов

Логотипы скачиваются из кэшированных страниц SoFIFA:

```bash
python scripts/sync_icons.py
```

Скрипт сохраняет PNG 60×60 в `src/app/static/icons/`. CDN SoFIFA защищён
hotlink-проверкой, поэтому запросы идут с `Referer` и TLS-отпечатком
браузера — без ручных правок `site-packages`.

## Структура проекта

```
src/
  config.py              # лиги, сезоны, издания SoFIFA, признаки
  api.py                 # высокоуровневый API пайплайна
  data/
    wrapper.py           # загрузка FBref + SoFIFA
    sofifa_reader.py     # SoFIFA + Cloudflare + persistent Chrome profile
    preprocess.py        # имена команд, upcoming_matches
    prepare_data.py      # признаки, кодирование, scaler
    utils.py             # JSON, поиск команды
  models/
    train.py             # обучение 4 моделей
    predict.py           # инференс и Пуассон
  app/
    flask_app.py         # веб-приложение
    telegram_bot.py      # Telegram-бот
  database/              # SQLite, кластеризация, генетическая сортировка
scripts/
  bootstrap.py           # данные + модели
  predict_upcoming.py    # CLI-прогнозы
  sync_icons.py          # логотипы клубов
  share.sh               # Flask + localhost.run
data/
  raw/                   # кэш FBref/SoFIFA и сырые JSON
  processed/             # очищенные данные и upcoming_matches
  train/                 # X/y + encoder/scaler
  models/                # .pkl модели
  metrics/               # JSON метрик
```

## Конфигурация

Основные настройки — в `src/config.py`:

- `leagues` — список лиг;
- `train_seasons` — сезоны для обучения;
- `predict_season` — сезон для предстоящих матчей;
- `sofifa_editions` — соответствие сезона и издания FIFA;
- `numerical_cols` — признаки модели.

По умолчанию: обучение на `2425` и `2526`, прогноз на `2627`.

## Модели и метрики

Обучаются:

- Logistic Regression;
- Random Forest;
- Gradient Boosting;
- XGBoost.

Метрики (accuracy, F1, ROC-AUC) сохраняются в `data/metrics/` и доступны
на странице `/metrics` и в команде `/metrics` бота.

## Ограничения и планы

- **xG отсутствует**: FBref team season stats не отдаёт xG, поэтому
  xG-признаки убраны. Точный счёт считается по голам, а не по xG.
- **Утечка будущего**: статистика команд берётся за весь сезон, а train/test
  делится случайно. Метрики оптимистичны.
- **Нет коэффициентов букмекеров** — сильного внешнего сигнала.
- **One-hot команд** не обобщает на новичков: для поднявшегося клуба
  признаки команды нулевые.
- **Нет авторизации** — не предназначено для постоянного публичного хостинга.
- **SoFIFA за Cloudflare** — первый запуск может потребовать ручного клика.
- Тесты в `tests/` устарели и требуют обновления.

## Безопасность

- Не коммитьте `.env` и токены.
- Если токен бота когда-либо попадал в git — отзовите его в @BotFather
  и выпустите новый.
- Для публичного шаринга используйте только доверенные ссылки и закрывайте
  туннель после демонстрации.
