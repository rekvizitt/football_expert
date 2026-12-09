<div align="center">

# Football Expert ⚽

Прогнозирование результатов футбольных матчей с использованием машинного обучения

</div>

---

## О проекте

Проект собирает данные о матчах топ-5 европейских лиг и еврокубков
(Лига чемпионов, Лига Европы, Лига конференций), считает признаки
команд, обучает несколько ML-моделей и предсказывает исходы предстоящих
матчей текущего сезона.

Поддерживаются:

- **CLI-прогнозы** на ближайшие матчи;
- **еврокубки** для команд, которые есть в топ-5;
- **веб-приложение** на Flask;
- **Telegram-бот**;
- **сравнение метрик** нескольких моделей;
- **mock-ставки** по реальным коэффициентам;
- **кластеризация команд** (K-means по рейтингам состава) и работа с локальной SQLite-базой.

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

## Быстрый запуск

```bash
bash scripts/run_all.sh   # сайт + Telegram-бот
bash scripts/run_web.sh   # только сайт
bash scripts/run_bot.sh   # только бот
bash scripts/share.sh     # сайт + публичная ссылка localhost.run
```

`run_web.sh` печатает локальный и LAN-адрес. `run_all.sh` держит Flask в
фоне (лог `logs/web.log`), а бота — в текущем терминале; `Ctrl+C`
останавливает обоих.

## Быстрый старт

### 1. Данные и модели

```bash
python scripts/bootstrap.py
```

Скрипт последовательно:

1. скачивает расписания топ-5 лиг и еврокубков, статистику команд с FBref;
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

Интерфейс работает **офлайн**: Tailwind и Font Awesome лежат локально в
`src/app/static/`, без CDN. На странице матчей есть фильтр по лиге и
периоду, пагинация и карточки с логотипами.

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

- `/start` — меню с кнопками;
- `/leagues` — список турниров;
- `/matches` — выбор турнира и матчей с пагинацией;
- `/predict` — пошаговый прогноз или `/predict Liverpool vs Leeds`;
- `/metrics` — метрики моделей;
- `/help` — справка.

В боте есть пошаговый режим: «🔮 Прогноз» → лига первой команды →
первая команда → лига второй команды → вторая команда → карточка прогноза.
Команды можно брать из разных лиг и стран: например, «Ливерпуль» из Англии
против «Баварии» из Германии. Списки команд и матчей листаются кнопками
◀️ ▶️, а прогноз показывает вероятности барами, топ-3 счёта и мнение каждой
модели. Для пары, которой нет в календаре, бот честно помечает прогноз как
гипотетический.

## Mock-ставки

Виртуальный прогон на реальных коэффициентах Football-Data.co.uk:

```bash
python scripts/mock_bets.py --season 2526 --stake 1 --bankroll 100
```

Скрипт ставит $1 на самый вероятный исход каждого матча и считает
банкролл, ROI, точность и CLV. Результаты сохраняются в
`data/mock_bets/backtest_<season>.csv`.

Текущий baseline на 25/26: банкролл $100 → ~$92, ROI ≈ −0.5%,
CLV ≈ −0.09%. То есть модель пока не обыгрывает рынок.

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
    league_config.py     # регистрация UCL/UEL/UECL в soccerdata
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
  mock_bets.py           # ретро-прогон ставок по коэффициентам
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

- `leagues` — список домашних лиг;
- `extra_leagues` — еврокубки (UCL/UEL/UECL);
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

Train/test делится по времени: обучение на 24/25, проверка на 25/26.
Encoder и scaler обучаются только на train. Метрики (accuracy, F1,
ROC-AUC, log-loss, Brier) сохраняются в `data/metrics/` и доступны
на странице `/metrics` и в команде `/metrics` бота.

## Ограничения и планы

- **xG отсутствует**: FBref team season stats не отдаёт xG, поэтому
  xG-признаки убраны. Точный счёт считается по голам, а не по xG.
- **Утечка будущего**: train/test теперь делится по времени, но статистика
  команд всё ещё берётся за весь сезон. Для честной оценки нужна
  rolling-статистика на дату матча.
- **Коэффициенты пока не в признаках** — используются только в mock-ставках.
- **One-hot команд** не обобщает на новичков: для поднявшегося клуба
  признаки команды нулевые.
- **Нет авторизации** — не предназначено для постоянного публичного хостинга.
- **SoFIFA за Cloudflare** — первый запуск может потребовать ручного клика.
- Часть старых тестов (`tests/test_data.py`, `tests/test_models.py`) устарела;
  новые тесты — в `tests/test_prepare_data.py` и `tests/test_preprocess.py`.

## Безопасность

- Не коммитьте `.env` и токены.
- Если токен бота когда-либо попадал в git — отзовите его в @BotFather
  и выпустите новый.
- Для публичного шаринга используйте только доверенные ссылки и закрывайте
  туннель после демонстрации.
