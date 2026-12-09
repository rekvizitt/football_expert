#!/usr/bin/env bash
# Запуск Telegram-бота.
#
#   bash scripts/run_bot.sh
#
# Токен берётся из .env или переменной TELEGRAM_BOT_TOKEN.

set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
    echo "Не найден .venv. Создай окружение:" >&2
    echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi

if [ ! -f ".env" ] && [ -z "${TELEGRAM_BOT_TOKEN:-}" ]; then
    echo "Не найден токен бота." >&2
    echo "Скопируй .env.example в .env и заполни TELEGRAM_BOT_TOKEN:" >&2
    echo "  cp .env.example .env" >&2
    exit 1
fi

echo "Запускаю Telegram-бота. Ctrl+C — остановить."
echo

exec .venv/bin/python -m src.app.telegram_bot
