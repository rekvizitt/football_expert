#!/usr/bin/env bash
# Запуск сайта и Telegram-бота вместе.
#
#   bash scripts/run_all.sh
#
# Flask работает в фоне (лог: logs/web.log), бот — в текущем терминале.
# Ctrl+C останавливает обоих.

set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
    echo "Не найден .venv. Создай окружение:" >&2
    echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi

if [ ! -f ".env" ] && [ -z "${TELEGRAM_BOT_TOKEN:-}" ]; then
    echo "Не найден токен бота." >&2
    echo "Скопируй .env.example в .env и заполни TELEGRAM_BOT_TOKEN." >&2
    exit 1
fi

mkdir -p logs

.venv/bin/python -m src.app.flask_app > logs/web.log 2>&1 &
WEB_PID=$!
trap 'kill "$WEB_PID" 2>/dev/null || true' EXIT

sleep 2

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "Веб: http://localhost:5000"
if [ -n "$IP" ]; then
    echo "LAN: http://${IP}:5000"
fi
echo "Лог сайта: logs/web.log"
echo "Бот запускается ниже. Ctrl+C — остановить всё."
echo

.venv/bin/python -m src.app.telegram_bot
