#!/usr/bin/env bash
# Поднять Flask и публичный туннель localhost.run одной командой.
#
#   bash scripts/share.sh
#
# Скрипт печатает публичный https://....app.lhr.life URL.
# Пока туннель открыт, ссылка работает. Ctrl+C закрывает и туннель, и Flask.

set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
    echo "Не найден .venv. Создай окружение и установи зависимости:" >&2
    echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi

source .venv/bin/activate

# Не даём запустить второй Flask на занятом порту.
if ss -ltn 2>/dev/null | grep -q ':5000 '; then
    echo "Порт 5000 уже занят. Останови запущенный Flask (Ctrl+C) и повтори." >&2
    exit 1
fi

python -m src.app.flask_app &
APP_PID=$!
trap 'kill "$APP_PID" 2>/dev/null || true' EXIT

sleep 2

echo
echo "Flask запущен локально: http://localhost:5000"
echo "Открываю публичный туннель localhost.run..."
echo "Скопируй ссылку https://....app.lhr.life из вывода ниже."
echo

ssh -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -R 80:localhost:5000 \
    nokey@localhost.run
