#!/usr/bin/env bash
# Запуск веб-приложения локально.
#
#   bash scripts/run_web.sh

set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
    echo "Не найден .venv. Создай окружение:" >&2
    echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo "Веб-приложение: http://localhost:5000"
if [ -n "$IP" ]; then
    echo "В локальной сети: http://${IP}:5000"
fi
echo

exec .venv/bin/python -m src.app.flask_app
