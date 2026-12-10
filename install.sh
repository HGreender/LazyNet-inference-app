#!/bin/bash
# Установка LazyNet Inference App для новых пользователей.
# Обёртка над install.py: находит python3 и передаёт ему аргументы.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON_BIN="${PYTHON:-python3}"

if ! command -v "$PYTHON_BIN" > /dev/null 2>&1; then
    echo "Не найден $PYTHON_BIN. Установите Python 3.10+ и повторите," >&2
    echo "либо укажите интерпретатор: PYTHON=/path/to/python ./install.sh" >&2
    exit 1
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/install.py" "$@"