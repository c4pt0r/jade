#!/bin/sh
# Start jade's OpenAI-compatible server on 127.0.0.1:8088 (JADE_HOST / JADE_PORT to change). The server spawns the
# engine itself: JADE_ENGINE_CMD (default "$JADE_ROOT/jade --serve"); the engine's QWEN4_* variables pass through.
# Python: JADE_PYTHON, else $JADE_ROOT/.venv/bin/python, else python3. docs/ENV.md lists every setting; the MINILLM_*
# names still work for one release.
here=$(cd "$(dirname "$0")" && pwd)
: "${JADE_ROOT:=${MINILLM_ROOT:-$(dirname "$here")}}"
export JADE_ROOT
py=${JADE_PYTHON:-$JADE_ROOT/.venv/bin/python}
[ -x "$py" ] || py=python3
exec "$py" -u "$here/server.py" "$@"
