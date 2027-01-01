#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
conda run --no-capture-output -p "${SCENE_WEB_PREFIX:-/venv/scene-web}" python -c 'import fastapi, uvicorn'
mkdir -p .scene_web logs
chmod 700 .scene_web
if [ ! -s .scene_web/access-token ]; then
  (umask 077; conda run -p "${SCENE_WEB_PREFIX:-/venv/scene-web}" python -c 'import secrets; print(secrets.token_urlsafe(24))' > .scene_web/access-token)
fi
export SCENE_WEB_TOKEN="$(tr -d '\r\n' < .scene_web/access-token)"
export SCENE_WEB_HOST="${SCENE_WEB_HOST:-127.0.0.1}"
export SCENE_WEB_PORT="${SCENE_WEB_PORT:-8000}"
export SCENE_ROOT="$PWD"
printf '\n3D Gen web: http://127.0.0.1:%s\n' "$SCENE_WEB_PORT"
printf 'Browser login — username: scene\nPassword: %s\n\n' "$SCENE_WEB_TOKEN"
exec conda run --no-capture-output -p "${SCENE_WEB_PREFIX:-/venv/scene-web}" python -m scene_web
