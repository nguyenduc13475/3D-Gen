#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs .scene_web
unset PIP_CONSTRAINT
if ! conda run -p "${SCENE_WEB_PREFIX:-/venv/scene-web}" python -c 'import sys; assert sys.version_info[:2] == (3, 12)' >/dev/null 2>&1; then
  conda create -p "${SCENE_WEB_PREFIX:-/venv/scene-web}" --override-channels -c conda-forge python=3.12 pip -y
fi
conda run --no-capture-output -p "${SCENE_WEB_PREFIX:-/venv/scene-web}" python -m pip --log logs/web-install.log install -r setup/web-runtime.lock.txt
conda run --no-capture-output -p "${SCENE_WEB_PREFIX:-/venv/scene-web}" python -m pip check
printf '\nSCENE_WEB_INSTALL_OK\n'
