#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX
export PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=2 PIP_TIMEOUT=30
py="${SCENE_RAM_PYTHON:-/venv/scene-ram/bin/python}"

# Install the pinned text encoder only if it is not already available.
if ! "$py" - <<'PY'
import json
from importlib.metadata import distribution
from scene_web.segmentation.ram_vocabulary import CLIP_REVISION

try:
    import clip
    metadata = json.loads(distribution("clip").read_text("direct_url.json") or "{}")
    assert metadata.get("vcs_info", {}).get("commit_id") == CLIP_REVISION
except (ImportError, ValueError, AssertionError):
    raise SystemExit(1)
PY
then
  revision=$("$py" -c 'from scene_web.segmentation.ram_vocabulary import CLIP_REVISION; print(CLIP_REVISION)')
  "$py" -m pip install 'ftfy==6.3.1'
  "$py" -m pip install --no-deps --force-reinstall "git+https://github.com/openai/CLIP.git@${revision}"
fi
"$py" -m scene_web.segmentation.ram_vocabulary
