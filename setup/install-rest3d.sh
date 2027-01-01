#!/usr/bin/env bash
# Reconstruct the two REST3D environments; see evaluation/REPRODUCE.md.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
EXT=${REST3D_EXTERNAL:-/workspace/rest3d-external}
R=$EXT/REST3D
S=$EXT/sam3
D=$EXT/sam-3d-objects
P=/venv/rest3d/bin/python
G=/venv/rest3d-gym/bin/python
mkdir -p "$EXT" logs
# Use exact external revision records from the experiment, not today's HEAD.
checkout() {
  local path=$1 url=$2 rev=$3
  if [[ ! -d "$path/.git" ]]; then git clone "$url" "$path"; fi
  if [[ $(git -C "$path" rev-parse HEAD) != "$rev" ]]; then
    git -C "$path" fetch origin "$rev"
    git -C "$path" checkout --detach "$rev"
  fi
  git -C "$path" submodule update --init --recursive
}
: "${REST3D_URL:?Set REST3D_URL to the upstream URL recorded by git remote get-url origin}"
: "${REST3D_SAM3_REVISION:?Set the actual REST3D SAM3 source commit from the experiment}"
: "${REST3D_SAM3D_REVISION:?Set the actual REST3D SAM3D source commit from the experiment}"
checkout "$R" "$REST3D_URL" 9d683303d9163b50a09145929de2274023cf3449
checkout "$S" https://github.com/facebookresearch/sam3.git "$REST3D_SAM3_REVISION"
checkout "$D" https://github.com/facebookresearch/sam-3d-objects.git "$REST3D_SAM3D_REVISION"
# Native CUDA extensions already installed by the primary setup can be reused in a separate environment.
# This is a reconstruction route, not a claim that the original install used conda clone.
if [[ ! -x "$P" ]]; then
  conda create -y -p /venv/rest3d --clone "${REST3D_BASE_ENV:-/venv/scene-sam3d}"
fi
command -v uv >/dev/null || "$P" -m pip install uv
UV=$(command -v uv || echo /venv/rest3d/bin/uv)
export CUDA_HOME=/venv/rest3d
export PATH=/venv/rest3d/bin:$PATH
export MAX_JOBS=${MAX_JOBS:-4}
export LIDRA_SKIP_INIT=true
export PIP_FIND_LINKS=https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html
"$UV" pip install --python "$P" hatchling hatch-requirements-txt editables
"$UV" pip install --python "$P" -c "$ROOT/setup/rest3d-constraints.txt" --no-build-isolation -e "$D"
"$UV" pip install --python "$P" -c "$ROOT/setup/rest3d-constraints.txt" -e "$S" -e "$R[gemini]"
# The original run linked the already downloaded SAM3D checkpoint directory.
mkdir -p "$D/checkpoints"
if [[ ! -e "$D/checkpoints/hf" ]]; then ln -s "$ROOT/checkpoints/sam3d" "$D/checkpoints/hf"; fi
"$P" "$ROOT/evaluation/patch_baselines.py" rest3d --repo "$R" --sam3 "$S" --checkpoint "$ROOT/checkpoints/sam3/sam3.pt"
if [[ ! -x "$G" ]]; then conda create -y -p /venv/rest3d-gym python=3.8 pip; fi
"$UV" pip install --python "$G" torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
# Isaac Gym Preview 4 is a separately licensed NVIDIA download.
if [[ ! -d "$EXT/isaacgym/python" ]]; then
  : "${ISAACGYM_ARCHIVE:?Supply local Isaac Gym Preview 4 archive}"
  tar -xf "$ISAACGYM_ARCHIVE" -C "$EXT"
fi
"$UV" pip install --python "$G" -e "$EXT/isaacgym/python"
"$UV" pip install --python "$G" -r "$ROOT/setup/rest3d-gym-requirements.txt"
for spec in "rest3d:$P" "rest3d-gym:$G"; do
  name=${spec%%:*}; py=${spec#*:}
  "$py" -m pip freeze > "logs/$name-pip-freeze.txt"
done
for repo in "$R" "$S" "$D"; do git -C "$repo" rev-parse HEAD; done
