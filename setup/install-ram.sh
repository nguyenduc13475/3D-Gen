#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "RAM++ setup failed at line $LINENO" >&2' ERR
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX
export PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=5 PIP_TIMEOUT=60
prefix=/venv/scene-ram
if [ ! -x "$prefix/bin/python" ]; then
  conda create -p "$prefix" --override-channels -c conda-forge python=3.11 pip -y
fi
py="$prefix/bin/python"
"$py" -c 'import sys; assert sys.version_info[:2] == (3,11), sys.version'
"$py" -m pip install setuptools==80.9.0 wheel==0.45.1
"$py" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install numpy==1.26.4 scipy==1.13.1 Pillow==10.4.0 timm==0.4.12 \
  transformers==4.25.1 tokenizers==0.13.3 huggingface-hub==0.26.5 nltk==3.9.1
"$py" -m pip install --no-build-isolation fairscale==0.4.4
repo=third_party/recognize-anything
commit=7cb804a8609e9f4b1a50b7f31436d2df40bb9481
mkdir -p third_party checkpoints/ram
if [ ! -d "$repo/.git" ]; then git clone https://github.com/xinyu1205/recognize-anything.git "$repo"; fi
if [ "$(git -C "$repo" rev-parse HEAD)" != "$commit" ]; then
  git -C "$repo" fetch origin "$commit"
  git -C "$repo" checkout "$commit"
fi
"$py" setup/download-ram.py
SCENE_RAM_PYTHON="$py" bash setup/build-ram-embeddings.sh
"$py" -m pip check
printf 'RAM_PLUS_SETUP_OK\n'
