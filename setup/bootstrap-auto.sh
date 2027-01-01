#!/usr/bin/env bash
set -Eeuo pipefail
trap 'echo "FAILED at line $LINENO: $BASH_COMMAND" >&2' ERR
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_NO_INDEX
export PIP_CONFIG_FILE=/dev/null
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_RETRIES=2
export PIP_TIMEOUT=30
mkdir -p third_party checkpoints logs
exec > >(tee -a logs/bootstrap.log) 2>&1
echo "=== CHECK CPU COMPATIBILITY ==="
missing=()
for flag in avx avx2 fma; do
  if grep -qw "$flag" /proc/cpuinfo; then
    echo "CPU $flag: OK"
  else
    missing+=("$flag")
  fi
done
if (( ${#missing[@]} > 0 )); then
  echo "ERROR: Missing CPU instruction sets: ${missing[*]}" >&2
  echo "Open3D and other native dependencies may crash with SIGILL (Illegal instruction)." >&2
  echo "Use a host exposing AVX, AVX2 and FMA to the guest. Setup aborted before installation." >&2
  exit 1
fi
echo "=== INSTALL SYSTEM DEPENDENCIES ==="
apt-get update
apt-get install -y git curl build-essential cmake ninja-build pkg-config libgl1 libegl1 libglib2.0-0 libjpeg-dev libpng-dev ffmpeg libsm6 libice6 libxrender1 libxext6
nvidia-smi
echo "=== FETCH MODULE SOURCE CODE ==="
checkout_source() {
  local url="$1" folder="$2" revision="$3"
  if [ ! -d "$folder/.git" ]; then
    git clone "$url" "$folder"
  fi
  if [ "$(git -C "$folder" rev-parse HEAD)" != "$revision" ]; then
    git -C "$folder" fetch origin "$revision"
    git -C "$folder" checkout "$revision"
  fi
  git -C "$folder" submodule update --init --recursive
}
saved_commit() {
  tr -d '\r\n' < "setup/$1.commit"
}
checkout_source https://github.com/facebookresearch/sam3.git third_party/sam3 "$(saved_commit sam3)"
checkout_source https://github.com/microsoft/MoGe.git third_party/MoGe "$(saved_commit moge)"
checkout_source https://github.com/naver/mast3r.git third_party/mast3r "$(saved_commit mast3r)"
echo "=== CREATE CONDA ENVIRONMENTS FOR FOUNDATION MODELS ==="
for model in sam3 moge mast3r; do
  prefix="/venv/scene-$model"
  if [ ! -x "$prefix/bin/python" ]; then
    conda create -p "$prefix" --override-channels -c conda-forge python=3.12 pip -y
  fi
  "$prefix/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,12), sys.version'
  sed -e 's/\r$//' -e '/file:\/\//d' -e '/^-e /d' "setup/$model.packages.txt" > "/tmp/scene-$model-restore.txt"
  "$prefix/bin/python" -m pip install setuptools==80.9.0 wheel packaging
  "$prefix/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r "/tmp/scene-$model-restore.txt"
done
echo "=== INSTALL MODEL PACKAGES AND REGISTER MODULE PATHS ==="
/venv/scene-sam3/bin/python -m pip install --no-deps --no-build-isolation -e third_party/sam3
/venv/scene-moge/bin/python -m pip install -e third_party/MoGe
/venv/scene-mast3r/bin/python setup/register-mast3r-paths.py
bash setup/install-sam3d.sh
bash setup/install-ram.sh
echo "=== DOWNLOAD CHECKPOINTS ==="
/venv/scene-sam3/bin/python setup/download-sam3.py
/venv/scene-moge/bin/python setup/download-moge.py
mkdir -p checkpoints/mast3r
curl -fL --retry 5 -C - https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth -o checkpoints/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth
sha256sum -c setup/mast3r-weights.sha256
echo "=== SET UP ASSEMBLY ENVIRONMENT ==="
for model in sam3 moge mast3r; do
  "/venv/scene-$model/bin/python" -m pip check
done
bash setup/install-assembly.sh
echo "=== INSTALL SCENE-WEB ==="
bash setup/install-scene-web.sh
echo "=== SYSTEM SETUP COMPLETED SUCCESSFULLY ==="
