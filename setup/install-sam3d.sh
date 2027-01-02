#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="$PWD"
mkdir -p logs third_party checkpoints
stage=initialization
trap 'rc=$?; echo "SAM3D FAILED: stage=$stage, line=$LINENO, exit=$rc. See logs/sam3d-setup.log" >&2; exit "$rc"' ERR
unset PYTHONPATH PYTHONHOME PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_CONSTRAINT
unset PIP_NO_DEPS PIP_NO_INDEX PIP_TARGET PIP_PREFIX PIP_USER
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
export LIDRA_SKIP_INIT=true
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=3 PIP_TIMEOUT=45
repo="${SCENE_SAM3D_REPO:-$root/third_party/sam-3d-objects}"
python="${SCENE_SAM3D_PYTHON:-/venv/scene-sam3d/bin/python}"
[[ "$repo" = /* && "$python" = /* ]]
prefix="$(dirname "$(dirname "$python")")"
revision="$(tr -d '\r\n' < setup/sam3d.commit)"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
if [[ "${1:-}" != --inside ]]; then
  exec > >(tee -a logs/sam3d-setup.log) 2>&1
  stage=host-preflight
  command -v conda
  command -v git
  command -v curl
  nvidia-smi
  stage=source
  if [[ ! -d "$repo/.git" ]]; then
    git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 \
      clone --progress https://github.com/facebookresearch/sam-3d-objects.git "$repo"
  fi
  git -C "$repo" config http.version HTTP/1.1
  git -C "$repo" config http.lowSpeedLimit 1024
  git -C "$repo" config http.lowSpeedTime 60
  if [[ -n "$(git -C "$repo" status --porcelain)" ]]; then
    echo "SAM3D source has local changes. Preserve them and use a clean SCENE_SAM3D_REPO." >&2
    exit 1
  fi
  if ! git -C "$repo" cat-file -e "$revision^{commit}" 2>/dev/null; then git -C "$repo" fetch origin "$revision"; fi
  git -C "$repo" checkout --detach "$revision"
  git -C "$repo" submodule update --init --recursive
  stage=conda-environment
  if [[ ! -x "$python" ]]; then
    conda env create --prefix "$prefix" --file "$repo/environments/default.yml"
  fi
  "$python" - <<'PY'
import importlib.util, sys
assert sys.version_info[:2] == (3, 11), 'SAM3D requires Python 3.11 in this setup'
if importlib.util.find_spec('torch') is not None:
    import torch
    if torch.__version__ != '2.5.1+cu121' or torch.version.cuda != '12.1':
        raise SystemExit('Incompatible existing SAM3D environment. Keep it intact; set SCENE_SAM3D_PYTHON=/venv/scene-sam3d-clean/bin/python and rerun. Keep that variable in the shell used to launch the web app.')
PY
  conda run --no-capture-output -p "$prefix" bash "$root/setup/install-sam3d.sh" --inside "${1:-}"
  exit 0
fi
export SCENE_SAM3D_REPO="$repo" SCENE_SAM3D_PYTHON="$python"
export CONDA_PREFIX="$prefix" CUDA_HOME="$prefix"
export PATH="$prefix/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}" FORCE_CUDA=1
export PIP_CONSTRAINT="$root/setup/sam3d-core.constraints.txt"
if [[ "${2:-}" != --validate-only ]]; then
stage=compiler-preflight
"$prefix/bin/nvcc" --version | tee logs/sam3d-nvcc.txt
grep -q 'release 12.1' logs/sam3d-nvcc.txt
stage=build-tools
"$python" -m pip install 'pip==25.0.1' 'setuptools==75.8.2' 'wheel==0.45.1' 'packaging==24.2' hatchling hatch-requirements-txt editables ninja 'numpy==1.26.4'
stage=torch
"$python" -m pip install 'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121' 'torchaudio==2.5.1+cu121' --index-url https://download.pytorch.org/whl/cu121
"$python" - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA unavailable in SAM3D environment'
a=torch.randn(64,64,device='cuda'); assert torch.isfinite(a@a).all()
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
PY
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$("$python" -c 'import torch; a,b=torch.cuda.get_device_capability(); print(f"{a}.{b}")')}"
export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121
stage=core-dependencies
"$python" -m pip install --no-build-isolation -e "$repo[dev]"
stage=pytorch3d-and-flash-attention
"$python" -m pip install --no-build-isolation -e "$repo[p3d]"
stage=inference-dependencies
export PIP_FIND_LINKS=https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html
"$python" -m pip install --no-build-isolation -e "$repo[inference]"
"$python" -m pip install 'huggingface-hub[cli]==0.36.0' python-dotenv
stage=hydra-patch

(cd "$root" && sha256sum -c setup/patches/hydra-core-utils.sha256)

"$python" - "$root/setup/patches/hydra-core-utils.py" <<'PY'
import hydra
import shutil
import sys
from pathlib import Path

if hydra.__version__ != "1.3.2":
    raise RuntimeError("Unsupported Hydra version")

target = Path(hydra.__file__).parent / "core" / "utils.py"

shutil.copyfile(sys.argv[1], target)
print("Hydra patch applied successfully", flush=True)
PY
fi
stage=dependency-cleanup
"$python" - <<'PY'
import sys
import subprocess
from importlib.metadata import PackageNotFoundError, distribution, distributions
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

try:
    distribution('hf-gradio')
except PackageNotFoundError:
    pass
else:
    dependents = [
        dist.metadata['Name']
        for dist in distributions()
        if any(
            canonicalize_name(Requirement(req).name) == 'hf-gradio'
            for req in dist.requires or []
        )
    ]

    if dependents:
        raise RuntimeError(f'hf-gradio required by: {dependents}')

    subprocess.run(
        [sys.executable, '-m', 'pip', 'uninstall', '-y', 'hf-gradio'],
        check=True
    )
PY
stage=checkpoints
"$python" "$root/setup/download-sam3d.py"
stage=dino-cache
"$python" -m pip freeze > "$root/logs/sam3d-installed-packages.txt"
conda list --explicit -p "$prefix" > "$root/logs/sam3d-conda-explicit.txt"
git -C "$repo" rev-parse HEAD > "$root/logs/sam3d-source.commit"
echo 'SAM3D_SETUP_OK: dependency, CUDA kernel and model-load checks passed.'
