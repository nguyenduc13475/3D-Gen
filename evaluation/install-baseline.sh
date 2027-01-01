#!/usr/bin/env bash
set -Ee -o pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
method=${1:?Usage: bash evaluation/install-baseline.sh midi|3dfixer}
case "$method" in
 midi) repo=${MIDI_REPO:-$ROOT/baseline/MIDI-3D}; url=https://github.com/VAST-AI-Research/MIDI-3D.git; revision=${MIDI_REVISION:-}; weights=${MIDI_WEIGHTS:-$ROOT/baseline/weights/midi};;
 3dfixer) repo=${FIXER_REPO:-$ROOT/baseline/3D-Fixer}; url=https://github.com/HorizonRobotics/3D-Fixer.git; revision=${FIXER_REVISION:-}; weights=${FIXER_WEIGHTS:-$ROOT/baseline/weights/3dfixer};;
 *) echo "Unknown baseline" >&2; exit 2;;
esac
prefix=/venv/benchmark-$method
mkdir -p "$ROOT/baseline" "$ROOT/logs" "$(dirname "$repo")" "$weights"
exec > >(tee -a "$ROOT/logs/install-$method.log") 2>&1
if [[ ! -d "$repo/.git" ]]; then git clone --recursive "$url" "$repo"; fi
if [[ -n "$revision" ]]; then git -C "$repo" checkout "$revision"; fi
git -C "$repo" submodule update --init --recursive
git -C "$repo" rev-parse HEAD
if [[ ! -x "$prefix/bin/python" ]]; then conda create -y -p "$prefix" python=3.10 pip; fi
export PATH="$prefix/bin:$PATH"
python -m pip install 'setuptools<80' wheel packaging ninja 'numpy<2' 'huggingface_hub<1'
if [[ "$method" == midi ]]; then
 python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
 python -m pip install torch-cluster -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
 python -m pip install -r "$repo/requirements.txt" -c "$ROOT/evaluation/midi-constraints.txt"
else
 python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
 # Native extension compilation requires the matching CUDA toolkit, not only a driver.
 if ! command -v nvcc >/dev/null || ! nvcc --version | grep -q 'release 12.1,'; then
   conda install -y -p "$prefix" -c nvidia/label/cuda-12.1.1 cuda-toolkit
   export CUDA_HOME="$prefix"
 fi
 python -m pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
 python -m pip install kaolin==0.17.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
 # Upstream setup is used for the exact renderer dependencies. Isolate its cwd.
 (cd "$repo"; set -e; source setup.sh --basic --spconv)
 ext="$ROOT/baseline/3dfixer-extensions"; mkdir -p "$ext"
 clone_once() { if [[ ! -d "$2/.git" ]]; then git clone --recursive "$1" "$2"; fi; git -C "$2" submodule update --init --recursive; }
 clone_once https://github.com/NVlabs/nvdiffrast.git "$ext/nvdiffrast"
 clone_once https://github.com/JeffreyXiang/diffoctreerast.git "$ext/diffoctreerast"
 clone_once https://github.com/autonomousvision/mip-splatting.git "$ext/mip-splatting"
 for d in nvdiffrast diffoctreerast mip-splatting; do git -C "$ext/$d" rev-parse HEAD; done
 python -m pip install --no-build-isolation "$ext/nvdiffrast" "$ext/diffoctreerast" "$ext/mip-splatting/submodules/diff-gaussian-rasterization"
 python -m pip install 'transformers==4.49.0' einops safetensors huggingface_hub

 python -m pip install 'numpy<2' 'opencv-python<4.12' 'huggingface_hub<1'
fi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA not available"; print(torch.__version__, torch.version.cuda)'
python "$ROOT/evaluation/download_baseline_weights.py" "$method" "$weights"
if [[ "$method" == midi && "${MIDI_PROFILE:-memory-efficient}" == memory-efficient ]]; then
  python "$ROOT/evaluation/patch_baselines.py" midi --repo "$repo"
fi
python -m pip freeze > "$weights/pip-freeze.txt"
git -C "$repo" rev-parse HEAD > "$weights/repo-commit.txt"
echo "Installed $method; run a one-scene trial before the full benchmark."
