#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
assembly_python="${SCENE_ASSEMBLY_PYTHON:-/venv/scene-assembly/bin/python}"
assembly_prefix="$(dirname "$(dirname "$assembly_python")")"
if [[ ! -x "$assembly_python" ]]; then
  conda create -p "$assembly_prefix" --override-channels -c conda-forge python=3.11 pip -y
fi
if [[ ! -x "$assembly_prefix/bin/nvcc" ]]; then
  conda install -p "$assembly_prefix" --override-channels -c nvidia/label/cuda-12.1.1 -c conda-forge cuda-toolkit=12.1 -y
fi
"$assembly_python" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$assembly_python" -m pip install ninja packaging setuptools wheel Pillow numpy==1.26.4 -r setup/assembly-runtime.txt
if [[ ! -d third_party/nvdiffrast/.git ]]; then
  git clone https://github.com/NVlabs/nvdiffrast.git third_party/nvdiffrast
fi
revision="$(tr -d '\r\n' < setup/nvdiffrast.commit)"
git -C third_party/nvdiffrast fetch origin "$revision"
git -C third_party/nvdiffrast checkout --detach "$revision"
export CUDA_HOME="$assembly_prefix"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"
if [[ ! -x /usr/bin/gcc-12 || ! -x /usr/bin/g++-12 ]]; then
  apt-get update
  apt-get install -y gcc-12 g++-12
fi
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export CUDAHOSTCXX=/usr/bin/g++-12
"$assembly_python" -m pip install --no-build-isolation third_party/nvdiffrast
