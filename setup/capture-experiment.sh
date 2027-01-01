#!/usr/bin/env bash
# Run on the successful host before destroying it; no credentials or meshes copied.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-experiment-provenance}
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
EXT=${REST3D_EXTERNAL:-/workspace/rest3d-external}
{
  nvidia-smi
  lscpu
  free -h
  cat /etc/os-release
  uname -srmo
  nvcc --version || true
} > "$OUT/hardware.txt" 2>&1
for name in 3D-Gen MIDI REST3D REST3D-SAM3 REST3D-SAM3D; do
  case "$name" in
    3D-Gen) repo=$PWD;;
    MIDI) repo=${MIDI_REPO:-$PWD/baseline/MIDI-3D};;
    REST3D) repo=$EXT/REST3D;;
    REST3D-SAM3) repo=$EXT/sam3;;
    REST3D-SAM3D) repo=$EXT/sam-3d-objects;;
  esac
  [[ -d "$repo/.git" ]] || continue
  git -C "$repo" rev-parse HEAD > "$OUT/$name.commit"
  git -C "$repo" status --short > "$OUT/$name.status"
  # Redact URL userinfo, query and fragments rather than exporting credentials.
  git -C "$repo" remote get-url origin | sed -E 's#(https?://)[^/@]+@#\1#;s/[?#].*$//' > "$OUT/$name.remote"
done
for env in /venv/*; do
  py=$env/bin/python
  [[ -x "$py" ]] || continue
  name=$(basename "$env")
  "$py" --version > "$OUT/$name.python" 2>&1
  "$py" -m pip freeze 2>/dev/null | sed -E 's#(https?://)[^/@]+@#\1#;s/[?].*$//' > "$OUT/$name.freeze" || true
  "$py" -c 'import torch; print(torch.__version__,torch.version.cuda)' > "$OUT/$name.torch" 2>/dev/null || true
done
for p in setup/*weights.commit baseline/weights/midi/benchmark-weights.json baseline/weights/midi/repo-commit.txt; do
  [[ -f "$p" ]] && cp "$p" "$OUT/" || true
done
# Model identifiers only, no API keys or prompt contents.
if [[ -f "$EXT/REST3D/rest3d/utils/vlm.py" ]]; then
  grep -oE 'gemini-[A-Za-z0-9.\-]+' "$EXT/REST3D/rest3d/utils/vlm.py" | sort -u > "$OUT/rest3d-model-identifiers.txt" || true
fi
printf '%s\n' "Provenance written to $OUT; inspect identifiers and lock files before publishing."
