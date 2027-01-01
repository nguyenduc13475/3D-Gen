#!/usr/bin/env bash
set -euo pipefail
export SCENE_WATCH=0 SCENE_BENCHMARK=1
cd "$(dirname "$0")/.."
py=${BENCHMARK_PYTHON:-/venv/scene-web/bin/python}
prepare() {
  if [[ -n "${REPLICA_PYTHON:-}" ]]; then
    "$REPLICA_PYTHON" -u evaluation/prepare.py "$@"
  else
    conda run --no-capture-output -n replica-test python -u evaluation/prepare.py "$@"
  fi
}
case "${1:-all}" in
 all|smoke)
  mode=${1:-all}; [[ $# -le 1 ]] || { echo "Use separate prepare/infer/eval commands for custom options" >&2; exit 2; }
  prepare
  "$py" -u evaluation/audit_gt.py
  "$py" -u evaluation/benchmark.py run all --limit 1
  "$py" -u evaluation/evaluate.py --limit 1
  "$py" evaluation/summary.py
  if [[ "$mode" == all ]]; then
    rc=0
    "$py" -u evaluation/benchmark.py run all || rc=1
    "$py" -u evaluation/evaluate.py || rc=1
    "$py" evaluation/summary.py || rc=1
    exit "$rc"
  fi;;
 prepare) shift; prepare "$@";;
 infer|run) shift; exec "$py" -u evaluation/benchmark.py run "$@";;
 status) shift; exec "$py" evaluation/benchmark.py status "$@";;
 eval) shift; for arg in "$@"; do
    if [[ "$arg" == --mode || "$arg" == --mode=* ]]; then
      exec "$py" -u evaluation/evaluate_modes.py "$@"
    fi
  done; exec "$py" -u evaluation/evaluate.py "$@";;
 compare) shift; exec "$py" evaluation/summary.py "$@";;
 audit) shift; exec "$py" evaluation/audit_gt.py "$@";;
 external) shift; exec "$py" -u evaluation/run_external.py "$@";;
 qualitative-prepare) shift; exec "$py" -u evaluation/prepare_qualitative.py "$@";;
 qualitative-final) shift; exec "$py" -u evaluation/qualitative_final.py "$@";;
 qualitative) shift; exec "$py" evaluation/qualitative.py "$@";;
 physics) shift; exec "$py" evaluation/visualize_physics.py "$@";;
 sam3d|mast3r|ours|ours-no-ref) exec "$py" -u evaluation/benchmark.py run "$@";;
 *) echo "Usage: benchmark.sh all|smoke|prepare|infer|eval|compare|status|audit|qualitative|physics" >&2; exit 2;;
esac
