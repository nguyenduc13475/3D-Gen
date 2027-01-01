"""Evaluation-only intervention: force the local reference to identity."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene_web import worker_auto
from scene_web.assembly import sequential_insert


def identity_reference(ev, state, i):
    return {
        "status": "identity",
        "reason": "benchmark_reference_ablation",
        "matrix": np.eye(4).tolist(),
        "neighbours": [],
    }


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] != "assemble":
        raise SystemExit("Use only for assemble phase")
    sequential_insert.support_frame = identity_reference
    worker_auto.main()
