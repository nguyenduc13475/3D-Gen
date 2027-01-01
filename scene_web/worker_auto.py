"""One automatic reconstruction stage per process; shares the existing GPU queue."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def emit(message, **values):
    print(
        "ASSEMBLY_EVENT "
        + json.dumps(dict(message=message, **values), allow_nan=False),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument(
        "phase",
        choices=[
            "depth",
            "ram",
            "auto_segment",
            "generate",
            "render",
            "match",
            "render_refined",
            "initialize",
            "assemble",
            "finalize",
        ],
    )
    args = parser.parse_args()
    spec = json.loads(args.request.read_text())
    phase = args.phase
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import random

    import numpy as np
    import torch

    random.seed(spec["options"]["seed"])
    np.random.seed(spec["options"]["seed"])
    torch.manual_seed(spec["options"]["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(spec["options"]["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    from scene_web.common.json_io import save_json

    started = time.perf_counter()
    emit(phase)
    if phase == "depth":
        from scene_web.reconstruction.moge_adapter import estimate_geometry

        estimate_geometry(spec)
    elif phase == "ram":
        from scene_web.segmentation.ram_adapter import serve_tags

        serve_tags(spec)
        return  # Parent auto_segment records the combined stage time.
    elif phase == "auto_segment":
        from scene_web.segmentation.auto_segment import segment

        segment(spec, emit)

    elif phase == "generate":
        from scene_web.reconstruction.asset_generation import generate_assets

        generate_assets(spec, emit)
    elif phase == "render":
        from scene_web.geometry.geometry_preparation import prepare_geometry

        prepare_geometry(spec, emit)
        from scene_web.assembly.watch import enabled, prepare_from_spec

        if enabled():
            prepare_from_spec(spec, emit)
        from scene_web.geometry.scene_rendering import render_matching_inputs

        render_matching_inputs(spec)
    elif phase == "match":
        from scene_web.reconstruction.pose_refinement import match

        match(spec, emit)
    elif phase == "render_refined":
        from scene_web.assembly.watch import enabled, first_stage
        from scene_web.geometry.scene_rendering import render_refined_inputs

        if enabled():
            first_stage(spec, emit)
        render_refined_inputs(spec)
        return  # Included in matching stage timing.
    elif phase in ("initialize", "assemble"):
        from scene_web.assembly import sequential_pipeline

        getattr(sequential_pipeline, phase)(spec, emit)
    else:
        from scene_web.assembly.scene_export import finalize

        finalize(spec, emit)
    path = Path(spec["directory"]) / "timing.json"
    timing = json.loads(path.read_text()) if path.exists() else {}
    elapsed = time.perf_counter() - started
    old = timing.get(phase, {})
    timing[phase] = {
        "seconds": old.get("seconds", 0.0) + elapsed,
        "last_seconds": elapsed,
        "calls": old.get("calls", 0) + 1,
        "scope": "Accumulated stage time including model load; each major stage runs separately.",
    }
    save_json(path, timing)
    emit(phase + " complete")


if __name__ == "__main__":
    main()
