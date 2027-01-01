"""Export a common prediction manifest from an existing scene-web run (no inference)."""

import argparse
from pathlib import Path

import numpy as np
from prepare import read, save


def export(run, output, stage):
    report = read(run / "report.json")
    geometry = read(run / "geometry.json")
    assets = geometry["assets"]
    by_id = {x["id"]: x for x in report["objects"]}
    poses = (
        read(run / "pose-stages.json")["reference"]["poses"]
        if stage == "layout"
        else None
    )
    objects = []
    for i, a in enumerate(assets):
        aid = a["id"]
        if aid not in by_id:
            continue
        mat = (
            np.asarray(poses[i]["matrix"]) @ np.asarray(a["normalization"])
            if poses is not None
            else np.asarray(by_id[aid]["transform_original"])
        )
        objects.append(
            {
                "id": aid,
                "kind": "structure" if a.get("kind") == "plane" else "solid",
                "path": str((run / f"{aid}.glb").resolve()),
                "transform": mat.tolist(),
            }
        )
    save(
        output,
        {
            "coordinate_space": "gl_camera_metres",
            "objects": objects,
            "K": report["K"],
            "image_size_wh": report["image_size_wh"],
            "up": geometry["gravity"]["up"],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=["full", "layout"], default="full")
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    export(a.run.resolve(), a.output, a.stage)
