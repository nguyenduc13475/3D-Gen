"""Reuse completed phase artifacts in a fresh run; never mutate the source run."""

import json
import re
import shutil

from scene_web.web.store import atomic_json

# Assembly compacts these inputs in place. Preserve them before it starts.
MUTABLE = (
    "request.json",
    "auto-objects.json",
    "auto-masks.npz",
    "generation.json",
    "geometry.json",
    "instances.npz",
)
BACKUP = "before-assembly"

# Explicit stage ownership prevents stale outputs from failed/repeated stages.
FILES = (
    ("geometry.npz",),
    (
        "auto-objects.json",
        "auto-masks.npz",
        "scene-frame.json",
        "contact-evidence.json",
        "segmentation.json",
        "instances.png",
        "unresolved.png",
        "residual-debug.npz",
        "aligned-pointcloud.npz",
        "structural-debug.json",
        "contact-evidence-debug.json",
        "contact-evidence.png",
        "debug-queries.png",
        "debug-structures.png",
        "debug-candidates.jpg",
        "mask-debug.json",
        "debug-selected.png",
        "debug-residual-ignored.png",
        "ram-tags.json",
    ),
    ("generation.json", "sam3d-layout.json"),
    (
        "geometry.json",
        "observations.npz",
        "reference.png",
        "instances.npz",
        "watch-base.json",
        "watch-moge.json",
        "watch.glb",
    ),
    ("matched.json", "matches.png", "second-matched.json"),
    ("initialization.json", "auto-poses.json"),
    (
        "trace-index.json",
        "live-preview.png",
        "live-preview.json",
        "support-reference.json",
        "generation-selection.json",
        "sequential-debug.json",
        "placed-state.json",
        "insertion-result.json",
        "watch.json",
    ),
)
REQUIRED = (
    ("geometry.npz",),
    (
        "auto-objects.json",
        "auto-masks.npz",
        "scene-frame.json",
        "contact-evidence.json",
        "segmentation.json",
    ),
    ("generation.json", "sam3d-layout.json"),
    ("geometry.json", "observations.npz", "reference.png", "instances.npz"),
    ("matched.json", "second-matched.json"),
    FILES[5],
    ("generation-selection.json", "sequential-debug.json", "placed-state.json"),
)
ASSET = r"(?:object|plane)_\d+"
PATTERNS = {
    1: re.compile(r"report-(?:ram|residual|semantic|structure)-[a-z0-9-]+\.png"),
    2: re.compile(ASSET + r"\.glb"),
    3: re.compile(
        ASSET + r"-(?:geometry\.npz|watch-field\.json|aligned-camera\.(?:png|npz))"
    ),
    4: re.compile(
        ASSET
        + r"-(?:refined-camera\.(?:png|npz)|(?:first-)?correspondence\.npz|matches-second\.png|mast3r-(?:first|second)-(?:source|target|pairs)\.png|mast3r-(?:first|second)-debug\.json|mast3r-second\.json|watch-first\.json)"
    ),
    6: re.compile(
        ASSET
        + r"-(?:mapped-target\.npz|reference-frame\.json|reference-correspondence\.npz|watch(?:-anchors)?\.json)|trace-\d{5,}\.jpg"
    ),
}
# Earliest phase consuming each request option (seed conservatively invalidates all).
OPTION_PHASE = {
    "seed": 0,
    "mode": 0,
    "mask_max_trim": 1,
    "residual_max_masks": 1,
    "residual_max_queries": 1,
    "residual_sigma": 1,
    "residual_density_threshold": 1,
    "contact_evidence_threshold": 1,
    "contact_pixel_ratio": 1,
    "contact_depth_ratio": 1,
    "resolution": 3,
    "joint_volume_samples": 3,
    "joint_bbox_ratio": 6,
    "joint_lr": 6,
    "joint_preview_every": 6,
    "collision_weight": 6,
    "correspondence_weight": 6,
    "joint_contact_guidance": 6,
    "joint_gravity_guidance": 6,
    "joint_contact_radius": 6,
    "depth_tolerance": 7,
}


def read(path):
    return json.loads(path.read_text())


def backup_assembly(folder):
    dest = folder / BACKUP
    if dest.is_dir():
        return
    tmp = folder / (BACKUP + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for name in MUTABLE:
        shutil.copy2(folder / name, tmp / name)
    tmp.rename(dest)


def input_path(source, name, start):
    saved = source / BACKUP / name
    return (
        saved if start <= 6 and name in MUTABLE and saved.is_file() else source / name
    )


def available(source, completed, phases):
    """Legacy runs are reusable unless assembly discarded original assets."""
    result = [phases[0]]
    for i in range(1, len(phases)):
        if list(completed[:i]) != list(phases[:i]):
            break
        if any(
            not input_path(source, n, i).is_file()
            for stage in REQUIRED[:i]
            for n in stage
        ):
            continue
        if 2 <= i <= 6:
            try:
                rows = read(input_path(source, "auto-objects.json", i))
                seg = read(source / "segmentation.json")
                if len(rows) != seg["object_count"]:
                    continue
                if i >= 3:
                    req = read(input_path(source, "request.json", i))
                    if [a["id"] for a in req["assets"]] != [a["id"] for a in rows]:
                        continue
                    if any(not (source / f"{a['id']}.glb").is_file() for a in rows):
                        continue
                if i >= 4:
                    meta = read(input_path(source, "geometry.json", i))
                    if [a["id"] for a in meta["assets"]] != [a["id"] for a in rows]:
                        continue
                    if any(
                        not (source / f"{a['id']}-geometry.npz").is_file() for a in rows
                    ):
                        continue
                if i >= 5:
                    second = read(source / "second-matched.json")
                    solids = [
                        a["id"] for a in meta["assets"] if a.get("kind") != "plane"
                    ]
                    if set(second) != set(solids) or any(
                        second[aid].get("pose")
                        and not (source / f"{aid}-correspondence.npz").is_file()
                        for aid in solids
                    ):
                        continue
                if i == 6 and read(source / "initialization.json")["index_ids"] != [
                    a["id"] for a in rows
                ]:
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if i == 7:
            try:
                req = read(source / "request.json")
                ids = [a["id"] for a in req["assets"]]
                meta = read(source / "geometry.json")
                if not ids or ids != [a["id"] for a in meta["assets"]]:
                    continue
                if ids != [a["id"] for a in read(source / "auto-objects.json")]:
                    continue
                if any(
                    not (source / f"{aid}{suffix}").is_file()
                    for aid in ids
                    for suffix in (".glb", "-geometry.npz")
                ):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
        result.append(phases[i])
    return result


def validate_options(previous, options, start, phases):
    from scene_web.common.constants import (
        DEFAULT_COLLISION_WEIGHT,
        DEFAULT_CONTACT_DEPTH_RATIO,
        DEFAULT_CONTACT_PIXEL_RATIO,
        DEFAULT_CORRESPONDENCE_WEIGHT,
    )

    defaults = {
        "collision_weight": DEFAULT_COLLISION_WEIGHT,
        "correspondence_weight": DEFAULT_CORRESPONDENCE_WEIGHT,
        "contact_pixel_ratio": DEFAULT_CONTACT_PIXEL_RATIO,
        "contact_depth_ratio": DEFAULT_CONTACT_DEPTH_RATIO,
    }
    for key, value in options.items():
        if (
            previous.get(key, defaults.get(key)) != value
            and OPTION_PHASE.get(key, 0) < start
        ):
            raise ValueError(
                f"{key} changed; rerun from {phases[OPTION_PHASE.get(key, 0)]} or earlier"
            )


def restore(source, dest, start, phases, options):
    validate_options(read(source / "request.json")["options"], options, start, phases)
    for i in range(start):
        for name in FILES[i]:
            path = input_path(source, name, start)
            if path.is_file():
                shutil.copy2(path, dest / name)
        pattern = PATTERNS.get(i)
        if pattern:
            for path in source.iterdir():
                if path.is_file() and pattern.fullmatch(path.name):
                    shutil.copy2(path, dest / path.name)
    if start == 7 and (source / BACKUP).is_dir():
        shutil.copytree(source / BACKUP, dest / BACKUP)
    timing = read(source / "timing.json") if (source / "timing.json").is_file() else {}
    atomic_json(
        dest / "timing.json", {p: timing[p] for p in phases[:start] if p in timing}
    )
    return (
        read(input_path(source, "request.json", start))["assets"] if start >= 3 else []
    )
