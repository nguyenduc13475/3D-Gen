"""On-demand bounded run snapshot using an explicit artifact allowlist."""

import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path

# Explicit allowlist: never archive the repository, .env or access token.
JSON_FILES = [
    "watch.json",
    "watch-base.json",
    "watch-moge.json",
    "trace-index.json",
    "live-preview.json",
    "contact-evidence-debug.json",
    "initialization.json",
    "structural-debug.json",
    "sequential-debug.json",
    "scene-frame.json",
    "history.json",
    "placed-state.json",
    "insertion-result.json",
    "ram-tags.json",
    "generation-selection.json",
    "request.json",
    "report.json",
    "contact-evidence.json",
    "pose-stages.json",
    "physics-debug.json",
    "mask-debug.json",
    "segmentation.json",
    "support-reference.json",
    "auto-objects.json",
    "auto-poses.json",
    "sam3d-layout.json",
    "generation.json",
    "timing.json",
    "geometry.json",
    "matched.json",
    "second-matched.json",
]
IMAGE_FILES = [
    "live-preview.png",
    "debug-residual-ignored.png",
    "media.png",
    "reference.png",
    "instances.png",
    "unresolved.png",
    "debug-selected.png",
    "debug-queries.png",
    "debug-structures.png",
    "debug-candidates.jpg",
    "contact-evidence.png",
    "sam3d.png",
    "layout.png",
    "preview.png",
    "matches.png",
]
ARRAY_FILES = [
    "residual-debug.npz",
    "aligned-pointcloud.npz",
    "observations.npz",
    "auto-masks.npz",
    "geometry.npz",
]


FILE_LIMIT = 24 * 1024 * 1024
TOTAL_LIMIT = 96 * 1024 * 1024
LOG_LIMIT = 2 * 1024 * 1024


def debug_bundle(folder):
    folder = Path(folder).resolve()
    names = sorted(p.name for p in folder.iterdir())
    geometry = [
        n for n in names if re.fullmatch(r"(?:object|plane)_[0-9]{3}-geometry\.npz", n)
    ]
    matching = [
        n
        for n in names
        if re.fullmatch(
            r"object_[0-9]{3}-(?:(?:first-correspondence|correspondence|reference-correspondence|mapped-target|aligned-camera|refined-camera)\.npz"
            r"|(?:reference-frame|mast3r-second|mast3r-(?:first|second)-debug|watch(?:-anchors|-field|-first)?)\.json"
            r"|(?:mapped-target|matches-second|aligned-camera|refined-camera|mast3r-(?:first|second)-(?:source|target|pairs))\.png)",
            n,
        )
    ]
    traces = [n for n in names if re.fullmatch(r"trace-[0-9]{5,}\.jpg", n)]
    report_images = [
        n
        for n in names
        if re.fullmatch(
            r"report-(?:ram|residual|semantic|structure)-[a-z0-9-]+\.png", n
        )
    ]
    manifest = {
        "run": folder.name,
        "files": [],
        "missing": [],
        "skipped": [],
        "note": "Snapshot at download time; running jobs may have incomplete stages. "
        "No GLB meshes or model weights. Geometry NPZ contains collision data. "
        "Geometric diagnostics do not certify physical stability.",
    }
    used = 0
    result = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    try:
        with zipfile.ZipFile(
            result, "w", zipfile.ZIP_DEFLATED, compresslevel=5
        ) as archive:
            for name in (
                JSON_FILES
                + [n for n in matching if "-watch" in n]
                + ARRAY_FILES
                + IMAGE_FILES
                + report_images
                + ["run.log"]
                + geometry
                + [n for n in matching if "-watch" not in n]
                + traces[-120:]
            ):
                path = folder / name
                if path.is_symlink() or path.resolve().parent != folder:
                    manifest["skipped"].append(
                        {"file": name, "reason": "not_regular_run_file"}
                    )
                    continue
                try:
                    if not path.is_file():
                        manifest["missing"].append(name)
                        continue
                    size = path.stat().st_size
                    limit = min(
                        LOG_LIMIT if name == "run.log" else FILE_LIMIT,
                        TOTAL_LIMIT - used,
                    )
                    if name != "run.log" and size > limit:
                        manifest["skipped"].append(
                            {"file": name, "bytes": size, "reason": "size_limit"}
                        )
                        continue
                    with path.open("rb") as source:
                        if name == "run.log":
                            source.seek(max(0, size - LOG_LIMIT))
                        data = source.read(limit + 1)
                except OSError as error:
                    manifest["skipped"].append(
                        {"file": name, "reason": type(error).__name__}
                    )
                    continue
                if len(data) > limit:
                    manifest["skipped"].append({"file": name, "reason": "size_limit"})
                    continue
                if name == "request.json":
                    try:
                        request = json.loads(data)
                        if not isinstance(request, dict):
                            raise ValueError("Expected JSON object")
                        data = json.dumps(
                            {
                                "id": request.get("id"),
                                "options": request.get("options", {}),
                            },
                            indent=2,
                        ).encode()
                    except ValueError:
                        manifest["skipped"].append(
                            {"file": name, "reason": "incomplete_json"}
                        )
                        continue
                    if used + len(data) > TOTAL_LIMIT or len(data) > FILE_LIMIT:
                        manifest["skipped"].append(
                            {"file": name, "reason": "size_limit"}
                        )
                        continue
                compression = (
                    zipfile.ZIP_STORED
                    if path.suffix in {".png", ".jpg", ".npz"}
                    else zipfile.ZIP_DEFLATED
                )
                archive.writestr(name, data, compress_type=compression)
                used += len(data)
                manifest["files"].append(
                    {
                        "file": name,
                        "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "tail_only": name == "run.log" and size > len(data),
                    }
                )
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        result.seek(0)
        return result
    except BaseException:
        result.close()
        raise
