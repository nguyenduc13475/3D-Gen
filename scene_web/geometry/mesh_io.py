"""Trimesh scene extraction and GLB camera export."""

import json
import math
import struct
from pathlib import Path

import numpy as np


def iter_mesh_parts(scene):
    """Extract mesh instances in the GLB scene coordinate system."""
    for node in scene.graph.nodes_geometry:
        matrix, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(matrix)
        yield mesh


def load_mesh_parts(path):
    """Load GLB mesh instances with their scene transforms applied."""
    import trimesh

    scene = trimesh.load(str(path), force="scene", process=False)
    return list(iter_mesh_parts(scene))


def load_normalized_parts(folder, asset):
    """Load mesh parts and apply the previously computed normalization."""
    parts = load_mesh_parts(Path(folder) / f"{asset['id']}.glb")
    norm = np.asarray(asset["normalization"])
    for mesh in parts:
        mesh.apply_transform(norm)
    return parts


def add_camera(glb, report):
    # glTF has no principal-point offset. Save a standard centred camera and
    # the exact calibrated projection in extras for the web viewer.
    length, kind = struct.unpack_from("<I4s", glb, 12)
    if kind != b"JSON":
        raise ValueError("Invalid exported GLB")
    tree = json.loads(glb[20 : 20 + length])
    k = np.asarray(report["K"])
    w, h = report["image_size_wh"]
    camera_index = len(tree.setdefault("cameras", []))
    tree["cameras"].append(
        {
            "name": "MoGe reference camera",
            "type": "perspective",
            "perspective": {
                "yfov": 2 * math.atan(h / (2 * k[1, 1])),
                "aspectRatio": w / h,
                "znear": report["near"],
                "zfar": report["far"],
            },
            "extras": {
                "K": report["K"],
                "image_size_wh": [w, h],
                "exact_projection": report["projection"],
            },
        }
    )
    node_index = len(tree.setdefault("nodes", []))
    tree["nodes"].append(
        {
            "name": "MoGe reference camera",
            "camera": camera_index,
            "matrix": np.asarray(report.get("camera_to_world", np.eye(4)))
            .T.ravel()
            .tolist(),
        }
    )
    tree["scenes"][tree.get("scene", 0)].setdefault("nodes", []).append(node_index)
    encoded = json.dumps(tree, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    tail = glb[20 + length :]
    return (
        struct.pack("<4sII", b"glTF", 2, 20 + len(encoded) + len(tail))
        + struct.pack("<I4s", len(encoded), b"JSON")
        + encoded
        + tail
    )
