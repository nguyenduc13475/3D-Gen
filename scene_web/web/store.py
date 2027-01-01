from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

ID = re.compile(r"^[a-f0-9]{12}$")


def now():
    return datetime.now(UTC).isoformat()


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.static = self.root / "static"
        self.static.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def folder(self, sid):
        if not ID.fullmatch(sid):
            raise KeyError("Scene ID không hợp lệ")
        return self.static / sid

    def read(self, sid):
        try:
            return json.loads((self.folder(sid) / "scene.json").read_text())
        except FileNotFoundError:
            raise KeyError("Không tìm thấy scene") from None

    def save(self, scene):
        scene["updated_at"] = now()
        atomic_json(self.folder(scene["id"]) / "scene.json", scene)

    def create(self, image, filename):
        with self.lock:
            sid = uuid.uuid4().hex[:12]
            directory = self.folder(sid)
            directory.mkdir()
            image.save(directory / "media.png")
            thumbnail = image.copy()
            thumbnail.thumbnail((640, 420))
            thumbnail.save(directory / "thumbnail.jpg", quality=85)
            scene = {
                "id": sid,
                "name": Path(filename).stem[:100] or "Untitled scene",
                "original_filename": filename[:180],
                "width": image.width,
                "height": image.height,
                "media": "media.png",
                "kind": "image",
                "created_at": now(),
                "updated_at": now(),
            }
            self.save(scene)
            return scene

    def public(self, scene):
        return dict(scene, artifacts=["media.png", "thumbnail.jpg"])

    def list_scenes(self):
        with self.lock:
            scenes = []
            for path in self.static.glob("*/scene.json"):
                if ID.fullmatch(path.parent.name):
                    try:
                        scenes.append(self.public(self.read(path.parent.name)))
                    except (OSError, ValueError, KeyError):
                        continue
            return sorted(scenes, key=lambda s: s["created_at"], reverse=True)
