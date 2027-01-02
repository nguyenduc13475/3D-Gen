"""Manage the RAM++ worker and read its image-conditioned tags."""

import json
import os
import subprocess
from pathlib import Path


class RamSession:
    """One RAM++ process per segmentation; one request/response per RGB crop."""

    def __init__(self, spec):
        self.spec = spec
        self.process = None

    def __enter__(self):
        root = Path(self.spec["root"]).resolve()
        request = Path(self.spec["directory"]).resolve() / "request.json"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        self.process = subprocess.Popen(
            [
                env.get("SCENE_RAM_PYTHON", "/venv/scene-ram/bin/python"),
                "-u",
                str(root / "scene_web/worker_auto.py"),
                str(request),
                "ram",
            ],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def query(self, box, emit):
        p = self.process
        p.stdin.write(json.dumps(list(box)) + "\n")
        p.stdin.flush()
        for line in p.stdout:
            if line.strip() == "RAM_VIEW_READY":
                output = Path(self.spec["directory"]) / "ram-tags.json"
                report = json.loads(output.read_text())
                emit(f"RAM++: {len(report['tags'])} tags")
                return report["tags"], report
            print("RAM++: " + line.rstrip(), flush=True)
        raise RuntimeError(f"RAM++ worker stopped (exit {p.wait()})")

    def close(self):
        p = self.process
        if p is None:
            return
        self.process = None
        try:
            p.stdin.close()
            for line in p.stdout:
                print("RAM++: " + line.rstrip(), flush=True)
            if p.wait():
                raise RuntimeError(f"RAM++ worker failed (exit {p.returncode})")
        finally:
            p.stdout.close()
            if p.poll() is None:
                p.kill()
                p.wait()

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        elif self.process is not None:
            p = self.process
            self.process = None
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()
