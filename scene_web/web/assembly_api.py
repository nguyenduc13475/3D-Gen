"""Single-image automatic reconstruction, one GPU job at a time."""

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from scene_web.common.constants import (
    DEFAULT_COLLISION_WEIGHT,
    DEFAULT_CONTACT_DEPTH_RATIO,
    DEFAULT_CONTACT_EVIDENCE_THRESHOLD,
    DEFAULT_CONTACT_PIXEL_RATIO,
    DEFAULT_CORRESPONDENCE_WEIGHT,
    DEFAULT_DEPTH_TOLERANCE,
    DEFAULT_JOINT_BBOX_RATIO,
    DEFAULT_JOINT_CONTACT_GUIDANCE,
    DEFAULT_JOINT_CONTACT_RADIUS,
    DEFAULT_JOINT_GRAVITY_GUIDANCE,
    DEFAULT_JOINT_LR,
    DEFAULT_JOINT_PREVIEW_EVERY,
    DEFAULT_JOINT_VOLUME_SAMPLES,
    DEFAULT_MASK_MAX_TRIM,
    DEFAULT_RESIDUAL_DENSITY_THRESHOLD,
    DEFAULT_RESIDUAL_MAX_QUERIES,
    DEFAULT_RESIDUAL_SIGMA,
    DEFAULT_SEED,
    MAX_RESIDUAL_MASKS,
)
from scene_web.web.debug_bundle import debug_bundle
from scene_web.web.resume import available, backup_assembly, restore, validate_options
from scene_web.web.store import atomic_json

TOKEN = re.compile(r"^[a-f0-9]{32}$")
TRACE = re.compile(r"trace-[0-9]{5,}\.jpg")
WATCH = re.compile(r"object_[0-9]+-watch(?:-field|-anchors|-first)?\.json")
MAST3R_VISUALS = re.compile(
    r"object_[0-9]+-mast3r-(?:first|second)-(?:source|target|pairs)\.png|object_[0-9]+-mast3r-(?:first|second)-debug\.json"
)
PHASES = (
    ("depth", "MOGE"),
    ("auto_segment", "SAM3"),
    ("generate", "SAM3D"),
    ("render", "ASSEMBLY"),
    ("match", "MAST3R"),
    ("initialize", "ASSEMBLY"),
    ("assemble", "ASSEMBLY"),
    ("finalize", "ASSEMBLY"),
)
ARTIFACTS = {
    "watch.json",
    "watch-base.json",
    "watch-moge.json",
    "watch.glb",
    "contact-evidence-debug.json",
    "support-reference.json",
    "initialization.json",
    "pose-stages.json",
    "physics-debug.json",
    "contact-evidence.png",
    "scene.glb",
    "layout.glb",
    "sam3d.glb",
    "proxy-export.json",
    "report.json",
    "preview.png",
    "layout.png",
    "live-preview.png",
    "live-preview.json",
    "trace-index.json",
    "history.json",
    "run.log",
    "instances.png",
    "unresolved.png",
    "matched.json",
    "geometry.json",
    "matches.png",
    "debug-queries.png",
    "debug-structures.png",
    "structural-debug.json",
    "sequential-debug.json",
    "scene-frame.json",
    "residual-debug.npz",
    "aligned-pointcloud.npz",
    "debug-residual-ignored.png",
    "generation-selection.json",
    "insertion-result.json",
    "placed-state.json",
    "debug-candidates.jpg",
    "debug-selected.png",
    "mask-debug.json",
    "timing.json",
    "segmentation.json",
    "generation.json",
    "auto-objects.json",
    "auto-poses.json",
    "auto-masks.npz",
    "contact-evidence.json",
    "predicted_masks.npz",
    "assets.zip",
    "sam3d-layout.json",
}


class AssemblyOptions(BaseModel):
    collision_weight: float = Field(
        DEFAULT_COLLISION_WEIGHT, ge=0.0, le=10000.0, allow_inf_nan=False
    )
    correspondence_weight: float = Field(
        DEFAULT_CORRESPONDENCE_WEIGHT, ge=0.0, le=10000.0, allow_inf_nan=False
    )
    joint_bbox_ratio: float = Field(
        DEFAULT_JOINT_BBOX_RATIO, ge=2.0, le=8.0, allow_inf_nan=False
    )
    joint_preview_every: int = Field(DEFAULT_JOINT_PREVIEW_EVERY, ge=5, le=200)
    joint_lr: float = Field(DEFAULT_JOINT_LR, ge=0.001, le=0.1, allow_inf_nan=False)
    joint_volume_samples: int = Field(DEFAULT_JOINT_VOLUME_SAMPLES, ge=128, le=4096)
    contact_evidence_threshold: float = Field(
        DEFAULT_CONTACT_EVIDENCE_THRESHOLD, ge=0.0, le=1.0, allow_inf_nan=False
    )
    contact_pixel_ratio: float = Field(
        DEFAULT_CONTACT_PIXEL_RATIO, ge=0.0, le=1.0, allow_inf_nan=False
    )
    contact_depth_ratio: float = Field(
        DEFAULT_CONTACT_DEPTH_RATIO, ge=0.0, le=1.0, allow_inf_nan=False
    )
    joint_contact_guidance: float = Field(
        DEFAULT_JOINT_CONTACT_GUIDANCE, ge=0.0, le=1.0, allow_inf_nan=False
    )
    joint_gravity_guidance: float = Field(
        DEFAULT_JOINT_GRAVITY_GUIDANCE, ge=0.0, le=10000.0, allow_inf_nan=False
    )
    joint_contact_radius: float = Field(
        DEFAULT_JOINT_CONTACT_RADIUS,
        gt=0.0,
        le=0.25,
        allow_inf_nan=False,
    )
    model_config = ConfigDict(extra="forbid")
    mode: Literal["auto"] = "auto"
    mask_max_trim: float = Field(DEFAULT_MASK_MAX_TRIM, ge=0.0, le=0.9)
    residual_max_masks: int = Field(MAX_RESIDUAL_MASKS, ge=0, le=MAX_RESIDUAL_MASKS)
    residual_max_queries: int = Field(DEFAULT_RESIDUAL_MAX_QUERIES, ge=0, le=256)
    residual_sigma: float = Field(
        DEFAULT_RESIDUAL_SIGMA, ge=0.5, le=10, allow_inf_nan=False
    )
    residual_density_threshold: float = Field(
        DEFAULT_RESIDUAL_DENSITY_THRESHOLD, ge=0.05, le=0.99, allow_inf_nan=False
    )
    seed: int = Field(DEFAULT_SEED, ge=0, le=2147483647)
    resolution: Literal[192, 256, 384, 512] = 384
    depth_tolerance: float = Field(
        DEFAULT_DEPTH_TOLERANCE, ge=0.001, le=0.2, allow_inf_nan=False
    )


class ResumeRequest(BaseModel):
    phase: str
    source_job: str
    options: dict = Field(default_factory=dict)
    model_config = ConfigDict(extra="forbid")


class AssemblyQueue:
    def __init__(self, store):
        self.store = store
        self.pending = queue.Queue()
        self.closing = False
        self.process = None
        self.process_job = None
        self.executing_job = None
        self.process_lock = threading.Lock()
        self.cancelled = set()
        self.thread = None

    def folder(self, sid):
        self.store.read(sid)
        p = self.store.folder(sid) / "assembly"
        p.mkdir(exist_ok=True)
        return p

    def state(self, sid):
        p = self.folder(sid) / "state.json"
        return (
            json.loads(p.read_text())
            if p.exists()
            else {"assets": [], "status": "empty", "revision": 0}
        )

    def save(self, sid, state):
        atomic_json(self.folder(sid) / "state.json", state)

    def start(self):
        self.closing = False
        self.pending = queue.Queue()
        self.cancelled.clear()
        for p in self.store.static.glob("*/assembly/state.json"):
            state = json.loads(p.read_text())
            if state.get("status") in ("queued", "running"):
                state.update(status="interrupted", error="Server restarted; run again")
                atomic_json(p, state)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def mark(self, sid, jid, **updates):
        with self.store.lock:
            state = self.state(sid)
            if state.get("job") != jid or state.get("status") == "cancelled":
                return False
            state.update(updates)
            self.save(sid, state)
            return True

    def submit(self, sid, options, resume=None):
        with self.store.lock:
            if self.closing:
                raise RuntimeError("Server is shutting down")
            state = self.state(sid)
            if state.get("status") in ("queued", "running"):
                raise RuntimeError("An assembly job is already active")
            if self.executing_job and self.executing_job == state.get("job"):
                raise RuntimeError(
                    "Previous worker is still stopping; retry after it exits"
                )
            phases = [p for p, _ in PHASES]
            start = 0
            source = None
            if resume is not None:
                if resume.source_job != state.get("job") or not TOKEN.fullmatch(
                    resume.source_job
                ):
                    raise ValueError("Source run changed; refresh the page")
                source = self.folder(sid) / "runs" / resume.source_job
                if resume.phase not in available(
                    source, state.get("completed_phases", []), phases
                ):
                    raise ValueError(
                        "Required phase artifacts are unavailable; select an earlier phase"
                    )
                start = phases.index(resume.phase)
                previous = json.loads((source / "request.json").read_text())["options"]
                options = AssemblyOptions(
                    **dict(previous, **resume.options)
                ).model_dump()
                validate_options(previous, options, start, phases)
            jid = uuid.uuid4().hex
            directory = self.folder(sid) / "runs" / jid
            directory.mkdir(parents=True)
            shutil.copyfile(
                self.store.folder(sid) / "media.png", directory / "media.png"
            )
            spec = {
                "id": jid,
                "root": str(self.store.root),
                "directory": str(directory),
                "assets": [],
                "options": options,
            }
            try:
                if source is not None:
                    spec["resumed_from"] = {
                        "job": resume.source_job,
                        "phase": resume.phase,
                    }
                atomic_json(directory / "request.json", spec)
            except Exception:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            state.update(
                job=jid,
                status="queued",
                error=None,
                progress="Queued",
                result=None,
                phase=None,
                completed_phases=[],
                options=options,
                resumed_from=spec.get("resumed_from"),
                metrics=None,
            )
            self.save(sid, state)
            self.pending.put((sid, spec))
            return state

    def terminate(self, expected_job=None):
        with self.process_lock:
            if expected_job is not None and self.process_job != expected_job:
                return
            process = self.process
            if process is None:
                return
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # The phase may have spawned RAM or MASt3R children in its group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)

    def cancel(self, sid):
        with self.store.lock:
            state = self.state(sid)
            if state.get("status") not in ("queued", "running"):
                return state
            jid = state["job"]
            self.cancelled.add(jid)
            state.update(status="cancelled", progress="Cancelled")
            self.save(sid, state)
        self.terminate(expected_job=jid)
        return state

    def stopped(self, jid):
        return self.closing or jid in self.cancelled

    def run_phase(self, sid, jid, directory, phase, env, child_env, log):
        executable = os.environ.get(
            f"SCENE_{env}_PYTHON", f"/venv/scene-{env.lower()}/bin/python"
        )
        self.mark(sid, jid, progress=phase, phase=phase)
        with self.process_lock:
            if self.stopped(jid):
                return False
            process = subprocess.Popen(
                [
                    executable,
                    "-u",
                    str(self.store.root / "scene_web/worker_auto.py"),
                    str(directory / "request.json"),
                    phase,
                ],
                cwd=self.store.root,
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            self.process, self.process_job = process, jid
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if line.startswith("ASSEMBLY_EVENT "):
                    event = json.loads(line.split(" ", 1)[1])
                    self.mark(
                        sid, jid, progress=event.get("message", phase), metrics=event
                    )
            code = process.wait()
            if self.stopped(jid):
                return False
            if code:
                raise RuntimeError(f"{phase} failed (exit {code}); open run.log")
            return True
        except BaseException:
            self.terminate(expected_job=jid)
            raise
        finally:
            process.stdout.close()
            with self.process_lock:
                self.process = self.process_job = None

    def run_job(self, sid, spec):
        jid = spec["id"]
        if self.stopped(jid) or not self.mark(sid, jid, status="running"):
            return
        started = time.perf_counter()
        directory = Path(spec["directory"])
        child_env = os.environ.copy()
        child_env.pop("PYTHONPATH", None)
        child_env.pop("PYTHONHOME", None)
        child_env["PYTHONHASHSEED"] = str(spec["options"]["seed"])
        child_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            child_env.setdefault(key, "4")
        phases = [p for p, _ in PHASES]
        start = (
            phases.index(spec["resumed_from"]["phase"]) if "resumed_from" in spec else 0
        )
        completed = phases[:start]
        with (directory / "run.log").open("a") as log:
            if "resumed_from" in spec:
                self.mark(sid, jid, progress="Restoring cached phase outputs")
                source = directory.parent / spec["resumed_from"]["job"]
                spec["assets"] = restore(
                    source, directory, start, phases, spec["options"]
                )
                atomic_json(directory / "request.json", spec)
                if self.stopped(jid):
                    return
                self.mark(sid, jid, completed_phases=list(completed))
            if start:
                log.write(
                    f"Reused {', '.join(completed)} from {spec['resumed_from']['job']}\n"
                )
                log.flush()
            for phase, env in PHASES[start:]:
                if self.stopped(jid):
                    return
                if phase == "assemble":
                    backup_assembly(directory)
                if self.stopped(jid) or not self.run_phase(
                    sid, jid, directory, phase, env, child_env, log
                ):
                    return
                completed.append(phase)
                self.mark(sid, jid, completed_phases=list(completed))
        if not self.stopped(jid):
            path = directory / "report.json"
            report = json.loads(path.read_text())
            report["resumed_from"] = spec.get("resumed_from")
            report["wall_seconds_including_process_startup"] = (
                time.perf_counter() - started
            )
            atomic_json(path, report)
            self.mark(sid, jid, status="ready", progress="Completed", result=report)

    def loop(self):
        while True:
            item = self.pending.get()
            if item is None or self.closing:
                return
            sid, spec = item
            jid = spec["id"]
            with self.store.lock:
                self.executing_job = jid
            try:
                self.run_job(sid, spec)
            except Exception as exc:
                if not self.closing:
                    self.mark(sid, jid, status="error", error=str(exc))
            finally:
                with self.store.lock:
                    self.executing_job = None
                    self.cancelled.discard(jid)

    def close(self):
        with self.store.lock:
            self.closing = True
        self.terminate()
        self.pending.put(None)
        if self.thread is not None:
            self.thread.join()


def register_assembly(app, store):
    jobs = AssemblyQueue(store)

    @app.get("/api/scenes/{sid}/assembly")
    def state(sid: str):
        with store.lock:
            result = jobs.state(sid)
            jid = result.get("job")
            # The UI should not request an artifact before it exists.
            result["watch_ready"] = bool(
                jid
                and TOKEN.fullmatch(jid)
                and (jobs.folder(sid) / "runs" / jid / "watch-base.json").is_file()
            )
            result["watch_manifest"] = (
                "watch.json"
                if jid
                and TOKEN.fullmatch(jid)
                and (jobs.folder(sid) / "runs" / jid / "watch.json").is_file()
                else "watch-base.json"
            )
            result["restart_phases"] = []
            if (
                jid
                and TOKEN.fullmatch(jid)
                and jid != jobs.executing_job
                and result.get("status") not in ("queued", "running")
            ):
                source = jobs.folder(sid) / "runs" / jid
                result["restart_phases"] = available(
                    source, result.get("completed_phases", []), [p for p, _ in PHASES]
                )
                if (source / "request.json").is_file():
                    try:
                        result["options"] = json.loads(
                            (source / "request.json").read_text()
                        )["options"]
                    except (OSError, ValueError, KeyError):
                        result["restart_phases"] = []
            return result

    @app.get("/api/scenes/{sid}/assembly/runs/{jid}/observations/{kind}.png")
    def observation_preview(sid: str, jid: str, kind: str, pair: int = 0):
        from scene_web.web.observation_previews import (
            contact_preview,
            depth_preview,
            reference_preview,
        )

        if not TOKEN.fullmatch(jid) or kind not in ("depth", "contact", "reference"):
            raise HTTPException(404, "Unknown observation preview")
        folder = jobs.folder(sid) / "runs" / jid
        try:
            body = (
                depth_preview(folder)
                if kind == "depth"
                else reference_preview(folder, pair)
                if kind == "reference"
                else contact_preview(folder, pair)
            )
        except (FileNotFoundError, KeyError, ValueError, OSError):
            raise HTTPException(404, "Observation preview unavailable") from None
        return Response(
            body,
            media_type="image/png",
            headers={
                "Cache-Control": "no-store"
                if kind == "reference"
                else "private, max-age=3600"
            },
        )

    @app.get("/api/scenes/{sid}/assembly/runs/{jid}/report-images")
    def report_image_catalogue(sid: str, jid: str):
        from scene_web.web.report_images import catalogue

        if not TOKEN.fullmatch(jid):
            raise HTTPException(404, "Unknown run")
        folder = jobs.folder(sid) / "runs" / jid
        if not folder.is_dir():
            raise HTTPException(404, "Unknown run")
        return {
            "images": [
                {k: item[k] for k in ("name", "group", "label", "note")}
                for item in catalogue(folder).values()
            ]
        }

    @app.get("/api/scenes/{sid}/assembly/runs/{jid}/report-images/{name}")
    def report_image(sid: str, jid: str, name: str, group: str | None = None):
        from scene_web.web.report_images import (
            GROUPS,
            archive,
            catalogue,
            render,
            safe_file,
        )

        if not TOKEN.fullmatch(jid):
            raise HTTPException(404, "Unknown run")
        folder = jobs.folder(sid) / "runs" / jid
        if not folder.is_dir():
            raise HTTPException(404, "Unknown run")
        items = catalogue(folder)
        if name == "all.zip":
            if group is not None and group not in GROUPS:
                raise HTTPException(400, "Unknown image group")
            result = archive(folder, items, group)

            def chunks():
                try:
                    while block := result.read(1024 * 1024):
                        yield block
                finally:
                    result.close()

            return StreamingResponse(
                chunks(),
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="report-images-{jid}.zip"'
                },
            )
        if name not in items:
            raise HTTPException(404, "Unknown report image")
        item = items[name]
        try:
            if item["mode"] == "file":
                if not safe_file(folder, name):
                    raise FileNotFoundError(name)
                return FileResponse(
                    folder / name,
                    media_type="image/jpeg" if name.endswith(".jpg") else "image/png",
                )
            return Response(render(folder, item), media_type="image/png")
        except (OSError, ValueError, KeyError, IndexError, StopIteration, TypeError):
            raise HTTPException(404, "Image unavailable in this run") from None

    @app.post("/api/scenes/{sid}/assembly/run")
    def run(sid: str, body: AssemblyOptions):
        return jobs.submit(sid, body.model_dump())

    @app.post("/api/scenes/{sid}/assembly/resume")
    def resume(sid: str, body: ResumeRequest):
        return jobs.submit(sid, None, resume=body)

    @app.post("/api/scenes/{sid}/assembly/cancel")
    def cancel(sid: str):
        return jobs.cancel(sid)

    @app.get("/api/scenes/{sid}/assembly/runs/{jid}/{filename}")
    def artifact(sid: str, jid: str, filename: str):
        if not TOKEN.fullmatch(jid):
            raise KeyError("Unknown run")
        folder = jobs.folder(sid) / "runs" / jid
        # On-demand exact optimizer grid; no new artifacts or GPU work.
        match = re.fullmatch(r"(object_[0-9]+)-watch-sdf\.bin", filename)
        if match:
            import numpy as np

            aid = match.group(1)
            path = folder / f"{aid}-geometry.npz"
            if not path.is_file() or not (folder / f"{aid}-watch-field.json").is_file():
                raise KeyError("SDF not available")
            with np.load(path, allow_pickle=False) as cache:
                grid = np.asarray(cache["sdf"], dtype="<f4", order="C")
            return Response(grid.tobytes(), media_type="application/octet-stream")
        if filename in {
            "scene-viewer-v1.glb",
            "layout-viewer-v1.glb",
            "sam3d-viewer-v1.glb",
        }:
            # Compatibility URL, but never perform simplification in an HTTP request.
            if not (folder / "proxy-export.json").is_file():
                raise HTTPException(
                    409, "Run Finalize again to export lightweight GLBs."
                )
            path = folder / filename.replace("-viewer-v1", "")
            if not path.is_file():
                raise KeyError("Artifact not ready")
            return FileResponse(path, media_type="model/gltf-binary")
        if filename == "debug-bundle.zip":
            if not folder.is_dir():
                raise KeyError("Unknown run")
            archive = debug_bundle(folder)

            def chunks():
                try:
                    while block := archive.read(1024 * 1024):
                        yield block
                finally:
                    archive.close()

            return StreamingResponse(
                chunks(),
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="debug-{jid}.zip"'
                },
            )
        if (
            filename not in ARTIFACTS
            and not TRACE.fullmatch(filename)
            and not WATCH.fullmatch(filename)
            and not MAST3R_VISUALS.fullmatch(filename)
        ):
            raise KeyError("Unknown artifact")
        path = folder / filename
        if not path.is_file():
            raise KeyError("Artifact not ready")
        return FileResponse(path)

    return jobs
