from __future__ import annotations

import base64
import fcntl
import io
import os
import secrets
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from scene_web.web.assembly_api import register_assembly
from scene_web.web.store import Store

MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 20_000_000
UI = Path(__file__).parent / "ui"


def create_app(root=None):
    root = Path(
        root or os.environ.get("SCENE_ROOT", Path(__file__).resolve().parents[1])
    ).resolve()
    store = Store(root)

    @asynccontextmanager
    async def lifespan(app):
        (root / ".scene_web").mkdir(parents=True, exist_ok=True)
        with (root / ".scene_web/web.lock").open("a") as lockfile:
            try:
                fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "Web đã chạy. Chỉ dùng một server với workers=1."
                ) from None
            try:
                assembly_jobs.start()
                yield
            finally:
                assembly_jobs.close()

    app = FastAPI(
        title="3D Gen Workspace", lifespan=lifespan, docs_url=None, redoc_url=None
    )
    assembly_jobs = register_assembly(app, store)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        token = os.environ.get("SCENE_WEB_TOKEN", "")
        if token:
            try:
                scheme, value = request.headers.get("authorization", "").split(" ", 1)
                user, password = (
                    base64.b64decode(value, validate=True).decode().split(":", 1)
                )
                authenticated = (
                    scheme.lower() == "basic"
                    and secrets.compare_digest(user.encode(), b"scene")
                    and secrets.compare_digest(password.encode(), token.encode())
                )
            except (ValueError, UnicodeError):
                authenticated = False
            if not authenticated:
                return Response(
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="3D Gen"'},
                )
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse(
                {"detail": "Cross-site request rejected"}, status_code=403
            )
        try:
            if (
                int(request.headers.get("content-length", "0"))
                > MAX_BYTES + 1024 * 1024
            ):
                return JSONResponse(
                    {"detail": f"File limit: {MAX_BYTES // (1024 * 1024)} MiB"},
                    status_code=413,
                )
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    @app.exception_handler(KeyError)
    async def not_found(request, error):
        return JSONResponse({"detail": str(error).strip("'")}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(RuntimeError)
    async def conflict(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": "0.4.0", "capabilities": ["single_image_auto"]}

    @app.get("/api/scenes")
    def scenes():
        return store.list_scenes()

    @app.post("/api/scenes", status_code=201)
    def upload(file: Annotated[UploadFile, File()]):
        try:
            content = file.file.read(MAX_BYTES + 1)
            if len(content) > MAX_BYTES:
                raise HTTPException(413, "File tối đa 32 MB")
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(content)) as source:
                    if source.format not in ("PNG", "JPEG", "WEBP"):
                        raise HTTPException(415, "Chỉ hỗ trợ PNG, JPG và WEBP.")
                    if (
                        source.width * source.height > MAX_PIXELS
                        or min(source.size) < 16
                    ):
                        raise HTTPException(
                            413, "Ảnh cần ít nhất 16×16 và tối đa 20 megapixel."
                        )
                    source = ImageOps.exif_transpose(source)
                    # Match the preview and inference coordinate system; flatten alpha onto white.
                    rgba = source.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    image = Image.alpha_composite(background, rgba).convert("RGB")
        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):
            raise HTTPException(
                415, "Không đọc được ảnh; dùng PNG, JPG hoặc WEBP hợp lệ."
            )
        finally:
            file.file.close()
        return store.public(store.create(image, file.filename or "Untitled"))

    @app.get("/api/scenes/{sid}")
    def get_scene(sid: str):
        with store.lock:
            return store.public(store.read(sid))

    @app.get("/static/{sid}/{filename:path}")
    def artifact(sid: str, filename: str):
        store.read(sid)
        if filename not in {"media.png", "thumbnail.jpg"}:
            raise KeyError("Không tìm thấy artifact")
        path = store.folder(sid) / filename
        if not path.is_file():
            raise KeyError("Artifact chưa được tạo")
        return FileResponse(path)

    app.mount("/ui", StaticFiles(directory=UI), name="ui")

    @app.get("/")
    @app.get("/new")
    @app.get("/created")
    def page():
        return FileResponse(UI / "auto.html")

    @app.get("/assembly/{sid}")
    @app.get("/{sid}")
    def detail(sid: str):
        store.read(sid)
        return FileResponse(UI / "auto.html")

    return app
