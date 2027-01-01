import os

import uvicorn

if __name__ == "__main__":
    host = os.environ.get("SCENE_WEB_HOST", "127.0.0.1")
    uvicorn.run(
        "scene_web.app:create_app",
        factory=True,
        host=host,
        port=int(os.environ.get("SCENE_WEB_PORT", "8000")),
        workers=1,
        timeout_graceful_shutdown=15,
    )
