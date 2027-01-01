import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

root = Path(__file__).resolve().parents[1]
load_dotenv(root / ".env")
token = os.environ.get("HF_TOKEN")
repo = "facebook/sam-3d-objects"
lock = root / "setup/sam3d-weights.commit"
revision = (
    lock.read_text().strip()
    if lock.exists()
    else HfApi(token=token).model_info(repo).sha
)
path = Path(
    snapshot_download(
        repo,
        revision=revision,
        local_dir=root / "checkpoints/sam3d",
        token=token,
        max_workers=1,
    )
)
if not lock.exists():
    temporary = lock.with_suffix(".tmp")
    temporary.write_text(revision + "\n")
    temporary.replace(lock)
print("SAM3D_WEIGHTS_OK", revision, flush=True)

hf_hub_download(
    repo_id="Ruicheng/moge-vitl",
    filename="model.pt",
    token=token,
)

print("MOGE_V1_WEIGHTS_OK", flush=True)
