from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi, snapshot_download

root = Path(__file__).resolve().parents[1]
token = dotenv_values(root / ".env").get("HF_TOKEN")
repo_id = "facebook/sam3"
revision_file = root / "setup" / "sam3-weights.commit"

if revision_file.exists():
    revision = revision_file.read_text().strip()
else:
    revision = HfApi(token=token).model_info(repo_id).sha
    revision_file.write_text(revision + "\n")

print("Weights revision:", revision, flush=True)

snapshot_download(
    repo_id=repo_id,
    revision=revision,
    token=token,
    allow_patterns=["sam3.pt", "config.json"],
    local_dir=root / "checkpoints" / "sam3",
)

print("SAM3_DOWNLOAD_OK", flush=True)
