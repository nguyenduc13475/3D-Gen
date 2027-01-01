from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

root = Path(__file__).resolve().parents[1]

repos = (
    "microsoft/moge-2-vitl-normal",
    "Ruicheng/moge-2-vitl-normal",
)

for repo in repos:
    try:
        print(f"Downloading MoGe from {repo}", flush=True)
        hf_hub_download(
            repo_id=repo,
            filename="model.pt",
            local_dir=root / "checkpoints/moge",
        )
        break
    except (EntryNotFoundError, RepositoryNotFoundError) as exc:
        print(f"Download unavailable: {exc}", flush=True)
else:
    raise RuntimeError("No MoGe checkpoint source available")

print("MOGE_DOWNLOAD_OK", flush=True)
