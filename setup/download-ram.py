from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import BertTokenizer

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "checkpoints/ram"
folder.mkdir(parents=True, exist_ok=True)
hf_hub_download(
    repo_id="xinyu1205/recognize-anything-plus-model",
    revision="84d4aee3a0265c4e0df1f714f0572011d1bf2ec3",
    filename="ram_plus_swin_large_14m.pth",
    local_dir=folder,
)
BertTokenizer.from_pretrained(
    "google-bert/bert-base-uncased", revision="86b5e0934494bd15c9632b12f734a8a67f723594"
).save_pretrained(folder / "tokenizer")
print("RAM_PLUS_ARTIFACTS_OK")
