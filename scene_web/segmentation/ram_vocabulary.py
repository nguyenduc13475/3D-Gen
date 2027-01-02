"""Build and validate the supplementary RAM++ open-set vocabulary."""

import hashlib
import json
from pathlib import Path

# Add or remove noun phrases here, then rerun this module to rebuild the cache.
EXTRA_CONCEPTS = [
    "pot",
    "plant pot",
    "flowerpot",
    "potted plant",
    "pen holder",
    "pencil holder",
]

CLIP_MODEL = "ViT-B/16"
CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
OPENSET_THRESHOLD = 0.5
PROMPT_TEMPLATES = (
    "{}",
    "a photo of the {}",
    "a photo of a {}",
    "a close-up photo of the {}",
    "a photo of the {} in a room",
    "a photo of the {} in an indoor scene",
)
CACHE_PATH = Path("checkpoints/ram/openset-embeddings.pt")
ROOT = Path(__file__).resolve().parents[2]


def concepts():
    """Normalize and deduplicate phrases while preserving their order."""
    normalized = (" ".join(name.lower().split()) for name in EXTRA_CONCEPTS)
    return list(dict.fromkeys(name for name in normalized if name))


def cache_metadata():
    return {
        "format_version": 1,
        "clip_model": CLIP_MODEL,
        "clip_revision": CLIP_REVISION,
        "concepts": concepts(),
        "templates": list(PROMPT_TEMPLATES),
    }


def vocabulary_id():
    content = json.dumps(cache_metadata(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def load_embeddings(root):
    """Load an offline cache; reject corrupted or stale vocabulary data."""
    return _read_cache(Path(root) / CACHE_PATH)


def _read_cache(path):
    import torch

    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["metadata"] != cache_metadata():
            raise ValueError("Vocabulary or encoder configuration changed")
        embeddings = data["embeddings"]
        shape = (len(concepts()) * len(PROMPT_TEMPLATES), 512)
        if (not isinstance(embeddings, torch.Tensor)
                or tuple(embeddings.shape) != shape
                or embeddings.dtype != torch.float32
                or not torch.isfinite(embeddings).all()
                or not torch.allclose(embeddings.norm(dim=-1),
                                      torch.ones(shape[0]), atol=1e-4)):
            raise ValueError("Invalid text embeddings")
    except Exception as exc:
        raise RuntimeError(
            f"Invalid or missing RAM++ open-set cache: {path}. "
            "Run bash setup/build-ram-embeddings.sh before reconstruction."
        ) from exc
    return embeddings


def build_embeddings(root=ROOT):
    """Encode descriptions once with CLIP and retain every description vector."""
    import os
    import tempfile

    import torch

    names = concepts()
    path = Path(root) / CACHE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    if names:
        import clip

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = clip.load(CLIP_MODEL, device=device,
                             download_root=str(path.parent / "clip"))
        model.eval()
        prompts = [template.format(name) for name in names for template in PROMPT_TEMPLATES]
        with torch.inference_mode():
            tokens = clip.tokenize(prompts, truncate=True).to(device)
            embeddings = model.encode_text(tokens).float()
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1).cpu().clone()
    else:
        embeddings = torch.empty((0, 512), dtype=torch.float32)

    # Replace atomically so an interrupted build cannot corrupt the old cache.
    fd, temporary = tempfile.mkstemp(prefix=".openset-", suffix=".pt", dir=path.parent)
    os.close(fd)
    try:
        torch.save({"metadata": cache_metadata(), "embeddings": embeddings}, temporary)
        _read_cache(Path(temporary))
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f"RAM++ vocabulary: {len(names)} concepts, {len(embeddings)} embeddings -> {path}")


if __name__ == "__main__":
    build_embeddings()
