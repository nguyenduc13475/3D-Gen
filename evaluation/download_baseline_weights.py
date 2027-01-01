"""Download upstream weights and record immutable Hugging Face revisions."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["midi", "3dfixer"])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "benchmark-weights.json"
    old = json.loads(lock.read_text()) if lock.exists() else {}
    revisions = old.get("revisions", {})

    def revision(repo):
        rev = revisions.get(repo) or HfApi().model_info(repo).sha
        revisions[repo] = rev
        return rev

    repo = {"midi": "VAST-AI/MIDI-3D", "3dfixer": "HorizonRobotics/3D-Fixer"}[a.method]
    snapshot_download(repo, revision=revision(repo), local_dir=out)
    if a.method == "3dfixer":
        doc = json.loads((out / "pipeline.json").read_text())
        args = doc["args"]
        for key, value in args["models"].items():
            if value.startswith("microsoft/TRELLIS-image-large/"):
                repo2 = "microsoft/TRELLIS-image-large"
                stem = value[len(repo2) + 1 :]
                for ext in [".json", ".safetensors"]:
                    path = hf_hub_download(repo2, stem + ext, revision=revision(repo2))
                args["models"][key] = str(Path(path).with_suffix(""))
        repo3 = "microsoft/moge-2-vitl"
        args["scene_cond_model"] = hf_hub_download(
            repo3, "model.pt", revision=revision(repo3)
        )
        (out / "pipeline.json").write_text(json.dumps(doc, indent=2) + "\n")
        import torch

        torch.hub.load(
            "facebookresearch/dinov2",
            args["image_cond_model"],
            pretrained=True,
            trust_repo=True,
        )
    lock.write_text(
        json.dumps({"method": a.method, "revisions": revisions}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
