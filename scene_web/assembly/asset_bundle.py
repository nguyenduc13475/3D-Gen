import zipfile
from pathlib import Path


def bundle(folder):
    folder = Path(folder)

    with zipfile.ZipFile(folder / "assets.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            if (
                path.is_file()
                and path.suffix
                in {".glb", ".obj", ".blend", ".png", ".jpg", ".json", ".npz"}
                and path.name != "request.json"
                and not path.name.endswith("-finish-request.json")
            ):
                archive.write(path, path.name)
