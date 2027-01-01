import sysconfig
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "third_party/mast3r"
destination = Path(sysconfig.get_paths()["purelib"]) / "scene_mast3r_sources.pth"
destination.write_text(f"{source}\n")
