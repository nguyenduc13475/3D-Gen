"""Legacy entry point: use benchmark.sh all for ReplicaCAD."""
import subprocess
from pathlib import Path
if __name__ == "__main__":
    raise SystemExit(subprocess.call(["bash", str(Path(__file__).with_name("benchmark.sh")), "all"]))
