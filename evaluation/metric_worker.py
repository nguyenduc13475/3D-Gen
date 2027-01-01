"""Isolated per-scene CPU metric process."""
import sys
from pathlib import Path
from evaluate import evaluate_room
from prepare import save
if __name__=='__main__':
    src,base,room,out=sys.argv[1:]
    save(Path(out),evaluate_room(Path(src),Path(base),room))
