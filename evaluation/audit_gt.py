"""Validate cached native Habitat RGB-D, checksums and camera metadata.
Not a mesh self-render audit; baked static furniture has no instance GT.
"""
import argparse
from pathlib import Path
from prepare import INPUTS,audit_room,read
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=INPUTS)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    rooms=read(a.inputs/'manifest.json')['rooms']
    for r in rooms[:a.limit]:
        print(r,audit_room(a.inputs/r),flush=True)
