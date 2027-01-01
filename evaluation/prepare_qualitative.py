"""Freeze RGB-only inputs; preserve original normalized PNG bytes if supplied."""
import argparse
import shutil
from pathlib import Path
from PIL import Image, ImageOps
from prepare import save, digest, read


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rooms=['office','dining','bookshelf','complex']; hashes={}
    for room in rooms:
        sources=[x for x in [a.source/room/'rgb.png',a.source/f'{room}.jpg',a.source/f'{room}.png'] if x.is_file()]
        if len(sources)!=1: raise ValueError(f'Expected exactly one input for {room}: {sources}')
        src=sources[0]; dst=a.output/room/'rgb.png';dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_name('rgb.tmp.png')
        if src.resolve()!=dst.resolve():
            if src.name=='rgb.png': shutil.copyfile(src,tmp)
            else:
                with Image.open(src) as im: ImageOps.exif_transpose(im).convert('RGB').save(tmp)
            if dst.exists() and digest(dst)!=digest(tmp): tmp.unlink();raise ValueError(f'Frozen input changed: {room}')
            tmp.replace(dst)
        hashes[room]=digest(dst)
    doc={'rooms':rooms,'protocol':'qualitative-rgb-only-v1','rgb_sha256':hashes}
    manifest=a.output/'manifest.json'
    if manifest.exists() and read(manifest).get('rooms')!=rooms: raise ValueError('Frozen room selection changed')
    save(manifest,doc)

if __name__=='__main__': main()
