"""Run MIDI or REST3D sequentially, preserving successful scenes."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from benchmark import ROOT, room_list
from prepare import read
from rest3d_qualitative import run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=['midi','rest3d']);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--internal',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--room',action='append');p.add_argument('--allow-api',action='store_true');p.add_argument('--midi-profile',choices=['original','memory-efficient'],default='memory-efficient');a=p.parse_args()
    a.inputs=a.inputs.resolve();a.internal=a.internal.resolve();a.output=a.output.resolve()
    failed=[]
    for room in room_list(a.inputs,a.room):
        try:
            shared=a.internal/'runs/shared'/room
            if not (shared/'stage-complete.json').exists(): raise FileNotFoundError(shared)
            if a.method=='rest3d':
                ext=Path(os.environ.get('REST3D_EXTERNAL','/workspace/rest3d-external')).resolve()
                run(room,a.inputs/room/'rgb.png',a.output,ext/'REST3D','/venv/rest3d/bin/python','/venv/rest3d-gym/bin/python',ext/'sam-3d-objects',a.allow_api)
            else:
                dst=a.output/'runs/midi'/room;dst.mkdir(parents=True,exist_ok=True)
                if (dst/'prediction.json').exists():
                    if not all((dst/o['path']).is_file() for o in read(dst/'prediction.json')['objects']): raise RuntimeError('Cached MIDI mesh missing')
                    print('SKIP',room,flush=True);continue
                env=os.environ.copy();env.pop('PYTHONPATH',None);env['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
                repo=Path(os.environ.get('MIDI_REPO',str(ROOT/'baseline/MIDI-3D'))).resolve()
                patched='Memory-efficient joint attention' in (repo/'midi/models/attention_processor.py').read_text()
                if patched != (a.midi_profile=='memory-efficient'): raise RuntimeError('MIDI source does not match requested profile')
                if not (dst/'native.json').exists():
                    subprocess.run(['/venv/benchmark-midi/bin/python','-u','evaluation/external_worker.py','midi','--repo',str(repo),'--weights',os.environ.get('MIDI_WEIGHTS',str(ROOT/'baseline/weights/midi')),'--shared',str(shared),'--output',str(dst),'--seed','42'],cwd=ROOT,env=env,check=True)
                subprocess.run([sys.executable,'-u','evaluation/midi_alignment.py','--native',str(dst/'native.json'),'--shared',str(shared),'--output',str(dst/'prediction.json')],cwd=ROOT,env=env,check=True)
            print(f'DONE {a.method}: {room}',flush=True)
        except Exception as e:
            failed.append(room);print(f'FAILED {room}: {e}',flush=True)
    print('Failed rooms:',failed,flush=True);return int(bool(failed))

if __name__=='__main__': raise SystemExit(main())
