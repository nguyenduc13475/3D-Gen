"""Render the successful six-method protocol, with a single global Sim3 for REST3D."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from external_worker import shared_inputs, save
from midi_alignment import fit
from metrics import load_mesh, sample
from qualitative import render
from rest3d_qualitative import final_meshes
from benchmark import room_list

METHODS=[('sam3d','SAM 3D'),('mast3r','SAM 3D + MASt3R'),('ours-no-ref','Ours w/o Ref.'),('ours','Ours'),('midi','MIDI'),('rest3d','REST3D')]


def align(root, shared, dst):
    dst.mkdir(parents=True,exist_ok=True)
    prediction=dst/'prediction.json'
    if prediction.is_file(): return prediction
    meshes=final_meshes(root)
    rgb,_,points,valid,K,up=shared_inputs(shared)
    h,w=rgb.shape[:2]
    rng=np.random.default_rng(42)
    pairs=[]; objects=[]; matched=[]; unmatched=[]
    for path in meshes:
        name=path.stem
        structure=name.startswith('wall_') or name in {'the_floor','floor','ceiling'}
        objects.append(dict(id=name,path=str(path.resolve()),kind='structure' if structure else 'solid'))
        if structure: continue
        mask_path=root/'stage1/segemented_obj'/f'{name}.png'
        if not mask_path.is_file(): unmatched.append(name);continue
        with Image.open(mask_path) as im: arr=np.asarray(im.resize((w,h),Image.Resampling.NEAREST))
        mask=arr[...,3]>0 if arr.ndim==3 and arr.shape[-1]==4 else np.any(arr!=0,axis=-1) if arr.ndim==3 else arr!=0
        y=points[mask&valid]*[1,-1,-1]
        if len(y)<16: unmatched.append(name);continue
        y=y[rng.choice(len(y),256,replace=len(y)<256)]
        x=sample(load_mesh(path,np.eye(4)),4096,rng)
        pairs.append((x,y));matched.append(name)
    if not pairs: raise ValueError(f'No valid REST3D pairs: {root}')
    print(f'REST3D {root.name}: {len(meshes)} meshes, {len(pairs)} usable pairs',flush=True)
    T,cost=fit(pairs)
    save(dst/'alignment.json',dict(matrix=T.tolist(),cost=cost,usable_instances=len(pairs),matched=matched,unmatched=unmatched,source=str(meshes[0].parent),method='global labelled partial-surface Sim3 to predicted MoGe; no GT'))
    save(prediction,dict(coordinate_space='gl_camera_metres',K=K.tolist(),image_size_wh=[w,h],up=up,objects=[dict(o,transform=T.tolist()) for o in objects]))
    return prediction


def panel(inputs,out,rooms,mode):
    tile,gap,header,row_label=512,12,56,36
    canvas=Image.new('RGB',(7*tile+8*gap,header+len(rooms)*(tile+row_label+gap)),'white');draw=ImageDraw.Draw(canvas)
    try: font=ImageFont.truetype('DejaVuSans.ttf',25);bold=ImageFont.truetype('DejaVuSans-Bold.ttf',25)
    except OSError: font=bold=ImageFont.load_default()
    for j,label in enumerate(['Input RGB']+[l for _,l in METHODS]): draw.text((gap+j*(tile+gap)+tile//2,header//2),label,font=bold,anchor='mm',fill='black')
    for i,room in enumerate(rooms):
        y=header+i*(tile+row_label+gap)
        draw.text((gap,y+row_label//2),room.capitalize(),font=font,anchor='lm',fill='black')
        paths=[inputs/room/'rgb.png']+[out/mode/room/f'{m}.png' for m,_ in METHODS]
        for j,path in enumerate(paths):
            with Image.open(path) as im: im=im.convert('RGB')
            im.thumbnail((tile,tile),Image.Resampling.LANCZOS)
            canvas.paste(im,(gap+j*(tile+gap)+(tile-im.width)//2,y+row_label+(tile-im.height)//2))
    canvas.save(out/f'{mode}.png')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--room',action='append');a=p.parse_args()
    q=a.root.resolve();out=q/'final';inputs=q/'inputs';rooms=room_list(inputs,a.room)
    for room in rooms:
        paths={m:q/'internal/runs'/m/room/'prediction.json' for m,_ in METHODS[:4]}
        paths['midi']=q/'midi/runs/midi'/room/'prediction.json'
        paths['rest3d']=align(q/'rest3d'/room,q/'internal/runs/shared'/room,out/'alignment'/room)
        for mode in ('solids-only','with-structures'):
            dst=out/mode/room;dst.mkdir(parents=True,exist_ok=True)
            for method,path in paths.items():
                target=dst/f'{method}.png'
                if target.exists(): continue
                doc=json.loads(path.read_text())
                doc['objects']=[dict(o,path=str((path.parent/o['path']).resolve())) for o in doc['objects'] if mode!='solids-only' or o['kind']=='solid']
                tmp=dst/f'{method}.json';save(tmp,doc);render(tmp,size=768).save(target)
                print(f'Rendered {mode}: {room}/{method}',flush=True)
    for mode in ('solids-only','with-structures'): panel(inputs,out,rooms,mode)
    print('ALL QUALITATIVE RESULTS FINISHED',flush=True)

if __name__=='__main__': main()
