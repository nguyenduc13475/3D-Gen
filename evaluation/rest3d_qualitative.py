"""REST3D three-stage qualitative runner; paid requests require explicit opt-in."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path
from benchmark import atomic, hash_file
from prepare import read


def final_meshes(root):
    for name in ('global_scene_w_walls', 'global_scene'):
        meshes = sorted((root/'stage3'/name/'obj_files').glob('*.obj'))
        if meshes:
            return meshes
    raise FileNotFoundError(f'No final OBJ meshes: {root}')


def run(room, image, output, repo, recon_python, gym_python, sam3d, allow_api):
    root = output/room
    root.mkdir(parents=True, exist_ok=True)
    if (root/'.complete').exists():
        final_meshes(root)
        print(f'SKIP REST3D: {room}', flush=True)
        return
    # One input per invocation, unique stems preserved across stages.
    src = output.parent/'rest3d-inputs'/room
    src.mkdir(parents=True, exist_ok=True)
    target = src/f'{room}.png'
    if target.exists() and hash_file(target) != hash_file(image):
        raise ValueError('Input changed; choose a new output root')
    shutil.copyfile(image,target)
    env = os.environ.copy()
    env.update(REST3D_ROOT=str(repo), SAM3D_OBJECTS_ROOT=str(sam3d), PYTHONPATH=str(repo), PYTHONUTF8='1', PYTHONIOENCODING='utf-8', WANDB_MODE='disabled', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env.setdefault('REST3D_MAX_API_ATTEMPTS','120')
    for stage in (1,2,3):
        marker=root/f'.stage{stage}-ok'
        if marker.exists(): continue
        if stage==1:
            if not allow_api or not env.get('GEMINI_API_KEY'):
                raise RuntimeError('Stage 1 requires --allow-api and GEMINI_API_KEY')
            cmd=[recon_python,'-X','utf8','-u','scripts/infer_scenetree.py','--image_folder',src,'--output_folder',output,'--vlm_backend','gemini','--save_debug']
        elif stage==2:
            env.pop('GEMINI_API_KEY',None)
            cmd=[recon_python,'-X','utf8','-u','scripts/infer_scene3d.py','--image_folder',src,'--output_folder',output,'--debug_vis']
        else:
            env.pop('GEMINI_API_KEY',None)
            (root/'stage3/local_groups').mkdir(parents=True,exist_ok=True)
            cmd=[gym_python,'-X','utf8','-u','scripts/stable_scene.py','--scene_dir',root/'stage2','--output_dir',root/'stage3']
        print(f'REST3D {room}: stage {stage}',flush=True)
        subprocess.run(list(map(str,cmd)),cwd=repo,env=env,check=True)
        if stage==1 and not (root/'stage1/segemented_obj').is_dir(): raise RuntimeError('Missing stage1 masks')
        if stage==2 and not (root/'stage2/scene_tree.json').is_file(): raise RuntimeError('Missing stage2 tree')
        if stage==3: final_meshes(root)
        atomic(marker,{'stage':stage,'rgb_sha256':hash_file(image)})
    final_meshes(root)
    atomic(root/'.complete',{'room':room})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path('/workspace/rest3d-external/REST3D'))
    p.add_argument('--sam3d',type=Path,default=Path('/workspace/rest3d-external/sam-3d-objects'))
    p.add_argument('--recon-python',default='/venv/rest3d/bin/python');p.add_argument('--gym-python',default='/venv/rest3d-gym/bin/python');p.add_argument('--allow-api',action='store_true');p.add_argument('--room',required=True)
    a=p.parse_args();run(a.room,a.image.resolve(),a.output.resolve(),a.repo.resolve(),a.recon_python,a.gym_python,a.sam3d.resolve(),a.allow_api)

if __name__=='__main__': main()
