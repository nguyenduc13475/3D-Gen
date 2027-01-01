"""CPU test for explicit reuse: immutable source and consistent new signatures."""
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from benchmark import Runner, atomic, hash_file, copy_run, manifest_from_stage
from prepare import read
from reuse_plane_frontend import OLD_HASH, import_room
from scene_web.geometry.geometry_math import camera_rays, make_similarity_pose
from scene_web.reconstruction.asset_generation import generate_plane_mesh


class CacheTests(unittest.TestCase):
    def test_reuse_keeps_solid_and_masks(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); old=base/'old'; new=base/'new'; inputs=base/'inputs'; room='test'
            (inputs/room).mkdir(parents=True)
            Image.new('RGB',(32,24),(100,120,140)).save(inputs/room/'rgb.png')
            atomic(inputs/'manifest.json',{'rooms':[room]})
            runner=Runner(Namespace(output=new,inputs=inputs,options=None))
            previous=None
            mask=np.zeros((24,32),bool);mask[:,:20]=True
            masks=np.stack([mask,~mask])
            K=np.array([[16,0,15.5],[0,16,11.5],[0,0,1.]])
            y,x=np.indices(mask.shape); xyz=camera_rays(np.stack([x,y],-1),K)*2
            plane={'id':'plane_000','name':'wall','kind':'plane','semantic':'wall','axis':2,
                   'sign':1,'distance':2.,'limits':[3,3,2,2], 'normal':[0,0,1],
                   'centre':[0,0,-2], 'cloud':[[-3,-2,-2],[3,-2,-2],[3,2,-2],[-3,2,-2]]}
            solid={'id':'object_001','name':'object','kind':'object'}
            pose=make_similarity_pose(np.zeros(3),np.eye(3),1.)
            assets=[dict(id=r['id'],name=r['name'],kind=r['kind'],semantic=r.get('semantic'),initial_pose=pose) for r in [plane,solid]]
            times={}
            for name,phase in [('depth','depth'),('shared','auto_segment'),('sam3d','generate')]:
                src=old/'runs'/name/room;src.parent.mkdir(parents=True)
                if previous: copy_run(previous,src)
                else:
                    src.mkdir();Image.open(inputs/room/'rgb.png').save(src/'media.png')
                    np.savez(src/'geometry.npz',points=xyz,mask=np.ones(mask.shape,bool),intrinsics=K)
                spec={'directory':str(src),'root':str(base),'assets':assets if name=='sam3d' else [],'options':runner.options}
                atomic(src/'request.json',spec)
                if name=='shared':
                    atomic(src/'auto-objects.json',[plane,solid]);np.savez(src/'auto-masks.npz',masks=masks)
                    atomic(src/'scene-frame.json',{'camera_to_world':np.eye(4).tolist(),'gravity':{'up':[0,1,0]}})
                    atomic(src/'segmentation.json',{'structures':[]})
                if name=='sam3d':
                    extra=generate_plane_mesh(plane,mask,np.asarray(Image.open(src/'media.png')),src/'plane_000.glb')
                    trimesh.creation.box().export(src/'object_001.glb')
                    atomic(src/'generation.json',[dict(plane,initial_pose=pose,**extra),dict(solid,initial_pose=pose)])
                    atomic(src/'prediction.json',manifest_from_stage(src,'sam3d',3.))
                signature=runner.signature(name,room,previous);signature['code_hash']=OLD_HASH
                times[phase]=1.
                atomic(src/'stage-complete.json',{'signature':signature,'phase_seconds':times,'runtime_seconds':sum(times.values())})
                previous=src
            original={str(f.relative_to(old)):hash_file(f) for f in old.rglob('*') if f.is_file()}
            self.assertEqual(import_room(runner,old,room),3)
            self.assertEqual(import_room(runner,old,room),3)
            target=runner.folder('sam3d',room)
            self.assertEqual(hash_file(target/'object_001.glb'),hash_file(previous/'object_001.glb'))
            self.assertEqual(hash_file(target/'auto-masks.npz'),hash_file(previous/'auto-masks.npz'))
            self.assertNotEqual(hash_file(target/'plane_000.glb'),hash_file(previous/'plane_000.glb'))
            self.assertIn('back_limit',read(target/'auto-objects.json')[0])
            self.assertIn('back_limit',read(target/'generation.json')[0])
            for name in ('depth','shared','sam3d'):
                folder=runner.folder(name,room)
                self.assertEqual(runner.stage(name,room),folder)
            self.assertEqual(original,{str(f.relative_to(old)):hash_file(f) for f in old.rglob('*') if f.is_file()})


if __name__=='__main__': unittest.main()
