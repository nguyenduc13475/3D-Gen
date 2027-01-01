import tempfile
import unittest
from pathlib import Path
import numpy as np
from prepare import select_scenes, camera_ok
from benchmark import STAGES,METHODS,copy_run,atomic,room_list
from evaluate import scene_depth_metrics,mask_metrics,paired_sign,resized_K

class ReplicaTests(unittest.TestCase):
    def test_selection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'configs/scenes';p.mkdir(parents=True)
            for g in range(5):
                for j in range(21):
                    (p/f'Baked_sc{g}_staging_{j:02d}.scene_instance.json').touch()
            a=select_scenes(Path(d),40,42)
            self.assertEqual(a,select_scenes(Path(d),40,42))
            self.assertEqual(len(set(a)),40)
            self.assertNotIn('Baked_sc1_staging_00',a)
            self.assertTrue(all(sum(x.startswith(f'Baked_sc{g}_') for x in a)==8 for g in range(5)))
    def test_camera(self):
        self.assertTrue(camera_ok(np.linspace(1,4,100).reshape(10,10)))
        self.assertFalse(camera_ok(np.ones((10,10))))
    def test_branch(self):
        self.assertEqual(METHODS,['sam3d','mast3r','ours-no-ref','ours'])
        def ancestors(m):
            result=[]
            while m:
                result.append(m);m=STAGES[m][0]
            return result
        a,b=ancestors('ours'),ancestors('ours-no-ref')
        self.assertIn('mast3r',set(a)&set(b))
        self.assertEqual(sum(STAGES[x][1]==2 for x in set(a+b)),1)
        self.assertEqual(sum(STAGES[x][1]==6 for x in set(a+b)),2)
    def test_copy(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=p/'a';a.mkdir();(a/'mesh').write_text('a');atomic(a/'stage-complete.json',{'ok':True})
            b=p/'b';copy_run(a,b);(b/'mesh').write_text('b')
            self.assertEqual((a/'mesh').read_text(),'a');self.assertFalse((b/'stage-complete.json').exists())
    def test_depth(self):
        d=np.full((3,3),2.);K=np.array([[4,0,1],[0,4,1],[0,0,1]])
        r=scene_depth_metrics(d,d,K,K)
        self.assertEqual(r['gt_depth_error_capped'],0)
        self.assertEqual(r['visible_fscore_5cm'],1)
        self.assertEqual(r['visible_cd_m2'],0)
        z=d.copy();z[0,0]=np.inf
        r=scene_depth_metrics(z,d,K,K)
        self.assertAlmostEqual(r['gt_depth_error_capped'],1/9)
        self.assertAlmostEqual(r['gt_depth_coverage'],8/9)
    def test_exclusion(self):
        d=np.full((2,2),2.);z=d.copy();mask={'a':np.array([[1,0],[0,0]],bool),'b':np.array([[0,1],[0,0]],bool)}
        labels=np.array([[0,-1],[-1,-1]])
        r=mask_metrics(['a','b'],['a'],labels,z,d,mask)
        self.assertEqual(r['observed_mask_iou'],.5)
        self.assertEqual(r['object_gt_depth_error_capped'],.5)
        self.assertEqual(r['object_gt_depth_coverage'],.5)
    def test_sign_intersection(self):
        rows={'a':{},'b':{}}
        a={'known':[True,True,False],'penetration_m':[.02,.0,.03]};b={'known':[True,False,True],'penetration_m':[0,.1,.02]}
        paired_sign(rows,{'a':(a,a),'b':(b,b)},['1','2','3'])
        self.assertEqual(rows['a']['paired_cr'],1)
        self.assertEqual(rows['b']['paired_cr'],0)
        self.assertAlmostEqual(rows['a']['paired_sign_coverage'],1/3)
    def test_intrinsics_resize(self):
        doc={'K':[[10,0,9.5],[0,10,4.5],[0,0,1]],'image_size_wh':[20,10]}
        np.testing.assert_allclose(resized_K(doc,(20,40)),[[20,0,19.5],[0,20,9.5],[0,0,1]])

if __name__=='__main__':unittest.main()
