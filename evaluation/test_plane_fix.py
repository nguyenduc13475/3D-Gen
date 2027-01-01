"""CPU regression tests for mask-aware structural trimming and rear limits."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene_web.reconstruction.structural_planes import (
    cut_pairs, interval, junction, polygon, ray_hits, set_back_limits,
)
from scene_web.geometry.plane_geometry import rectangle_frame
from scene_web.assembly.placement_problem import PlacementProblem


def plane(axis, coord, first, second, sign=None):
    sign = (-1 if coord > 0 else 1) if sign is None else sign
    return dict(axis=axis, sign=sign, distance=-coord*sign,
                limits=np.array([first[1], -first[0], second[1], -second[0]], float))


def rays():
    v, u = np.mgrid[-1:1:101j, -1:1:101j]
    return np.stack([u, v, -np.ones_like(u)], -1)


def mask_for(p, r, predicate=lambda xy: np.ones(xy.shape[:-1], bool)):
    t, xy = ray_hits(p, r)
    p['mask'] = (t > 0) & (xy <= p['limits']+1e-9).all(-1) & predicate(xy)


class PlaneFixTests(unittest.TestCase):
    def test_t_junction_trim_unsupported_side(self):
        r = rays()
        a = plane(2, -2, (-2, 2), (-2, 2))
        b = plane(0, 1, (-2, 2), (-2, -1))
        mask_for(a, r, lambda x: x[...,0] <= 1+1e-9)
        mask_for(b, r)
        old = a['mask'].copy()
        dbg = SimpleNamespace(plane_audit=[])
        self.assertEqual(junction(a,b)[:2], (True, False))
        cut_pairs([a,b],r,dbg)
        self.assertEqual(interval(a,0),(-2,1))
        self.assertEqual(interval(b,2),(-2,-1))
        self.assertEqual(junction(a,b)[:2], (False, False))
        np.testing.assert_array_equal(a['mask'],old)
        self.assertEqual(dbg.plane_audit[0]['junction'],'T')
        self.assertEqual(dbg.plane_audit[0]['lost_mask_pixels'],0)

    def test_x_junction_chooses_supported_cut(self):
        r = rays()
        a = plane(2, -2, (-2, 2), (-2, 2))
        b = plane(0, 1, (-2, 2), (-3, -1))
        mask_for(a,r,lambda x:x[...,0]<=1+1e-9)
        mask_for(b,r)
        self.assertEqual(junction(a,b)[:2],(True,True))
        cut_pairs([a,b],r)
        self.assertEqual(interval(a,0),(-2,1))
        self.assertEqual(interval(b,2),(-3,-1))

    def test_t_chooses_other_side_if_mask_on_right(self):
        r = rays()
        a = plane(2,-2,(-2,2),(-2,2))
        b = plane(0,1,(-2,2),(-2,-1))
        mask_for(a,r,lambda x:x[...,0]>=1-1e-9)
        mask_for(b,r)
        cut_pairs([a,b],r)
        self.assertEqual(interval(a,0),(1,2))

    def test_t_can_trim_with_small_mask_loss(self):
        r = rays()
        a = plane(2,-2,(-2,2),(-2,2))
        b = plane(0,1,(-2,2),(-2,-1))
        mask_for(a,r,lambda x:x[...,0] <= 1.1)
        mask_for(b,r)
        dbg = SimpleNamespace(plane_audit=[])
        cut_pairs([a,b],r,dbg)
        self.assertEqual(interval(a,0),(-2,1))
        self.assertGreater(dbg.plane_audit[0]['lost_mask_pixels'],0)
        self.assertLess(dbg.plane_audit[0]['lost_mask_fraction'],.1)

    def test_disjoint_and_l_junction_not_trimmed(self):
        r=rays()
        for span in [(-2,-1),(-1.9,-1)]:
            a=plane(2,-2,(-2,1),(-2,2))
            b=plane(0,1,(-2,2),span)
            mask_for(a,r);mask_for(b,r)
            before=[p['limits'].copy() for p in (a,b)]
            cut_pairs([a,b],r)
            for p,q in zip((a,b),before): np.testing.assert_array_equal(p['limits'],q)

    def test_back_limit_nearest_overlapping_behind(self):
        a=plane(2,-2,(-2,2),(-2,2))
        b=plane(2,-4,(-2,2),(-2,2))
        c=plane(2,-3,(3,4),(-2,2)) # closer but disjoint in footprint
        d=plane(2,-1,(-2,2),(-2,2)) # in front of a
        e=plane(0,1,(-2,2),(-4,-1)) # perpendicular
        set_back_limits([a,b,c,d,e])
        self.assertEqual(a['back_limit'],.5)
        self.assertIsNone(b['back_limit'])
        self.assertIsNone(c['back_limit'])
        self.assertEqual(d['back_limit'],.25)
        self.assertIsNone(e['back_limit'])

    def test_back_limit_negative_normal(self):
        a=plane(0,1,(-2,2),(-2,2))
        b=plane(0,3,(-2,2),(-2,2))
        set_back_limits([a,b])
        self.assertEqual(a['back_limit'],.5)
        self.assertIsNone(b['back_limit'])

    def test_cutoff_loss_gradient_and_unbounded_fallback(self):
        p=plane(2,-2,(-2,2),(-2,2))
        front=polygon(p,np.eye(3))
        origin,basis,lengths=rectangle_frame(front)
        tensor=lambda x:torch.tensor(x,dtype=torch.float64)
        row=dict(plane=True,normal=tensor([0,0,1]),centre=tensor([0,0,-2]),
                 rectangle_origin=tensor(origin),basis=tensor(basis),lengths=tensor(lengths),back_limit=.5)
        pts=tensor([[0,0,-2.25],[0,0,-2.51],[0,0,-1.99],[3,0,-2.1]])
        pts.requires_grad_(True)
        d=PlacementProblem.distance(None,row,pts)
        self.assertAlmostEqual(d[0].item(),-.25)
        self.assertTrue(torch.isposinf(d[1]))
        self.assertGreater(d[2].item(),0)
        self.assertGreater(d[3].item(),0)
        neg=torch.relu(-d)
        loss=(neg+.5*(torch.relu(.03-d)-neg)).sum()
        guidance=PlacementProblem.contact_guidance(SimpleNamespace(contact_radius=.25),d,1.)[0]
        (loss+guidance).backward()
        self.assertTrue(torch.isfinite(pts.grad).all())
        self.assertLess(pts.grad[0,2].item(),0)
        np.testing.assert_array_equal(pts.grad[1].numpy(),[0,0,0])
        row['back_limit']=None
        d=PlacementProblem.distance(None,row,pts.detach())
        self.assertAlmostEqual(d[1].item(),-.51)


if __name__=='__main__': unittest.main()
