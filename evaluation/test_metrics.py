"""Small deterministic CPU checks; optional runtime integrations skip if absent."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from evaluate import load_prediction
from metrics import (
    contact_metrics,
    instance_mask_metrics,
    render_instances,
    surface_metrics,
)
from prepare import save
from visualize_physics import build, up_rotation


def box(at=(0, 0, 0)):
    m = trimesh.creation.box(extents=[1, 1, 1])
    m.apply_translation(at)
    return m


class MetricsTests(unittest.TestCase):
    def test_mask_assignment(self):
        gt = np.array([[5, 5, 0], [9, 9, 0]])
        pred = np.array([[2, 2, 0], [1, 1, 0]])
        self.assertEqual(instance_mask_metrics(pred, gt, 2, [5, 9])["mask_iou"], 1)
        self.assertAlmostEqual(
            instance_mask_metrics(pred, gt, 3, [5, 9])["mask_iou"], 2 / 3
        )
        self.assertEqual(
            instance_mask_metrics(np.zeros_like(gt), gt, 0, [5, 9])["mask_iou"], 0
        )

    def test_missing_and_identical_box(self):
        m = box()
        self.assertEqual(surface_metrics([], [m])["box_iou"], 0)
        self.assertEqual(surface_metrics([m], [m], n=2000)["box_iou"], 1)
        self.assertAlmostEqual(surface_metrics([m, m], [m], n=1000)["box_iou"], 0.5)

    def test_up_rotation(self):
        up = np.array([0.1, 0.9, 0.2])
        up /= np.linalg.norm(up)
        r = up_rotation(up)
        np.testing.assert_allclose(r @ up, [0, 0, 1], atol=1e-10)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(r), 1)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            box().export(p / "cube.glb")
            mat = np.eye(4)
            mat[:3, 3] = [1, 2, -3]
            save(
                p / "prediction.json",
                {
                    "coordinate_space": "gl_camera_metres",
                    "objects": [
                        {
                            "id": "cube",
                            "path": "cube.glb",
                            "kind": "solid",
                            "transform": mat.tolist(),
                        }
                    ],
                },
            )
            _, solids, walls = load_prediction(p / "prediction.json")
            np.testing.assert_allclose(solids[0][1].bounds.mean(0), [1, 2, -3])
            self.assertEqual(walls, [])

    @unittest.skipUnless(importlib.util.find_spec("open3d"), "Open3D unavailable")
    def test_raycast_and_contact(self):
        k = np.array([[10, 0, 5], [0, 10, 5], [0, 0, 1.0]])
        ids = render_instances([box((0, 0, -3)), box((0, 0, -5))], [], k, (11, 11))
        self.assertEqual(ids[5, 5], 1)
        self.assertEqual(ids[0, 0], 0)
        r = contact_metrics([box(), box((0.5, 0, 0))], n=1024)
        self.assertEqual(r["sampled_collision_rate"], 1)
        self.assertEqual(r["collision_coverage"], 1)
        r = contact_metrics([box(), box((2, 0, 0))], n=1024)
        self.assertEqual(r["sampled_collision_rate"], 0)
        self.assertAlmostEqual(r["nearest_surface_gap_m"], 1, places=4)
        m = box()
        m.update_faces(np.arange(len(m.faces) - 2))
        r = contact_metrics([m, m.copy()], n=128)
        self.assertIsNone(r["sampled_collision_rate"])
        self.assertEqual(r["cr_upper_bound"], 1)

    def test_proxy_xml(self):
        import xml.etree.ElementTree as ET

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            xml, _, _ = build(
                [("a", box((0, 0, 2))), ("b", box((2, 0, 2)))],
                [],
                p,
                {"b"},
                [0, 0, 1],
                "hull",
                0.01,
            )
            root = ET.parse(xml).getroot()
            self.assertEqual(len(root.findall(".//freejoint")), 1)
            self.assertEqual(len(root.findall(".//mesh")), 2)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo unavailable")
    def test_mujoco_free_fall(self):
        import mujoco

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            xml, _, _ = build(
                [("a", box((0, 0, 2)))], [], p, set(), [0, 0, 1], "hull", 0.01
            )
            model = mujoco.MjModel.from_xml_path(str(xml))
            data = mujoco.MjData(model)
            z = data.qpos[2]
            for _ in range(50):
                mujoco.mj_step(model, data)
            self.assertLess(data.qpos[2], z)


if __name__ == "__main__":
    unittest.main()
