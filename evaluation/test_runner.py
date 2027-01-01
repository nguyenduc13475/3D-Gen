import tempfile
import unittest
from pathlib import Path

import numpy as np
from benchmark import archive_incomplete, atomic, copy_run, room_list
from midi_alignment import fit


class RunnerTests(unittest.TestCase):
    def test_archive_and_copy(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / "a"
            a.mkdir()
            (a / "trace-00001.jpg").write_bytes(b"x")
            atomic(a / "stage-complete.json", {"ok": True})
            (a / "mesh").write_text("original")
            b = root / "b"
            copy_run(a, b)
            self.assertTrue((b / "trace-00001.jpg").exists())
            self.assertFalse((b / "stage-complete.json").exists())
            (b / "mesh").write_text("changed")
            self.assertEqual((a / "mesh").read_text(), "original")
            archive_incomplete(b)
            self.assertFalse(b.exists())
            self.assertEqual(len(list(root.glob("b.failed-*"))), 1)

    def test_frozen_selection(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            atomic(p / "manifest.json", {"rooms": ["a/1", "b/2", "c/3"]})
            self.assertEqual(room_list(p, ["c/3", "a/1"]), ["a/1", "c/3"])
            self.assertEqual(room_list(p, limit=1), ["a/1"])
            self.assertRaises(ValueError, room_list, p, ["z"])

    def test_global_fit(self):
        rng = np.random.default_rng(44)
        x = rng.uniform(-1, 1, (160, 3))
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        t = np.array([0.5, 0.8, -3])
        y = 1.8 * x @ r.T + t
        m, _ = fit([(x, y)])
        np.testing.assert_allclose(x @ m[:3, :3].T + m[:3, 3], y, atol=0.015)
        self.assertGreater(np.linalg.det(m[:3, :3]), 0)


if __name__ == "__main__":
    unittest.main()
