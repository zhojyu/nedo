import math
import unittest

import torch

from examples.scenes import _cuboid_tets
from nedo import TetModelBuilder
from nedo.untangle import tet_quality, untangle_tets


def cuboid(n, scale=1.0, device="cpu"):
    rest, tets = _cuboid_tets(n, n, n, scale)
    rest = torch.tensor(rest, dtype=torch.float32, device=device)
    pins = torch.zeros(len(rest), dtype=torch.bool, device=device)
    if n > 2:
        pins[(rest == scale).all(1)] = True
    return TetModelBuilder(rest, torch.tensor(tets), pinned=pins).build()


class TestUntangle(unittest.TestCase):
    def test_regular_reflected_and_collapsed(self):
        rest = torch.tensor([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0],
                             [0.5, math.sqrt(3) / 6, math.sqrt(2 / 3)]], dtype=torch.float64)
        model = TetModelBuilder(rest, torch.arange(4)[None]).build()
        for scale in (1, -2, 0):
            q = tet_quality(model, scale * rest)
            self.assertAlmostEqual(q.volume_ratio.item(), scale ** 3)
            self.assertAlmostEqual(q.mean_ratio.item(), (scale > 0) - (scale < 0))

    def test_noop_and_constraints(self):
        model = cuboid(2)
        x = model.rest * 0.1
        self.assertTrue(torch.equal(untangle_tets(model, x), x))
        x[13] = 0
        model.pinned[13] = True
        with self.assertRaisesRegex(RuntimeError, "only fixed"):
            untangle_tets(model, x)

    def test_infeasible_boundary(self):
        model = cuboid(2)
        # A flat boundary encloses no volume, even with a free center.
        x = model.rest.clone()
        x[:, 2] = 0
        with self.assertRaises(RuntimeError):
            untangle_tets(model, x)

    def test_coplanar_cells(self):
        model = cuboid(2)
        x = model.rest.clone()
        x[13, 2] = 0
        ratio = tet_quality(model, x).volume_ratio
        self.assertEqual(ratio.min().item(), 0)
        self.assertTrue((tet_quality(model, untangle_tets(model, x)).volume_ratio > 0).all())

    def check_repair(self, device, scale):
        model = cuboid(4, scale, device)
        fixed = model.pinned.clone()
        fixed[model.faces] = True
        x = model.rest.clone()
        x[:, 0] += 0.25 * x[:, 1]
        x[model.pinned, 0] += 0.1 * scale
        x[62] += x.new_tensor([2, -1, 1]) * scale
        original = x.clone()
        self.assertLess(tet_quality(model, x).volume_ratio.min().item(), 0)
        y = untangle_tets(model, x)
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(y[fixed], original[fixed]))
        self.assertTrue((tet_quality(model, y).volume_ratio > 0).all())

    def test_deformed_boundary_and_pins(self):
        for scale in (1e-4, 1.0, 1e4):
            with self.subTest(scale=scale):
                self.check_repair("cpu", scale)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_repair("cuda", 1.0)

    def test_invalid_input(self):
        model = cuboid(2)
        with self.assertRaises(ValueError):
            tet_quality(model, model.rest[:-1])
        with self.assertRaises(ValueError):
            untangle_tets(model, model.rest * torch.nan)
