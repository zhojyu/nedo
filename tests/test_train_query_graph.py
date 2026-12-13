"""Run with python -m unittest discover -s tests -p test_train_query_graph.py."""
from dataclasses import replace
import unittest

import torch


def fixture():
    from nedo.model import ModelBuilder

    # Five closely spaced sheets deliberately overflow both training row limits.
    n = 9
    layer, row, col = torch.meshgrid(torch.arange(5), torch.arange(n), torch.arange(n), indexing="ij")
    p = torch.stack((row * 0.004, layer * 0.001, col * 0.004), -1).reshape(-1, 3).cuda()
    i = torch.arange(len(p)).reshape(5, n, n)[:, :-1, :-1].reshape(-1)
    faces = torch.stack((i, i + n + 1, i + n, i, i + 1, i + n + 1), 1).reshape(-1, 3)
    return ModelBuilder(p, faces.cuda()).build(filter_rings=2), p


@unittest.skipUnless(torch.cuda.is_available(), "NeDO contact queries require CUDA")
class TrainQueryGraphTest(unittest.TestCase):
    def same(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertEqual(len(a.tensors()), 4)
            for x, y in zip(a.tensors(), b.tensors()):
                self.assertEqual(x.dtype, torch.int32)
                self.assertEqual(x.device, y.device)
                self.assertTrue(torch.equal(x, y))

    def test_growth_caps_replay_and_output_ownership(self):
        from nedo.collision.hash import Detector
        from nedo.config import SolverConfig
        from nedo.train.batch import detect_batch

        model, dense = fixture()
        inputs = torch.stack((dense, dense * 30))
        self.assertFalse(SolverConfig().train_query_graph)
        for limits in ((None, None), (256, 512)):
            with self.subTest(limits=limits):
                base = SolverConfig(vt_buffer_size=limits[0], ee_buffer_size=limits[1])
                enabled = replace(base, train_query_graph=True)
                targets = [Detector(model, enabled) for _ in range(2)]
                controls = [Detector(model, base) for _ in range(2)]
                first = detect_batch(targets, inputs, 0.020)
                self.same(first, detect_batch(controls, inputs, 0.020))
                saved = [tuple(t.clone() for t in p.tensors()) for p in first]
                self.assertTrue(all(t.numel() == 0 for t in first[1].tensors()))
                query = targets[0].captured_query
                self.assertIsNotNone(query.graph)
                self.assertTrue(query.training)
                self.assertIsNone(controls[0].captured_query.graph)
                rows = tuple(int(targets[0].buffers[k][1].max()) for k in ("vt", "ee"))
                self.assertTrue(rows[0] > 256 and rows[1] > 512)
                if limits[0] is None:
                    self.assertTrue(all(c >= r for c, r in zip(query.capacities, rows)))
                else:
                    self.assertEqual(query.capacities, limits)
                for x in (inputs.flip(0), inputs):
                    self.same(detect_batch(targets, x, 0.020), detect_batch(controls, x, 0.020))
                    self.assertIs(targets[0].captured_query, query)
                self.same(detect_batch([targets[0]] * 2, inputs, 0.020),
                          detect_batch([controls[0]] * 2, inputs, 0.020))
                self.assertIsNone(targets[0].captured_query.graph)
                for result, before in zip(first, saved):
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(result.tensors(), before)))

    def test_switch_between_training_inference_and_no_capture(self):
        from nedo.collision.hash import Detector
        from nedo.config import SolverConfig
        from nedo.train.batch import detect_batch

        model, dense = fixture()
        config = SolverConfig(train_query_graph=True)
        d = Detector(model, config)
        ref = [Detector(model, config).detect(dense, 0.020, capture=False)]
        self.same(detect_batch([d], dense[None], 0.020), ref)
        training = d.captured_query
        self.same([d.detect(dense, 0.020, capture=True)], ref)
        inference = d.captured_query
        self.assertIsNot(inference, training)
        self.assertFalse(inference.training)
        self.assertIsNotNone(inference.graph)
        self.same(detect_batch([d], dense[None], 0.020), ref)
        self.assertIsNot(d.captured_query, inference)
        self.assertTrue(d.captured_query.training)
        d.config = replace(config, cuda_graph=False)
        self.same(detect_batch([d], dense[None], 0.020), ref)
        self.assertIsNone(d.captured_query.graph)
