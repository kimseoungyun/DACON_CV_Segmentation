import random
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from codes.custom_dataset import records, SatelliteDataset
from codes.cutmix import cutmix
from codes.dataloader import split
from codes.demo import create
from codes.inference import evaluate, tiled
from codes.model_loader import load_model
from codes.utils import metrics, summarize, rle_decode, rle_encode, binary


class Masks(unittest.TestCase):
    def test_rle_rectangular(self):
        m = np.array([[1,0,0],[0,1,1]], np.uint8)
        self.assertEqual(rle_encode(m), "1 1 5 2")
        np.testing.assert_array_equal(m, rle_decode("1 1 5 2", m.shape))

    def test_empty(self):
        for code in ("-1", "", None, np.nan):
            self.assertEqual(rle_encode(rle_decode(code,(2,4))), "-1")

    def test_bad_rle(self):
        for code in ("1", "0 2", "8 2", "1 4 3 1", "1 0"):
            with self.assertRaises(ValueError):
                rle_decode(code, (2,4))

    def test_cutmix(self):
        m = np.zeros((22, 70), np.uint8)
        img = np.zeros((22, 70, 3), np.uint8)
        a, b = cutmix(img, img+1, m, m+1, random.Random(42))
        self.assertTrue(0 < b.sum() < b.size)
        np.testing.assert_array_equal(a[:,:,1], b)
        self.assertEqual(m.sum(), 0)

    def test_threshold(self):
        self.assertEqual(binary(np.array([.34,.35,.36]),.35).tolist(), [False,True,True])
        with self.assertRaises(ValueError):
            binary(np.array([np.nan]),.35)

    def test_per_image_metrics(self):
        m = np.eye(5, dtype=bool)
        a = metrics(m,m)
        b = metrics(m,m*0)
        c = metrics(m*0,m*0)
        self.assertEqual(a["boundary_iou"], 1)
        self.assertEqual(b["boundary_iou"], 0)
        self.assertEqual(summarize([a,b,c])["dice_excluding_empty_pairs"], .5)
        self.assertEqual(summarize([a,b,c])["small_hit_rate"], .5)
        self.assertEqual(summarize([a,b,c])["dice"], 2/3)
        self.assertIsNone(summarize([c])["small_hit_rate"])

    def test_seams_and_last_pixel(self):
        for shape in [(4,7),(37,54),(64,64),(91,27)]:
            x = np.random.default_rng(0).random((*shape,3)).astype(np.float32)
            for stride in (19,32):
                np.testing.assert_allclose(tiled(x,lambda t:t[:,:,0],32,stride),
                                           x[:,:,0], atol=1e-6)
        with self.assertRaises(ValueError):
            tiled(x,lambda t:t[:,:,0],32,33)

    def test_no_validation_augmentation(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"data"
            create(folder)
            rows = records(folder/"synthetic.csv")
            groups = {r[0]:str(i//2) for i,r in enumerate(rows)}
            train,val = split(rows, groups=groups)
            self.assertEqual(split(rows[::-1],groups=groups),(train,val))
            self.assertFalse({groups[r[0]] for r in train} & {groups[r[0]] for r in val})
            with self.assertRaises(ValueError):
                SatelliteDataset(val,mix=.5)
            ds = SatelliteDataset(val,32)
            for a,b in zip(ds[0],ds[0]):
                self.assertTrue(torch.equal(a,b))
            model = torch.nn.Conv2d(3,1,1)
            first = evaluate(model,val,["resize"],32,24,.35,256)
            other = evaluate(model,val[::-1],["resize"],32,24,.35,256)
            self.assertEqual(first["resize"]["dice"],other["resize"]["dice"])

    def test_unet_cpu(self):
        torch.set_num_threads(2)
        with torch.no_grad():
            y = load_model().eval()(torch.zeros(1,3,32,48))
        self.assertEqual(tuple(y.shape), (1,1,32,48))
        self.assertTrue(torch.isfinite(y).all())

    def test_validation_ids(self):
        from codes.inference import validation_rows
        rows = [("a",), ("b",)]
        self.assertEqual(validation_rows(rows, {"train": ["a"], "val": ["b"]}), rows[1:])
        for val in ([], ["a"], ["b", "b"], ["absent"], "b", [None], [["b"]]):
            with self.subTest(val=val), self.assertRaises(ValueError):
                validation_rows(rows, {"train": ["a"], "val": val})

    def test_pixel_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "data"
            create(folder)
            rows = records(folder / "synthetic.csv")[:2]
            a, b = (torch.nn.Conv2d(3, 1, 1) for _ in range(2))
            for net, bias in [(a, -2.), (b, 2.)]:
                torch.nn.init.zeros_(net.weight)
                torch.nn.init.constant_(net.bias, bias)
            scores = evaluate(a, rows, ["resize", "tile"], 32, 24, .5, 256,
                              cpu_reference=b.eval())
            for item in scores.values():
                delta = item["cpu_comparison"]
                self.assertGreater(delta["pixels"], 0)
                self.assertEqual(delta["changed_pixels"], delta["pixels"])
                self.assertGreater(delta["max_probability_delta"], .7)
