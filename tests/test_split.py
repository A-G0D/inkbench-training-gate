import unittest

import numpy as np
from PIL import Image

from inkbench.dataset import SAMPLE, audit, encoded, read


def small():
    rng = np.random.default_rng(11)
    obj = dict(schema="ink-1", side=32, credit="test", name="test", source="test",
               license="CC0-1.0", split="fixture")
    for s in ["train", "val", "test"]:
        obj[s] = [[i % 2, rng.bytes(1024).hex()] for i in range(6)]
    return obj


class SplitTest(unittest.TestCase):
    def test_controlled_crop_and_group(self):
        m = small()
        original = Image.frombytes("L", (32, 32), bytes.fromhex(m["test"][0][1]))
        crop = original.crop((3, 3, 29, 29)).resize((32, 32), Image.Resampling.LANCZOS)
        m["train"][0][1] = crop.tobytes().hex()
        m["train"][1] = m["val"][1]
        m["groups"] = {"val/2":"A", "test/3":"A", "train/4":"A"}
        report = audit(read(encoded(m)))
        self.assertEqual(report["excluded"], ["train/0", "train/1", "train/4", "val/2"])
        self.assertEqual(report["counts"]["test"]["kept"], 6)
        crop_hit = next(i for i in report["issues"] if i["kind"] == "crop")
        self.assertEqual(crop_hit["source"], "test/0")
        self.assertEqual(crop_hit["distance"], 0)
        self.assertEqual(crop_hit["insets"], (10,)*4)

    def test_missing_class(self):
        m = small()
        m["train"][::2] = m["test"][::2]
        self.assertTrue(audit(read(encoded(m)))["blockers"])

    def test_invalid(self):
        for bad in [False, 11, -1, 2.0]:
            m = small()
            m["train"][0][0] = bad
            with self.assertRaises(ValueError):
                read(encoded(m))
        for bad in [b'{"a":0,"a":0}', b'\x1f\x8b', b'[]']:
            with self.assertRaises(ValueError):
                read(bad)

    def test_vb(self):
        m = small()
        del m["val"]
        m.update(schema="vb-1", side=8)
        for s in ["train","test"]:
            for row in m[s]:
                row[1] = row[1][:128]
        self.assertEqual(audit(read(encoded(m)))["windows"], 0)

    def test_provenance(self):
        self.assertEqual(read(SAMPLE.read_bytes()).identity,
                         "74af731d872ae7e6343e4c7b2d4035803061d4a6dcc1129140fbeb2136a968bc")
