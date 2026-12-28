"""Regression, hard boundaries, side effects and evidence round trip."""
import json
import unittest
from io import BytesIO
from zipfile import ZipFile

from inkbench.dataset import audit, read
from inkbench.experiment import run
from inkbench.pack import archive, files, replay
from inkbench.regions import search, plan, LIMIT
from tests.region_fixture import fixture
from tests.frozen_crops import workload
from tests.benchmark import FROZEN, metrics


class RegionTests(unittest.TestCase):
    def test_evidence(self):
        ds = read(fixture())
        checks = audit(ds)
        self.assertEqual(checks["excluded"],["train/30"])
        self.assertEqual(checks["issues"][0]["source"],"val/0")
        self.assertEqual(checks["issues"][0]["region"],
                         dict(box=(1,4,27,30),filter="LANCZOS",votes=4,mae=0))
        with self.assertRaises(ValueError):
            run(ds,checks)
        report, params = run(ds,checks,True)
        self.assertNotIn("train/30",report["train"])
        self.assertEqual(report["test"],[f"test/{i}" for i in range(30)])
        raw = archive(files(ds,checks,report,params))
        with ZipFile(BytesIO(raw)) as z:
            self.assertIn("regions.py",json.loads(z.read("manifest.json"))["code"])
            self.assertEqual(json.loads(z.read("audit.json"))["regions"]["added"],1)
        self.assertEqual(replay(raw),report)

    def test_boundaries(self):
        coords, boxes = plan()
        self.assertEqual(len(set(boxes)),650)
        self.assertGreaterEqual(coords.min(),0)
        self.assertLess(coords.max(),1024)
        ds = read(fixture())
        pair = ds.pixels[[31,30]]
        extra, info = search(pair, {})
        self.assertEqual(extra[0,1]["source"],0)
        self.assertEqual(search(pair,{(0,1):None})[0],{})
        self.assertLessEqual(info["verified"],LIMIT)
        self.assertEqual(search(pair[:,:16,:16],{})[0],{})
        self.assertEqual(search(pair[:1],{})[1]["queries"],0)
        # Exact central anchors alone cannot approve a match after border corruption.
        altered = pair.copy()
        altered[1,:4] = 255 - altered[1,:4]
        self.assertEqual(search(altered,{})[0],{})

    def test_frozen_validation(self):
        pixels,truth,key = workload()
        self.assertEqual(key,FROZEN)
        self.assertEqual(len(set(t["parent"] for t in truth)),600)
        # Separate direction and distractor accounting from the integration benchmark.
        sample = [dict(parent=0,stratum="a"),dict(parent=1,stratum="a")]
        counts = metrics([(0,2),(0,3),(0,1),(2,3)],sample,2)["all"]
        self.assertEqual((counts["tp"],counts["fp"],counts["fn"]),(1,1,1))
