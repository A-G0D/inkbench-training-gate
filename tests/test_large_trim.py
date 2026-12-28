"""Keep the fallback bounded, pixel-exact and separate from existing decisions."""
import unittest
from io import BytesIO
import json
from zipfile import ZipFile

from inkbench import large_trim as lt
from inkbench.dataset import audit, read
from inkbench.experiment import run
from inkbench.pack import archive, files, replay
from tests.region_fixture import fixture
import numpy as np


class LargeTrim(unittest.TestCase):
    def setUp(self):
        self.ds = read(fixture(large=True))

    def test_quarantine_and_replay(self):
        checks = audit(self.ds)
        self.assertEqual(checks["excluded"],["train/30"])
        self.assertEqual(checks["regions"]["large_trim"]["added"],1)
        self.assertEqual(checks["issues"][0]["region"],
                         dict(method="large-trim",box=(0,12,20,32),filter="LANCZOS",mae=0.0))
        report, params = run(self.ds,checks,True)
        self.assertNotIn("train/30",report["train"])
        data = archive(files(self.ds,checks,report,params))
        with ZipFile(BytesIO(data)) as z:
            self.assertIn("large_trim.py",json.loads(z.read("manifest.json"))["code"])
        self.assertEqual(replay(data),report)

    def test_limits(self):
        coords,boxes = lt.placements()
        self.assertEqual(len(set(boxes)),534)
        self.assertTrue(0 <= coords.min() <= coords.max() < 1024)
        pair = self.ds.pixels[[30,31]].copy()
        self.assertEqual(lt.search(pair,{},{})[0][0,1]["source"],1)
        self.assertFalse(lt.search(pair,{(0,1):None},{})[0])
        self.assertFalse(lt.search(pair,{},{(0,1):dict(source=1)})[1]["queries"])
        repeated = np.concatenate([pair[:1],np.repeat(pair[1:],9,axis=0)])
        self.assertFalse(lt.search(repeated,{},{})[0])
        pair[0,0,0] ^= 1
        extra,stats = lt.search(pair,{},{})
        self.assertFalse(extra)
        self.assertLessEqual(stats["verified"],lt.MAX_PROPOSALS)
        self.assertFalse(lt.search(pair[:,:16,:16],{},{})[0])
