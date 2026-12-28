import unittest

import numpy as np

from inkbench.dataset import read, audit, encoded
from inkbench.experiment import run, pool, transform
from inkbench.pack import archive, files, replay
from tests.test_split import small


class Experiment(unittest.TestCase):
    def test_gate_and_lineage(self):
        m = small()
        m["train"][0] = m["test"][0]
        ds = read(encoded(m))
        a = audit(ds)
        with self.assertRaises(ValueError):
            run(ds, a)
        report, models = run(ds, a, True)
        self.assertNotIn("train/0",report["train"])
        self.assertEqual(report["test"], [f"test/{i}" for i in range(6)])
        self.assertEqual(models["expanded"].shape, (15,65))
        np.testing.assert_array_equal(models["plain"][:,1:],pool(ds.pixels[1:6]))
        m["train"][::2] = m["test"][::2]
        ds = read(encoded(m))
        with self.assertRaises(ValueError):
            run(ds,a,True)
        with self.assertRaises(ValueError):
            run(ds,audit(ds),True)

    def test_exact_oracle_and_replay(self):
        ds = read(encoded(small()))
        a = audit(ds)
        report, models = run(ds,a)
        parts = files(ds,a,report,models)
        self.assertEqual(replay(archive(parts)), report)
        for view, r in report["results"].items():
            for name in models:
                mat = np.frombuffer(parts[name+".u16"],dtype="<u2").reshape(-1,65)
                q = pool(transform(ds.pixels[-6:], view)).astype(np.int64)
                nn = ((mat[None,:,1:] - q[:,None,:])**2).sum(2).argmin(1)
                np.testing.assert_array_equal(nn, r[name]["nearest"])
                np.testing.assert_array_equal(mat[nn,0], r[name]["predictions"])
                self.assertEqual(np.trace(r[name]["matrix"]), r[name]["correct"])
            self.assertEqual(r["expanded"]["correct"] - r["plain"]["correct"],
                             r["paired"]["gained"] - r["paired"]["lost"])
        for target in parts:
            with self.assertRaises(ValueError):
                replay(archive({**parts, target:b"corrupt"}))
