import json
import unittest
from unittest.mock import patch

from inkbench.dataset import audit, read, encoded
from inkbench.experiment import run
from inkbench.gate import decide, SAMPLE_PIN, REFERENCE_PIN, PAIRS
from inkbench.pack import verify, files, archive
from tests.test_split import small


class Policy(unittest.TestCase):
    def test_threshold_boundaries(self):
        def scores(correct):
            return dict(correct=correct, matrix=[[correct, 100-correct], [0, 0]])
        rows = {v: dict(expanded=scores(95), other=scores(94 if v == "clean" else 95))
                for v in ("clean", "tilt12", "tilt24", "mask")}
        report = dict(selected="other", models=dict(expanded=dict(sha256=REFERENCE_PIN)),
                      test=list(range(100)), results=rows, dataset=SAMPLE_PIN)

        def check(t):
            return decide(report, [[100, t]] * PAIRS, {})["failures"]

        self.assertEqual(check(150), [])
        self.assertEqual(check(151), ["latency.ratio"])
        with self.assertRaises(ValueError):
            check(False)
        rows["clean"]["other"] = scores(89)
        rows["mask"]["other"] = scores(93)
        self.assertEqual(check(145), ["accuracy.floor", "accuracy.loss", "recall.0",
                                      "stress.mask", "stress.aggregate"])
        report["models"]["expanded"]["sha256"] = "changed"
        self.assertIn("reference.unverified", check(140))

    def test_recompute_and_invalid_inputs(self):
        ds = read(encoded(small()))
        checks = audit(ds)
        report, params = run(ds, checks)
        with patch("inkbench.gate.latency", return_value=[[100, 120]]*PAIRS):
            parts = files(ds, checks, report, params)
        with patch("inkbench.gate.latency", return_value=[[100, 170]]*PAIRS):
            _, old, fresh = verify(archive(parts))
        self.assertIn("reference.unverified", old["failures"])
        self.assertNotIn("latency.ratio", old["failures"])
        self.assertIn("latency.ratio", fresh["failures"])
        for k, v in [("verdict", "pass"), ("timing", None), ("failures", [])]:
            record = json.loads(parts["gate.json"])
            record[k] = v
            with self.assertRaises(ValueError):
                verify(archive({**parts, "gate.json": encoded(record)}))
        with self.assertRaises(ValueError):
            verify(archive(parts)+b"tail")

    def test_no_validation_cannot_pass(self):
        m = small()
        del m["val"]
        m.update(side=8, schema="vb-1")
        for s in ["train", "test"]:
            for row in m[s]:
                row[1] = row[1][:128]
        ds = read(encoded(m))
        checks = audit(ds)
        report, params = run(ds, checks)
        _, _, decision = verify(archive(files(ds, checks, report, params)))
        self.assertEqual(decision["verdict"], "block")
        self.assertEqual(decision["failures"], ["validation.missing"])
