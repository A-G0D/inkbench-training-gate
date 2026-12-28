from copy import deepcopy
import unittest

import numpy as np

from inkbench.dataset import audit, encoded, read
from inkbench.experiment import run, validate, select, training_copy, RECIPES
from tests.test_split import small


class Selection(unittest.TestCase):
    def test_lock_precedes_holdout(self):
        ds = read(encoded(small()))
        check = audit(ds)
        lock, banks = validate(ds, check)
        # Perturb only held-out labels after the audit.
        ds.labels[-6:] ^= 1
        again, fresh = validate(ds, check)
        self.assertEqual(lock, again)
        for name in banks:
            np.testing.assert_array_equal(banks[name], fresh[name])
            self.assertLessEqual(len(banks[name]), lock["max_vectors"])
        bad = deepcopy(lock)
        bad["selected"] = "invented"
        with self.assertRaisesRegex(ValueError, "lock mismatch"):
            run(ds, check, lock=encoded(bad))

    def test_selection_floor_and_ties(self):
        def model(c, stress, cost):
            return dict(validation=dict(correct=c, total=100), stress_correct=stress, vectors=cost)
        models = dict(plain=model(92, 210, 100), low=model(90, 300, 200),
                      expensive=model(91, 211, 400), cheap=model(91, 211, 300))
        self.assertEqual(select(models), "cheap")
        self.assertFalse(models["low"]["eligible"])
        models["plain"]["stress_correct"] = 211
        self.assertEqual(select(models), "plain")

    def test_actual_masks_and_constant_rejection(self):
        x = np.full((32, 32), 255, np.uint8)
        for i in range(4):
            for copy, offset in [(1, 0), (2, 2)]:
                image, _, masked = training_copy(x, RECIPES["shield"][copy], i)
                self.assertEqual(masked, i == offset)
                self.assertEqual(image[15, 15], 0 if masked else 255)
        self.assertTrue(np.all(x == 255))
        m = small()
        m["val"][0][1] = "00"*1024
        ds = read(encoded(m))
        self.assertEqual(audit(ds)["constant"], ["val/0"])
        with self.assertRaisesRegex(ValueError, "Blocked"):
            validate(ds, audit(ds), True)
