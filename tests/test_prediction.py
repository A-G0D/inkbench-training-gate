import unittest

import numpy as np

from inkbench.experiment import _sparse_suffix, predict


class Prediction(unittest.TestCase):
    def test_sparse_and_dense_are_exact(self):
        rng = np.random.default_rng(102)
        bank = rng.integers(0, 4081, size=(28, 65), dtype=np.uint16)
        bank[:, 0] %= 10
        query = rng.integers(0, 4081, size=(259, 64), dtype=np.uint16)
        query[:2] = [[0] * 64, [4080] * 64]
        for changed in (0, 1, 4, 5, 64):
            bank[-7:, 1:] = bank[:7, 1:]
            bank[-7:, 1:1+changed] = 4080 - bank[:7, 1:1+changed]
            query[2:9] = bank[-7:, 1:]
            self.assertEqual(_sparse_suffix(bank[:, 1:])[0], 7 if changed <= 4 else 0)
            self.check_oracle(bank, query)
        self.check_oracle(bank[:-1], query[:1])

    def check_oracle(self, bank, query):
        original = bank.copy()
        difference = query.astype(np.int64)[:, None, :] - bank[None, :, 1:]
        expected = (difference**2).sum(axis=2).argmin(axis=1)
        labels, indices = predict(bank, query)
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_array_equal(labels, bank[expected, 0])
        np.testing.assert_array_equal(bank, original)

    def test_cross_bank_tie_retains_original(self):
        bank = np.zeros((8, 65), dtype="<u2")
        bank[:, 0] = np.arange(8)
        bank[-2:, 28] = 4080
        queries = np.zeros((3, 64), dtype="<u2")
        queries[:, 27] = [2039, 2040, 2041]
        self.assertEqual(predict(bank, queries)[1].tolist(), [0, 0, 6])
