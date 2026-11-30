"""Regression checks for bounded global sampling across split indexes."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from data import ModalityTable, MultimodalDataset
from global_context import GlobalRowPool


class GlobalContextTests(unittest.TestCase):
    def test_validation_draws_match_joined_pool_without_joining(self):
        table = SimpleNamespace(name="test")
        parts = {"train": np.array([5, 9, 1, 2, 7]), "val": np.array([8, 4, 0])}
        table.rows_for_split = lambda split, kind: parts[split]
        table.random_rows = ModalityTable.random_rows.__get__(table)
        dataset = MultimodalDataset.__new__(MultimodalDataset)
        dataset.context_split_kind = "block"
        dataset.context_splits = ["train", "val"]
        dataset.always_global_context = True
        dataset.random_global_exclude_query_location = False
        dataset._global_pools = {}
        joined = np.concatenate(list(parts.values()))
        for k in (2, len(joined), 12):
            for exclude in (None, 4, 999):
                expected = table.random_rows(np.random.default_rng(1), joined, k, exclude)
                rng = np.random.default_rng(1)
                with patch.object(dataset, "_context_rows", side_effect=AssertionError("joined splits")):
                    actual = dataset._sample_global_rows(table, rng, k, exclude, table, 0)
                np.testing.assert_array_equal(actual, expected)
        pool = dataset.global_row_pool(table, dataset.context_splits)
        self.assertIs(pool.parts[0], parts["train"])
        self.assertIs(pool.parts[1], parts["val"])

    def test_filtered_small_or_empty_eligible_pool(self):
        pool = GlobalRowPool([range(10000)])
        for limit in (0, 3):
            rows = pool.filtered_sample(np.random.default_rng(99), 8, lambda r: r < limit)
            self.assertEqual(sorted(rows.tolist()), list(range(limit)))


if __name__ == "__main__":
    unittest.main()
