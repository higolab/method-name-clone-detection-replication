from __future__ import annotations

from collections import Counter
import random
import unittest

from rename.good_name.name_pool import build_name_pool
from rename.semantic_mismatch_name.select import (
    MismatchSelectionError,
    choose_semantic_mismatch_name,
    cosine,
)


class NameSelectionTest(unittest.TestCase):
    def test_name_pool_is_sorted_and_keeps_all_method_ids(self) -> None:
        rows = [
            {"method_id": "b", "good_name": "read"},
            {"method_id": "a", "good_name": "read"},
            {"method_id": "c", "good_name": "write"},
        ]
        self.assertEqual(
            build_name_pool(rows),
            [
                {"name": "read", "count": 2, "method_ids": ["a", "b"]},
                {"name": "write", "count": 1, "method_ids": ["c"]},
            ],
        )

    def test_mismatch_selection_is_seeded_and_uses_bottom_similarity(self) -> None:
        usage: Counter[str] = Counter()
        selected, metadata = choose_semantic_mismatch_name(
            rng=random.Random(7),
            good_name="read",
            similarities={"read": 1.0, "parse": 0.8, "paint": -0.2, "sing": 0.1},
            usage_counts=usage,
            max_name_uses=1,
        )
        self.assertEqual(selected, "paint")
        self.assertEqual(metadata["similarity"], -0.2)
        self.assertEqual(usage["paint"], 1)

    def test_cosine_rejects_dimension_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            cosine([1.0], [1.0, 2.0])

    def test_cosine_rejects_dimension_mismatch_before_zero_vector_handling(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            cosine([0.0], [0.0, 0.0])

    def test_cosine_rejects_zero_norm_vectors(self) -> None:
        with self.assertRaisesRegex(ValueError, "zero norm"):
            cosine([0.0, 0.0], [1.0, 0.0])

    def test_mismatch_selection_fails_when_bottom_candidates_reach_usage_cap(self) -> None:
        with self.assertRaisesRegex(MismatchSelectionError, "bottom-quantile and usage-cap protocol"):
            choose_semantic_mismatch_name(
                rng=random.Random(7),
                good_name="read",
                similarities={"read": 1.0, "paint": -0.2, "sing": 0.1},
                usage_counts=Counter({"paint": 1}),
                max_name_uses=1,
            )


if __name__ == "__main__":
    unittest.main()
