from __future__ import annotations

import unittest

from additional_experiments.core import (
    NAME_ONLY,
    PAIR_LEVEL_SHUFFLED_GOOD_NAME,
    SIMILAR_BUT_WRONG_NAME,
    GoodNamePair,
    assign_clone_donors,
    assign_sattolo_donors,
    build_name_only_prompt,
    build_renamed_prompt,
    index_good_name_mapping,
    rename_target_with_donor,
)


def record(pair_id: str, label: str, left: str = "left", right: str = "right") -> dict:
    return {
        "pair_id": pair_id,
        "dataset": "fixture",
        "language": "py",
        "condition": "good_name",
        "expected_label": label,
        "methods": [
            {"index": 0, "name": left, "code": f"def {left}():\n    return 1", "code_hash": "a"},
            {"index": 1, "name": right, "code": f"def {right}():\n    return 2", "code_hash": "b"},
        ],
    }


class AssignmentTests(unittest.TestCase):
    def test_sattolo_is_deterministic_derangement_and_uses_each_donor_once(self) -> None:
        ids = tuple(f"fixture/py/Clone{i}" for i in range(8))
        first = assign_sattolo_donors(ids, 20260827, "fixture", "py")
        second = assign_sattolo_donors(ids, 20260827, "fixture", "py")
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(ids))
        self.assertTrue(all(target != donor for target, donor in zip(ids, first, strict=True)))

    def test_clone_donors_are_one_to_one_and_require_equal_population(self) -> None:
        targets = ("fixture/py/NonClone0", "fixture/py/NonClone1")
        donors = ("fixture/py/Clone0", "fixture/py/Clone1")
        assigned = assign_clone_donors(targets, donors, 20260827, "fixture", "py")
        self.assertEqual(set(assigned), set(donors))
        with self.assertRaisesRegex(ValueError, "equal Clone and NonClone counts"):
            assign_clone_donors(targets, donors[:1], 20260827, "fixture", "py")


class PromptTests(unittest.TestCase):
    def test_mapping_join_requires_exactly_two_ordered_names_and_all_records(self) -> None:
        items = [record("fixture/py/Clone0", "Clone")]
        rows = [{"source_id": "fixture/py/Clone0", "renames": [
            {"masked": "method_0", "good_name": "left"},
            {"masked": "method_1", "good_name": "right"},
        ]}]
        self.assertEqual(index_good_name_mapping(items, rows)[items[0]["pair_id"]].right, "right")
        with self.assertRaisesRegex(ValueError, "missing pair IDs"):
            index_good_name_mapping(items + [record("fixture/py/Clone1", "Clone")], rows)

    def test_name_only_contains_mapping_names_and_no_code(self) -> None:
        item = record("fixture/py/Clone0", "Clone", "target_left", "target_right")
        names = GoodNamePair(item["pair_id"], "mapped_left", "mapped_right")
        prompt = build_name_only_prompt(item, names, "manifest", "mapping")
        user = prompt.input[1]["content"]
        self.assertIn("mapped_left", user)
        self.assertIn("mapped_right", user)
        self.assertNotIn("return 1", user)
        self.assertEqual(prompt.metadata["condition"], NAME_ONLY)
        self.assertEqual(prompt.task, "clone_detection")

    def test_name_only_uses_the_same_minimal_type4_definition(self) -> None:
        item = record("fixture/py/Clone0", "Clone")
        names = GoodNamePair(item["pair_id"], "mapped_left", "mapped_right")

        prompt = build_name_only_prompt(item, names, "manifest", "mapping")

        self.assertEqual(
            prompt.input[1]["content"],
            """You are given only the names of two methods.

A Type-4 code clone pair consists of two code fragments that implement the same functionality but use different syntax or structure.

Based only on these names, determine whether the two methods are
Type-4 code clones.

[Method name 1]
mapped_left

[Method name 2]
mapped_right""",
        )

    def test_renamed_prompt_records_donor_and_preserves_target_identity_and_label(self) -> None:
        item = record("fixture/py/Clone0", "Clone")
        renamed = record(item["pair_id"], "Clone", "donor_left", "donor_right")
        prompt = build_renamed_prompt(
            renamed,
            target=item,
            donor=GoodNamePair("fixture/py/Clone1", "donor_left", "donor_right"),
            experiment=PAIR_LEVEL_SHUFFLED_GOOD_NAME,
            seed=20260827,
            manifest_hash="manifest",
            mapping_hash="mapping",
        )
        self.assertEqual(prompt.metadata["id"], item["pair_id"])
        self.assertEqual(prompt.metadata["expected_label"], "Clone")
        self.assertEqual(prompt.metadata["condition"], PAIR_LEVEL_SHUFFLED_GOOD_NAME)
        self.assertEqual(prompt.provenance["donor_pair_id"], "fixture/py/Clone1")
        self.assertIn("def donor_left", prompt.input[1]["content"])

    def test_wrong_name_experiment_requires_nonclone_target(self) -> None:
        item = record("fixture/py/Clone0", "Clone")
        with self.assertRaisesRegex(ValueError, "NonClone"):
            build_renamed_prompt(
                item,
                target=item,
                donor=GoodNamePair("fixture/py/Clone1", "x", "y"),
                experiment=SIMILAR_BUT_WRONG_NAME,
                seed=1,
                manifest_hash="manifest",
                mapping_hash="mapping",
            )

    def test_rename_applies_selected_names_to_each_method(self) -> None:
        item = record("fixture/py/Clone0", "Clone")
        renamed = rename_target_with_donor(
            item, GoodNamePair("fixture/py/Clone1", "new_left", "new_right")
        )
        self.assertEqual([method["name"] for method in renamed["methods"]], ["new_left", "new_right"])
        self.assertIn("def new_left", renamed["methods"][0]["code"])
        self.assertEqual(renamed["pair_id"], item["pair_id"])


if __name__ == "__main__":
    unittest.main()
