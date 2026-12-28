from __future__ import annotations

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

from rename.semantic_mismatch_name import run
from rename.semantic_mismatch_name.selection_artifacts import read_complete_semantic_mismatch_selection
from rename.semantic_mismatch_name.selection_run import run_semantic_mismatch_selection
from rename.semantic_mismatch_name.variant_run import run_semantic_mismatch_apply


class SemanticMismatchModuleBoundariesTest(unittest.TestCase):
    def test_cli_parses_independent_select_and_apply_commands(self) -> None:
        arguments = (
            ("select", "--name-pool-dir", "pool"),
            ("apply", "--mask-dir", "mask", "--selection-dir", "selection"),
        )
        for command, *paths in arguments:
            with self.subTest(command=command), patch.object(
                sys,
                "argv",
                [
                    "semantic-mismatch",
                    command,
                    "--dataset",
                    "d",
                    "--language",
                    "l",
                    "--embedding-model",
                    "m",
                    *paths,
                    "--output-dir",
                    "out",
                ],
            ):
                args = run.parse_args()

            self.assertEqual(args.command, command)
        self.assertTrue(callable(run_semantic_mismatch_selection))
        self.assertTrue(callable(read_complete_semantic_mismatch_selection))
        self.assertTrue(callable(run_semantic_mismatch_apply))

    def test_apply_defaults_dataset_output_to_semantic_mismatch_variant_directory(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                "semantic-mismatch",
                "apply",
                "--dataset", "scb",
                "--language", "java",
                "--embedding-model", "embedding-model",
                "--mask-dir", "mask",
                "--selection-dir", "selection",
            ],
        ):
            args = run.parse_args()

        self.assertEqual(
            args.output_dir,
            Path("experiment/output/dataset_variants/semantic_mismatch_name/scb/java"),
        )


if __name__ == "__main__":
    unittest.main()
