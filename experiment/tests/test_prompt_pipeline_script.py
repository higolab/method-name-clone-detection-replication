from __future__ import annotations

from pathlib import Path
import subprocess
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "experiment/src/prompts/run_pipeline.sh"


class PromptPipelineScriptTest(unittest.TestCase):
    def run_script(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT), *arguments],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_method_naming_dry_run_declares_five_mask_prompt_operations(self) -> None:
        result = self.run_script("--dry-run", "method-naming")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("-m prompts.run method-naming"), 5)
        for dataset, language in (
            ("femp", "java"),
            ("scb", "c"),
            ("scb", "cs"),
            ("scb", "java"),
            ("scb", "py"),
        ):
            self.assertIn(f"[{dataset}/{language}] method-naming", result.stdout)
            self.assertIn(f"--dataset {dataset}", result.stdout)
            self.assertIn(f"--language {language}", result.stdout)
            self.assertIn("--condition mask", result.stdout)
            self.assertIn("--variant-dir", result.stdout)
            self.assertIn("experiment/output/dataset_variants/mask", result.stdout)
            self.assertIn(
                f"experiment/output/prompts/method_naming/{dataset}/{language}/mask",
                result.stdout,
            )

    def test_clone_detection_dry_run_declares_four_condition_batch_for_five_groups(self) -> None:
        result = self.run_script("--dry-run", "clone-detection")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("-m prompts.run clone-detection-batch"), 5)
        self.assertEqual(result.stdout.count("--variant original=original"), 5)
        self.assertEqual(result.stdout.count("--variant mask=mask"), 5)
        for dataset, language in (
            ("femp", "java"),
            ("scb", "c"),
            ("scb", "cs"),
            ("scb", "java"),
            ("scb", "py"),
        ):
            self.assertIn(f"[{dataset}/{language}] clone-detection", result.stdout)
            self.assertIn(
                f"--variant good_name=good_name/{dataset}/{language}",
                result.stdout,
            )
            self.assertIn(
                "--variant semantic_mismatch_name="
                f"semantic_mismatch_name/{dataset}/{language}",
                result.stdout,
            )
        self.assertIn(
            "experiment/output/prompts/clone_detection",
            result.stdout,
        )

    def test_unknown_stage_fails_without_declaring_prompt_operations(self) -> None:
        result = self.run_script("--dry-run", "all")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown stage: all", result.stderr)
        self.assertNotIn("-m prompts.run", result.stdout)


if __name__ == "__main__":
    unittest.main()
