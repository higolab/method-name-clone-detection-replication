from __future__ import annotations

import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[7]
GPT_ADAPTER_DIR = (
    REPO_ROOT / "experiment/src/inference/adapters/closed/gpt-5_6_sol"
)
CLONE_PIPELINE = GPT_ADAPTER_DIR / "run_pipeline.sh"
ADDITIONAL_PIPELINE = (
    REPO_ROOT / "experiment/src/additional_experiments/run_gpt_pipeline.sh"
)


def run_dry_prepare(script: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), "--dry-run", "prepare"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


class GptBatchPipelineTest(unittest.TestCase):
    def test_clone_detection_prepare_expands_fixed_twenty_targets(self) -> None:
        completed = run_dry_prepare(CLONE_PIPELINE)

        self.assertEqual(completed.returncode, 0, completed.stderr)
        group_lines = [
            line for line in completed.stdout.splitlines() if line.startswith("[")
        ]
        self.assertEqual(len(group_lines), 20)
        self.assertIn("[femp/java/original] prepare", group_lines)
        self.assertIn("[scb/py/semantic_mismatch_name] prepare", group_lines)
        self.assertIn(
            "experiment/output/prompts/clone_detection/femp/java/original/prompts.jsonl",
            completed.stdout,
        )
        self.assertIn(
            "experiment/output/inference/gpt-5_6_sol/scb/py/"
            "semantic_mismatch_name/type4_clone_definition_prompt.jsonl",
            completed.stdout,
        )

    def test_additional_prepare_expands_fixed_fifteen_targets(self) -> None:
        completed = run_dry_prepare(ADDITIONAL_PIPELINE)

        self.assertEqual(completed.returncode, 0, completed.stderr)
        group_lines = [
            line for line in completed.stdout.splitlines() if line.startswith("[")
        ]
        self.assertEqual(len(group_lines), 15)
        self.assertIn("[name_only/femp/java] prepare", group_lines)
        self.assertIn("[similar_but_wrong_name/scb/py] prepare", group_lines)
        self.assertIn(
            "experiment/output/prompts/additional/name_only/femp/java/prompts.jsonl",
            completed.stdout,
        )
        self.assertIn(
            "experiment/output/additional/inference/gpt-5_6_sol/"
            "similar_but_wrong_name/scb/py/type4_clone_definition_prompt.jsonl",
            completed.stdout,
        )


if __name__ == "__main__":
    unittest.main()
