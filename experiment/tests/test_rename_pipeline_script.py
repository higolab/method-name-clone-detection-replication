from __future__ import annotations

from pathlib import Path
import os
import shutil
import tempfile
import subprocess
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "experiment/src/rename/run_pipeline.sh"
DATASET_GROUPS = (
    ("femp", "java"),
    ("scb", "c"),
    ("scb", "cs"),
    ("scb", "java"),
    ("scb", "py"),
)


class RenamePipelineScriptTest(unittest.TestCase):
    def run_script(
        self,
        *arguments: str,
        environment: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        self.assertTrue(SCRIPT.is_file(), "rename pipeline script must exist")
        return subprocess.run(
            ["bash", str(SCRIPT), *arguments],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
            env=environment,
        )

    def copy_offline_pipeline(self, repo: Path) -> tuple[Path, Path]:
        copied_script = repo / "experiment/src/rename/run_pipeline.sh"
        copied_script.parent.mkdir(parents=True)
        shutil.copy2(SCRIPT, copied_script)
        python_bin = repo / "experiment/.venv/bin/python"
        python_bin.parent.mkdir(parents=True)
        python_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        python_bin.chmod(0o755)
        gpt_adapter = repo / "experiment/src/inference/adapters/closed/gpt-5_6_sol/run.sh"
        gpt_adapter.parent.mkdir(parents=True)
        gpt_adapter.write_text(
            "#!/usr/bin/env bash\n"
            "printf 'gpt:%s\\n' \"${OPENAI_MODEL:-}\" >> \"${CALLS}\"\n",
            encoding="utf-8",
        )
        gpt_adapter.chmod(0o755)
        embedding_adapter = repo / "experiment/src/rename/good_name/run_embedding_batch.sh"
        embedding_adapter.parent.mkdir(parents=True)
        embedding_adapter.write_text(
            "#!/usr/bin/env bash\n"
            "embedding_model=''\n"
            "while [[ $# -gt 0 ]]; do\n"
            "  if [[ $1 == --embedding-model ]]; then\n"
            "    embedding_model=$2\n"
            "    shift 2\n"
            "  else\n"
            "    shift\n"
            "  fi\n"
            "done\n"
            "printf 'embedding:%s\\n' \"${embedding_model}\" >> \"${CALLS}\"\n",
            encoding="utf-8",
        )
        embedding_adapter.chmod(0o755)
        return copied_script, repo / "adapter-calls.txt"

    def create_prepare_inputs(self, repo: Path) -> None:
        for dataset, language in DATASET_GROUPS:
            prompt = repo / (
                f"experiment/output/prompts/method_naming/{dataset}/"
                f"{language}/mask/prompts.jsonl"
            )
            prompt.parent.mkdir(parents=True)
            prompt.write_text("{}\n", encoding="utf-8")

    def create_embedding_prepare_inputs(self, repo: Path) -> None:
        for dataset, language in DATASET_GROUPS:
            manifest = repo / (
                f"experiment/output/dataset_variants/good_name/{dataset}/"
                f"{language}/manifest.json"
            )
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}\n", encoding="utf-8")

    def test_dry_run_exposes_all_fixed_pipeline_stages_for_five_groups(self) -> None:
        expected_fragments = {
            "prepare": "gpt-5_6_sol/run.sh prepare",
            "submit": "run.sh submit",
            "status": "run.sh status",
            "download": "run.sh download",
            "merge": "run.sh merge",
            "apply-good-name": "-m rename.good_name.run",
            "prepare-embeddings": "run_embedding_batch.sh prepare",
            "submit-embeddings": "run_embedding_batch.sh submit",
            "status-embeddings": "run_embedding_batch.sh status",
            "download-embeddings": "run_embedding_batch.sh download",
            "merge-embeddings": "run_embedding_batch.sh merge",
            "select-mismatch": "-m rename.semantic_mismatch_name.run select",
            "apply-mismatch": "-m rename.semantic_mismatch_name.run apply",
        }
        expected_groups = ("femp/java", "scb/c", "scb/cs", "scb/java", "scb/py")
        environment = {
            key: value
            for key, value in os.environ.items()
            if key != "OPENAI_EMBEDDING_MODEL"
        }

        for stage, command_fragment in expected_fragments.items():
            with self.subTest(stage=stage):
                result = self.run_script(
                    "--dry-run", stage, environment=environment
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count(command_fragment), 5)
                for group in expected_groups:
                    self.assertIn(f"[{group}]", result.stdout)

        prepared = self.run_script(
            "--dry-run", "prepare-embeddings", environment=environment
        )
        self.assertEqual(
            prepared.stdout.count(
                "--embedding-model OPENAI_EMBEDDING_MODEL_REQUIRED_AT_EXECUTION"
            ),
            5,
        )
        self.assertEqual(prepared.stdout.count("--request-size 128"), 5)
        self.assertEqual(
            prepared.stdout.count("experiment/src/rename/good_name/.batch/embedding-"), 5
        )
        for stage in ("prepare", "submit", "status", "download", "merge"):
            result = self.run_script(
                "--dry-run", f"{stage}-embeddings", environment=environment
            )
            self.assertEqual(
                result.stdout.count("experiment/src/rename/good_name/.batch/embedding-"),
                5,
            )
            self.assertNotIn("inference/adapters/closed/gpt-5_6_sol/.batch", result.stdout)
        selection = self.run_script(
            "--dry-run", "select-mismatch", environment=environment
        )
        self.assertEqual(selection.stdout.count("--seed 0"), 5)
        self.assertEqual(selection.stdout.count("--bottom-fraction 0.25"), 5)

    def test_unknown_stage_fails_without_running_a_command(self) -> None:
        result = self.run_script("--dry-run", "all")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown stage: all", result.stderr)
        self.assertNotIn("run.sh", result.stdout)
        removed = self.run_script("--dry-run", "embeddings")
        self.assertNotEqual(removed.returncode, 0)
        self.assertIn("unknown stage: embeddings", removed.stderr)
        self.assertNotIn("run_embedding_batch.sh", removed.stdout)

    def test_method_naming_results_are_written_below_rename_output(self) -> None:
        for stage in ("prepare", "merge", "apply-good-name"):
            with self.subTest(stage=stage):
                result = self.run_script("--dry-run", stage)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    "experiment/output/rename/scb/java/method_naming/good_name.jsonl",
                    result.stdout,
                )
                self.assertNotIn(
                    "experiment/output/inference/gpt-5_6_sol/method_naming",
                    result.stdout,
                )


    def test_dry_run_prepare_does_not_require_openai_environment_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            copied_script = repo / "experiment/src/rename/run_pipeline.sh"
            copied_script.parent.mkdir(parents=True)
            shutil.copy2(SCRIPT, copied_script)

            completed = subprocess.run(
                [str(copied_script), "--dry-run", "prepare"],
                cwd=repo,
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("OpenAI environment file does not exist", completed.stderr)
        self.assertEqual(
            completed.stdout.count("gpt-5_6_sol/run.sh prepare"),
            5,
        )

    def test_dry_run_embedding_model_uses_process_value_or_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            copied_script = repo / "experiment/src/rename/run_pipeline.sh"
            copied_script.parent.mkdir(parents=True)
            shutil.copy2(SCRIPT, copied_script)
            environment = {
                key: value
                for key, value in os.environ.items()
                if key not in {"OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL"}
            }

            absent = subprocess.run(
                [str(copied_script), "--dry-run", "prepare-embeddings"],
                cwd=repo,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )
            supplied = subprocess.run(
                [str(copied_script), "--dry-run", "prepare-embeddings"],
                cwd=repo,
                env={
                    **environment,
                    "OPENAI_EMBEDDING_MODEL": "caller-supplied-embedding-model",
                },
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertEqual(absent.returncode, 0, absent.stderr)
        self.assertEqual(
            absent.stdout.count(
                "--embedding-model OPENAI_EMBEDDING_MODEL_REQUIRED_AT_EXECUTION"
            ),
            5,
        )
        self.assertEqual(supplied.returncode, 0, supplied.stderr)
        self.assertEqual(
            supplied.stdout.count(
                "--embedding-model caller-supplied-embedding-model"
            ),
            5,
        )

    def test_offline_prepare_uses_explicit_openai_model_without_environment_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            copied_script, calls = self.copy_offline_pipeline(repo)
            self.create_prepare_inputs(repo)

            completed = subprocess.run(
                [str(copied_script), "prepare"],
                cwd=repo,
                env={
                    **os.environ,
                    "CALLS": str(calls),
                    "OPENAI_MODEL": "gpt-protocol-model",
                },
                text=True,
                capture_output=True,
                check=False,
            )
            observed_calls = calls.read_text(encoding="utf-8").splitlines()

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(observed_calls, ["gpt:gpt-protocol-model"] * 5)

    def test_offline_embedding_prepare_uses_explicit_model_without_environment_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            copied_script, calls = self.copy_offline_pipeline(repo)
            self.create_embedding_prepare_inputs(repo)

            completed = subprocess.run(
                [str(copied_script), "prepare-embeddings"],
                cwd=repo,
                env={
                    **os.environ,
                    "CALLS": str(calls),
                    "OPENAI_EMBEDDING_MODEL": "embedding-protocol-model",
                },
                text=True,
                capture_output=True,
                check=False,
            )
            observed_calls = calls.read_text(encoding="utf-8").splitlines()

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(observed_calls, ["embedding:embedding-protocol-model"] * 5)

    def test_offline_stages_require_explicit_models_before_adapter_invocation(self) -> None:
        cases = (
            ("prepare", "OPENAI_MODEL"),
            ("prepare-embeddings", "OPENAI_EMBEDDING_MODEL"),
        )
        for stage, variable in cases:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as root:
                repo = Path(root)
                copied_script, calls = self.copy_offline_pipeline(repo)
                environment = {
                    key: value
                    for key, value in os.environ.items()
                    if key not in {"OPENAI_MODEL", "OPENAI_EMBEDDING_MODEL"}
                }
                environment["CALLS"] = str(calls)

                completed = subprocess.run(
                    [str(copied_script), stage],
                    cwd=repo,
                    env=environment,
                    text=True,
                    capture_output=True,
                    check=False,
                )

                self.assertEqual(completed.returncode, 1)
                self.assertIn(
                    f"{variable} is required for offline stage: {stage}",
                    completed.stderr,
                )
                self.assertFalse(calls.exists())

    def test_offline_merge_uses_explicit_model_before_reporting_failures(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            copied_script = repo / "experiment/src/rename/run_pipeline.sh"
            copied_script.parent.mkdir(parents=True)
            shutil.copy2(SCRIPT, copied_script)
            python_bin = repo / "experiment/.venv/bin/python"
            python_bin.parent.mkdir(parents=True)
            python_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            python_bin.chmod(0o755)
            adapter = repo / (
                "experiment/src/inference/adapters/closed/gpt-5_6_sol/run.sh"
            )
            adapter.parent.mkdir(parents=True)
            adapter.write_text(
                "#!/usr/bin/env bash\n"
                "work_dir=''\n"
                "for arg in \"$@\"; do\n"
                "  [[ $arg == */.batch/* ]] && work_dir=$arg\n"
                "done\n"
                "printf '%s:%s\\n' \"${work_dir##*/}\" \"${OPENAI_MODEL:-}\" "
                ">> \"${MERGE_CALLS}\"\n"
                "[[ ${work_dir} != *method-naming-scb-cs-mask ]]\n",
                encoding="utf-8",
            )
            adapter.chmod(0o755)
            groups = (
                ("femp", "java"),
                ("scb", "c"),
                ("scb", "cs"),
                ("scb", "java"),
                ("scb", "py"),
            )
            for dataset, language in groups:
                prompt = repo / (
                    f"experiment/output/prompts/method_naming/{dataset}/"
                    f"{language}/mask/prompts.jsonl"
                )
                prompt.parent.mkdir(parents=True)
                prompt.write_text("{}\n", encoding="utf-8")
                work = (
                    adapter.parent
                    / ".batch"
                    / f"method-naming-{dataset}-{language}-mask"
                )
                work.mkdir(parents=True)
                required = (
                    "input.jsonl", "manifest.jsonl", "prepared.json", "batch.json"
                )
                for name in required:
                    work.joinpath(name).write_text("{}\n", encoding="utf-8")
            calls = repo / "merge-calls.txt"
            result = subprocess.run(
                ["bash", str(copied_script), "merge"],
                cwd=repo,
                text=True,
                capture_output=True,
                check=False,
                env={
                    **os.environ,
                    "MERGE_CALLS": str(calls),
                    "OPENAI_MODEL": "gpt-protocol-model",
                },
            )
            called_groups = calls.read_text(encoding="utf-8").splitlines()

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            called_groups,
            [
                "method-naming-femp-java-mask:gpt-protocol-model",
                "method-naming-scb-c-mask:gpt-protocol-model",
                "method-naming-scb-cs-mask:gpt-protocol-model",
                "method-naming-scb-java-mask:gpt-protocol-model",
                "method-naming-scb-py-mask:gpt-protocol-model",
            ],
        )
        self.assertIn("merge failed for: scb/cs", result.stderr)


if __name__ == "__main__":
    unittest.main()
