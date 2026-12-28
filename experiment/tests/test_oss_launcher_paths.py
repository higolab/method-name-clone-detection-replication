from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ADAPTER_SOURCE_ROOT = REPOSITORY_ROOT / "experiment/src/inference/adapters/oss"


class OssLauncherPathsTest(unittest.TestCase):
    def test_adapters_expose_only_setup_and_run_shell_entrypoints(self) -> None:
        for adapter_dir in (
            ADAPTER_SOURCE_ROOT / name for name in ("gemma4", "qwen3_6")
        ):
            with self.subTest(adapter=adapter_dir.name):
                self.assertEqual(
                    {path.name for path in adapter_dir.glob("*.sh")},
                    {"setup.sh", "run.sh"},
                )
                for name in ("setup.sh", "run.sh"):
                    self.assertTrue(
                        os.access(adapter_dir / name, os.X_OK),
                        f"entrypoint is not executable: {adapter_dir / name}",
                    )

        closed_adapter = (
            REPOSITORY_ROOT / "experiment/src/inference/adapters/closed/gpt-5_6_sol"
        )
        self.assertEqual(
            {path.name for path in closed_adapter.glob("*.sh")},
            {"setup.sh", "run.sh", "run_pipeline.sh"},
        )

    def test_launchers_write_canonical_central_model_destinations(self) -> None:
        cases = (
            (
                "clone_detection/scb/java/mask",
                "clone_detection",
                "mask",
                "scb/java/mask/type4_clone_definition_prompt.jsonl",
            ),
            (
                "method_naming/femp/java/mask",
                "method_naming",
                "mask",
                "method_naming/femp/java/mask/good_name.jsonl",
            ),
        )
        for adapter in ("gemma4", "qwen3_6"):
            for prompt_relative, task, condition, output_relative in cases:
                with self.subTest(adapter=adapter, task=task):
                    self._assert_launcher_call(
                        adapter,
                        prompt_relative,
                        task,
                        condition,
                        output_relative,
                    )

    def test_additional_prompts_write_only_to_separate_additional_root(self) -> None:
        for adapter in ("gemma4", "qwen3_6"):
            with self.subTest(adapter=adapter):
                self._assert_launcher_call(
                    adapter,
                    "additional/name_only/scb/py",
                    "clone_detection",
                    "name_only",
                    "name_only/scb/py/type4_clone_definition_prompt.jsonl",
                    additional_output=True,
                )

    def test_launchers_accept_a_direct_prompts_jsonl_file(self) -> None:
        for adapter in ("gemma4", "qwen3_6"):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                adapter_dir = root / f"experiment/src/inference/adapters/oss/{adapter}"
                prompt_file = (
                    root
                    / "experiment/output/prompts/clone_detection/scb/java/mask/prompts.jsonl"
                )
                adapter_dir.mkdir(parents=True)
                prompt_file.parent.mkdir(parents=True)
                prompt_file.write_text(json.dumps({"id": "fixture"}) + "\n", encoding="utf-8")
                self._install_launcher(adapter, adapter_dir)

                completed = subprocess.run(
                    [str(adapter_dir / "run.sh"), str(prompt_file)],
                    cwd=root,
                    env=self._launcher_env(root),
                    text=True,
                    capture_output=True,
                    check=False,
                )

                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(
                    self._runner_arguments(adapter_dir),
                    self._expected_arguments(
                        root,
                        adapter,
                        prompt_file,
                        "clone_detection",
                        "mask",
                        "scb/java/mask/type4_clone_definition_prompt.jsonl",
                    ),
                )

    def test_run_without_target_fails_before_inference(self) -> None:
        for adapter in ("gemma4", "qwen3_6"):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                adapter_dir = root / f"experiment/src/inference/adapters/oss/{adapter}"
                prompt_file = (
                    root
                    / "experiment/output/prompts/clone_detection/scb/java/mask/prompts.jsonl"
                )
                adapter_dir.mkdir(parents=True)
                prompt_file.parent.mkdir(parents=True)
                prompt_file.write_text(json.dumps({"id": "fixture"}) + "\n")
                self._install_launcher(adapter, adapter_dir)

                completed = subprocess.run(
                    [str(adapter_dir / "run.sh")],
                    cwd=root,
                    env=self._launcher_env(root),
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 1)
                self.assertIn("Usage:", completed.stderr)
                self.assertFalse((adapter_dir / "args.log").exists())

    def test_force_runs_without_resume_arguments(self) -> None:
        for adapter in ("gemma4", "qwen3_6"):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                adapter_dir = root / f"experiment/src/inference/adapters/oss/{adapter}"
                prompt_relative = "clone_detection/scb/java/mask"
                prompt_file = (
                    root / "experiment/output/prompts" / prompt_relative / "prompts.jsonl"
                )
                adapter_dir.mkdir(parents=True)
                prompt_file.parent.mkdir(parents=True)
                prompt_file.write_text("{}\n", encoding="utf-8")
                self._install_launcher(adapter, adapter_dir)

                completed = subprocess.run(
                    [str(adapter_dir / "run.sh"), "--force", prompt_relative],
                    cwd=root,
                    env=self._launcher_env(root),
                    text=True,
                    capture_output=True,
                    check=False,
                )

                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(
                    self._runner_arguments(adapter_dir),
                    self._expected_arguments(
                        root,
                        adapter,
                        prompt_file,
                        "clone_detection",
                        "mask",
                        "scb/java/mask/type4_clone_definition_prompt.jsonl",
                    )[:-4],
                )

    def test_prompt_list_preserves_declared_order_and_ignores_comments(self) -> None:
        for adapter in ("gemma4", "qwen3_6"):
            with self.subTest(adapter=adapter), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                adapter_dir = root / f"experiment/src/inference/adapters/oss/{adapter}"
                prompt_root = root / "experiment/output/prompts"
                first_relative = "method_naming/femp/java/mask/prompts.jsonl"
                second_relative = "clone_detection/scb/java/original/prompts.jsonl"
                first = prompt_root / first_relative
                second = prompt_root / second_relative
                adapter_dir.mkdir(parents=True)
                first.parent.mkdir(parents=True)
                second.parent.mkdir(parents=True)
                first.write_text("{}\n", encoding="utf-8")
                second.write_text("{}\n", encoding="utf-8")
                prompt_list = prompt_root / "selected.txt"
                prompt_list.write_text(
                    f"# selected experiment order\n{first_relative}\n\n{second_relative}\n",
                    encoding="utf-8",
                )
                self._install_launcher(adapter, adapter_dir)

                completed = subprocess.run(
                    [str(adapter_dir / "run.sh"), str(prompt_list)],
                    cwd=root,
                    env=self._launcher_env(root),
                    text=True,
                    capture_output=True,
                    check=False,
                )

                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(
                    self._runner_calls(adapter_dir),
                    [
                        self._expected_arguments(
                            root,
                            adapter,
                            first,
                            "method_naming",
                            "mask",
                            "method_naming/femp/java/mask/good_name.jsonl",
                        ),
                        self._expected_arguments(
                            root,
                            adapter,
                            second,
                            "clone_detection",
                            "original",
                            "scb/java/original/type4_clone_definition_prompt.jsonl",
                        ),
                    ],
                )

    def test_qwen_rejects_a_second_concurrent_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter_dir = root / "experiment/src/inference/adapters/oss/qwen3_6"
            prompt_relative = "method_naming/femp/java/mask"
            prompt_file = (
                root / "experiment/output/prompts" / prompt_relative / "prompts.jsonl"
            )
            adapter_dir.mkdir(parents=True)
            prompt_file.parent.mkdir(parents=True)
            prompt_file.write_text("{}\n", encoding="utf-8")
            self._install_launcher("qwen3_6", adapter_dir)
            env = self._launcher_env(root, exclusive=True)
            env["FAKE_PYTHON_SLEEP"] = "1"

            first = subprocess.Popen(
                [str(adapter_dir / "run.sh"), prompt_relative],
                cwd=root,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            lock_state = Path(env["FAKE_FLOCK_STATE"])
            deadline = time.monotonic() + 2
            while not lock_state.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(lock_state.exists(), "first run did not acquire the lock")

            second = subprocess.run(
                [str(adapter_dir / "run.sh"), prompt_relative],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            first_stdout, first_stderr = first.communicate(timeout=3)

            self.assertEqual(first.returncode, 0, first_stderr or first_stdout)
            self.assertEqual(second.returncode, 2)
            self.assertIn("another run.sh is already running", second.stderr)
            self.assertIn("run.0-1.lock", second.stderr)

    def test_qwen_runs_on_each_declared_gpu_pair_with_a_separate_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter_dir = root / "experiment/src/inference/adapters/oss/qwen3_6"
            prompt_relative = "clone_detection/femp/java/mask"
            prompt_file = (
                root / "experiment/output/prompts" / prompt_relative / "prompts.jsonl"
            )
            adapter_dir.mkdir(parents=True)
            prompt_file.parent.mkdir(parents=True)
            prompt_file.write_text("{}\n", encoding="utf-8")
            self._install_launcher("qwen3_6", adapter_dir)
            for gpu_pair in ("0,1", "2,3"):
                env = self._launcher_env(root)
                env["QWEN_CUDA_VISIBLE_DEVICES"] = gpu_pair
                completed = subprocess.run(
                    [str(adapter_dir / "run.sh"), prompt_relative],
                    cwd=root,
                    env=env,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(
                (adapter_dir / "cuda-visible-devices.log")
                .read_text(encoding="utf-8")
                .splitlines(),
                ["0,1", "2,3"],
            )
            self.assertTrue((adapter_dir / "run.0-1.lock").is_file())
            self.assertTrue((adapter_dir / "run.2-3.lock").is_file())

    def test_qwen_rejects_an_undeclared_gpu_pair_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter_dir = root / "experiment/src/inference/adapters/oss/qwen3_6"
            prompt_relative = "clone_detection/femp/java/mask"
            prompt_file = root / "experiment/output/prompts" / prompt_relative / "prompts.jsonl"
            adapter_dir.mkdir(parents=True)
            prompt_file.parent.mkdir(parents=True)
            prompt_file.write_text("{}\n", encoding="utf-8")
            self._install_launcher("qwen3_6", adapter_dir)
            env = self._launcher_env(root)
            env["QWEN_CUDA_VISIBLE_DEVICES"] = "1,2"

            completed = subprocess.run(
                [str(adapter_dir / "run.sh"), prompt_relative],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 1)
            self.assertIn("unsupported Qwen GPU pair", completed.stderr)
            self.assertFalse((adapter_dir / "args.log").exists())

    def test_background_launcher_uses_two_qwen_workers_with_a_dynamic_file_queue(self) -> None:
        launcher = (REPOSITORY_ROOT / "run_gemma_qwen_background.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('qwen_gpu_pairs=("0,1" "2,3")', launcher)
        self.assertIn("wait -n -p completed_pid", launcher)
        self.assertIn("run_qwen_queue clone_detection", launcher)
        self.assertIn("run_qwen_queue additional", launcher)
        self.assertLess(
            launcher.index("run_qwen_queue clone_detection"),
            launcher.index("run_one gemma4 additional"),
        )
        self.assertLess(
            launcher.index("run_qwen_queue clone_detection"),
            launcher.index("run_one gemma4 clone_detection"),
        )
        self.assertLess(
            launcher.index("run_one gemma4 clone_detection"),
            launcher.index("run_qwen_queue additional"),
        )
        self.assertLess(
            launcher.index("run_qwen_queue additional"),
            launcher.index("run_one gemma4 additional"),
        )

    def test_unsupported_task_fails_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter_dir = root / "experiment/src/inference/adapters/oss/gemma4"
            prompt_relative = "unsupported/scb/java/mask"
            prompt_file = (
                root / "experiment/output/prompts" / prompt_relative / "prompts.jsonl"
            )
            adapter_dir.mkdir(parents=True)
            prompt_file.parent.mkdir(parents=True)
            prompt_file.write_text("{}\n", encoding="utf-8")
            self._install_launcher("gemma4", adapter_dir)

            completed = subprocess.run(
                [str(adapter_dir / "run.sh"), prompt_relative],
                cwd=root,
                env=self._launcher_env(root),
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 1)
            self.assertIn("unsupported prompt task", completed.stderr)
            self.assertFalse((adapter_dir / "args.log").exists())

    def test_empty_target_fails_without_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter_dir = root / "experiment/src/inference/adapters/oss/gemma4"
            prompt_root = root / "experiment/output/prompts"
            adapter_dir.mkdir(parents=True)
            prompt_root.mkdir(parents=True)
            self._install_launcher("gemma4", adapter_dir)

            completed = subprocess.run(
                [str(adapter_dir / "run.sh"), str(prompt_root)],
                cwd=root,
                env=self._launcher_env(root),
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 1)
            self.assertIn("no JSONL prompt files found", completed.stderr)
            self.assertFalse((adapter_dir / "args.log").exists())

    def _assert_launcher_call(
        self,
        adapter: str,
        prompt_relative: str,
        task: str,
        condition: str,
        output_relative: str,
        *,
        additional_output: bool = False,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter_dir = root / f"experiment/src/inference/adapters/oss/{adapter}"
            prompt_file = (
                root / "experiment/output/prompts" / prompt_relative / "prompts.jsonl"
            )
            adapter_dir.mkdir(parents=True)
            prompt_file.parent.mkdir(parents=True)
            prompt_file.write_text(json.dumps({"id": "fixture"}) + "\n", encoding="utf-8")

            self._install_launcher(adapter, adapter_dir)

            completed = subprocess.run(
                [str(adapter_dir / "run.sh"), prompt_relative],
                cwd=root,
                env=self._launcher_env(root),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(
                self._runner_arguments(adapter_dir),
                self._expected_arguments(
                    root,
                    adapter,
                    prompt_file,
                    task,
                    condition,
                    output_relative,
                    additional_output=additional_output,
                ),
            )

    def _install_launcher(self, adapter: str, adapter_dir: Path) -> None:
        source = ADAPTER_SOURCE_ROOT / adapter / "run.sh"
        self.assertTrue(source.is_file(), f"missing public launcher: {source}")
        launcher = adapter_dir / "run.sh"
        launcher.write_bytes(source.read_bytes())
        launcher.chmod(0o755)
        python = adapter_dir / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(
            "#!/usr/bin/env bash\n"
            "{ printf '%s\\n' '__CALL__'; printf '%s\\n' \"$@\"; } >> \"$(dirname \"$0\")/../../args.log\"\n"
            "printf '%s\\n' \"${CUDA_VISIBLE_DEVICES-}\" >> \"$(dirname \"$0\")/../../cuda-visible-devices.log\"\n"
            "sleep \"${FAKE_PYTHON_SLEEP:-0}\"\n",
            encoding="utf-8",
        )
        python.chmod(0o755)

    def _launcher_env(self, root: Path, *, exclusive: bool = False) -> dict[str, str]:
        test_bin = root / "test-bin"
        test_bin.mkdir(exist_ok=True)
        flock = test_bin / "flock"
        if exclusive:
            flock.write_text(
                "#!/usr/bin/env bash\nmkdir \"${FAKE_FLOCK_STATE}\" 2>/dev/null\n",
                encoding="utf-8",
            )
        else:
            flock.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        flock.chmod(0o755)
        env = {**os.environ, "PATH": f"{test_bin}{os.pathsep}{os.environ['PATH']}"}
        if exclusive:
            env["FAKE_FLOCK_STATE"] = str(root / "flock-held")
        return env

    def _runner_arguments(self, adapter_dir: Path) -> list[str]:
        calls = self._runner_calls(adapter_dir)
        self.assertEqual(len(calls), 1)
        return calls[0]

    def _runner_calls(self, adapter_dir: Path) -> list[list[str]]:
        lines = (adapter_dir / "args.log").read_text(encoding="utf-8").splitlines()
        calls: list[list[str]] = []
        for line in lines:
            if line == "__CALL__":
                calls.append([])
            else:
                calls[-1].append(line)
        return calls

    def _expected_arguments(
        self,
        root: Path,
        adapter: str,
        prompt_file: Path,
        task: str,
        condition: str,
        output: str,
        *,
        additional_output: bool = False,
    ) -> list[str]:
        output_root = (
            root / "experiment/output/additional/inference" / adapter
            if additional_output
            else root / "experiment/output/inference" / adapter
        )
        return [
            str(root / f"experiment/src/inference/adapters/oss/{adapter}/infer.py"),
            "--jsonl",
            "--input",
            str(prompt_file),
            "--output-root",
            str(output_root),
            "--output",
            output,
            "--resume-task",
            task,
            "--condition",
            condition,
        ]


if __name__ == "__main__":
    unittest.main()
