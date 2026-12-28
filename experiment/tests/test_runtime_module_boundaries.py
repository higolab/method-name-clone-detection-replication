from __future__ import annotations

import importlib
from pathlib import Path
import unittest

from inference.adapters.runtime.model_runtime import (
    make_status_printer,
    resolved_model_runtime,
    usage_value,
)

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME = EXPERIMENT_ROOT / "src/inference/adapters/runtime"
SEARCH_ROOTS = (EXPERIMENT_ROOT / "src", EXPERIMENT_ROOT / "tests")
LEGACY_HELPER_IMPORT = ".".join(("runtime", "helper"))
RUNNER_PRIVATE_REFERENCE = "".join(("RUNNER", "._"))
FORBIDDEN_REFERENCES = (LEGACY_HELPER_IMPORT, RUNNER_PRIVATE_REFERENCE)


class RuntimeModuleBoundariesTest(unittest.TestCase):
    def test_forbidden_reference_scan_covers_all_experiment_python(self) -> None:
        experiment_root = Path(__file__).resolve().parents[1]
        self.assertEqual(
            SEARCH_ROOTS,
            (experiment_root / "src", experiment_root / "tests"),
        )

    def test_model_runtime_public_functions_are_importable(self) -> None:
        self.assertTrue(callable(make_status_printer))
        self.assertTrue(callable(resolved_model_runtime))
        self.assertTrue(callable(usage_value))

    def test_runtime_modules_expose_named_responsibilities(self) -> None:
        for module in (
            "model_runtime",
            "inference_contract",
            "inference_errors",
            "inference_artifacts",
            "resume",
            "runner",
        ):
            importlib.import_module(f"inference.adapters.runtime.{module}")

    def test_helper_module_and_imports_are_removed(self) -> None:
        self.assertFalse((RUNTIME / "helper.py").exists())
        offenders = [
            (path, reference)
            for root in SEARCH_ROOTS
            for path in root.rglob("*.py")
            for reference in FORBIDDEN_REFERENCES
            if reference in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [])
