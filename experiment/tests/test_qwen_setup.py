from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
QWEN_SETUP = (
    REPOSITORY_ROOT / "experiment/src/inference/adapters/oss/qwen3_6/setup.sh"
)


class QwenSetupTest(unittest.TestCase):
    def test_install_libs_installs_the_declared_torch_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            adapter_dir = Path(temporary) / "qwen3_6"
            bin_dir = adapter_dir / ".venv/bin"
            bin_dir.mkdir(parents=True)
            shutil.copy2(QWEN_SETUP, adapter_dir / "setup.sh")
            (adapter_dir / "requirements.txt").write_text(
                "accelerate==1.13.0\ntransformers==5.8.1\n",
                encoding="utf-8",
            )
            (bin_dir / "activate").write_text(
                'export PATH="$(dirname "${BASH_SOURCE[0]}"):$PATH"\n',
                encoding="utf-8",
            )
            pip_log = adapter_dir / "pip.log"
            fake_pip = bin_dir / "pip"
            fake_pip.write_text(
                '#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >> "$FAKE_PIP_LOG"\n',
                encoding="utf-8",
            )
            fake_pip.chmod(0o755)
            env = os.environ.copy()
            env["FAKE_PIP_LOG"] = str(pip_log)

            completed = subprocess.run(
                [str(adapter_dir / "setup.sh"), "--install-libs"],
                cwd=adapter_dir,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(
                pip_log.read_text(encoding="utf-8").splitlines(),
                [
                    "install torch==2.11.0+cu126 torchvision==0.26.0+cu126 "
                    "torchaudio==2.11.0+cu126 --index-url "
                    "https://download.pytorch.org/whl/cu126",
                    "install -r requirements.txt",
                ],
            )


if __name__ == "__main__":
    unittest.main()
