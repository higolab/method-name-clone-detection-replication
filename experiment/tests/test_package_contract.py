from __future__ import annotations

import unittest


class PackageContractTest(unittest.TestCase):
    def test_public_data_models_exclude_removed_inference_record(self) -> None:
        import lib.data as data
        from lib.data import models

        self.assertFalse(hasattr(data, "InferenceRecord"))
        self.assertFalse(hasattr(models, "InferenceRecord"))
        self.assertTrue(hasattr(data, "PromptRecord"))
        self.assertEqual(data.PromptRecord.SCHEMA_VERSION, "1.0")


if __name__ == "__main__":
    unittest.main()
