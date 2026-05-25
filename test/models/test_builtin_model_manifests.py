"""Focused tests for built-in model manifest registration."""

from __future__ import annotations

import unittest


class TestBuiltinModelManifests(unittest.TestCase):
    def test_smolvlm_500m_base_chat_manifest(self):
        from lmms_eval.models import MODEL_REGISTRY_V2

        manifest = MODEL_REGISTRY_V2.get_manifest("smolvlm_500m_base")
        self.assertEqual(manifest.model_id, "smolvlm_500m_base")
        self.assertIsNone(manifest.simple_class_path)
        self.assertEqual(
            manifest.chat_class_path,
            "lmms_eval.models.chat.smolvlm_500m_base.SmolVLM500MBase",
        )


if __name__ == "__main__":
    unittest.main()
