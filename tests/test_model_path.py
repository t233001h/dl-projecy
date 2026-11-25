import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from faq_system.encoder import Encoder


class ModelPathTests(unittest.TestCase):
    def setUp(self):
        fake = ModuleType("sentence_transformers")
        self.loader = fake.SentenceTransformer = Mock()
        self.loader.return_value.get_sentence_embedding_dimension.return_value = 512
        self.patch = patch.dict("sys.modules", {"sentence_transformers": fake})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_missing_output_path_fails_before_hub(self):
        with self.assertRaisesRegex(FileNotFoundError, "本地模型目录不存在"):
            Encoder("outputs/definitely-missing-base-model", None, 128)
        self.loader.assert_not_called()

    def test_explicit_local_path_with_repo_shape_fails_before_hub(self):
        with self.assertRaises(FileNotFoundError):
            Encoder("absent-parent/absent-model", None, 128, local_only=True)
        self.loader.assert_not_called()

    def test_incomplete_local_directory_fails_before_hub(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "文件不完整"):
                Encoder(directory, None, 128)
        self.loader.assert_not_called()

    def test_existing_model_uses_local_files_only(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("config.json", "modules.json", "tokenizer_config.json", "model.safetensors"):
                (Path(directory) / name).write_text("{}", encoding="utf-8")
            Encoder(directory, "unused-revision", 128, local_only=True)
            self.assertTrue(self.loader.call_args.kwargs["local_files_only"])
            self.assertIsNone(self.loader.call_args.kwargs["revision"])

    def test_hub_id_remains_supported(self):
        Encoder("BAAI/bge-small-zh-v1.5", "fixed-revision", 128)
        self.assertFalse(self.loader.call_args.kwargs["local_files_only"])
        self.assertEqual(self.loader.call_args.kwargs["revision"], "fixed-revision")


if __name__ == "__main__":
    unittest.main()
