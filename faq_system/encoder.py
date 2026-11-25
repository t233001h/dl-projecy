from hashlib import file_digest
from pathlib import Path

import numpy as np

from .data import digest


class Encoder:
    def __init__(self, model, revision, max_length, device="cpu", local_only=False):
        local = Path(model).expanduser()
        looks_local = local.is_absolute() or str(model).startswith((".", "outputs/", "outputs\\"))
        if (local_only or looks_local) and not local.is_dir():
            raise FileNotFoundError(
                f"本地模型目录不存在：{local.resolve()}。"
                "请检查当前目录、解压位置和容器挂载路径。"
            )
        is_local = local.is_dir()
        if is_local:
            required = ("config.json", "modules.json", "tokenizer_config.json")
            missing = [name for name in required if not (local / name).is_file()]
            if not any((local / name).is_file() for name in
                       ("model.safetensors", "model.safetensors.index.json")):
                missing.append("model.safetensors 或其分片索引")
            if missing:
                raise FileNotFoundError(
                    f"本地模型文件不完整：{local.resolve()}，缺少 {', '.join(missing)}"
                )
            model = str(local.resolve())
            hashes = {}
            for path in sorted(local.rglob("*")):
                if path.is_file() and not any(part.startswith('.') for part in path.relative_to(local).parts):
                    with path.open("rb") as file:
                        hashes[path.relative_to(local).as_posix()] = file_digest(file, "sha256").hexdigest()
            self.identity = digest([hashes, max_length])
            revision = None
        else:
            self.identity = digest([model, revision, max_length])
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            model, revision=revision, device=device, local_files_only=is_local,
            model_kwargs={"use_safetensors": True},
        )
        self.model.max_seq_length = max_length
        if self.model.get_sentence_embedding_dimension() != 512:
            raise ValueError("该项目使用 512 维 BGE 模型")

    def encode(self, texts):
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)
