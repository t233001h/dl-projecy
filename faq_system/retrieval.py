from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import FAQ, digest


@dataclass(frozen=True)
class Match:
    faq: FAQ
    score: float


def rank(faqs, scores, top_k=None):
    order = sorted(range(len(faqs)), key=lambda i: (-scores[i], faqs[i].faq_id))
    return [Match(faqs[i], float(scores[i])) for i in order[:top_k]]


class DenseRetriever:
    def __init__(self, faqs, encoder, cache_dir=None):
        self.faqs = faqs
        self.encoder = encoder
        self.corpus_id = digest([asdict(faq) for faq in faqs])
        self.identity = digest([self.corpus_id, encoder.identity])
        self.vectors = self._index(cache_dir)

    def _index(self, cache_dir):
        if cache_dir is None:
            return self.encoder.encode([faq.question for faq in self.faqs])
        path = Path(cache_dir) / f"{self.identity}.npy"
        try:
            cached = np.load(path, allow_pickle=False)
            if (cached.shape == (len(self.faqs), 512) and cached.dtype == np.float32
                    and np.isfinite(cached).all()
                    and np.allclose(np.linalg.norm(cached, axis=1), 1, atol=1e-4)):
                return cached
        except (OSError, ValueError, EOFError):
            pass
        vectors = self.encoder.encode([faq.question for faq in self.faqs])
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as file:
            temporary = Path(file.name)
        try:
            np.save(temporary, vectors, allow_pickle=False)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return vectors

    def search(self, query, top_k=3):
        if not query.strip():
            return []
        scores = self.vectors @ self.encoder.encode([query.strip()])[0]
        return rank(self.faqs, scores, top_k)

    def answer(self, query, threshold=None, top_k=3):
        matches = self.search(query, top_k)
        if not matches:
            return "请输入问题。", matches, False
        if threshold is not None and matches[0].score < threshold:
            return "暂时无法可靠回答这个问题，请联系人工客服。", matches, False
        return matches[0].faq.answer, matches, True
