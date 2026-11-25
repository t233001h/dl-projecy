import re
import unicodedata

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .retrieval import rank


def character_features(text):
    for word in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()):
        yield from word
        yield from (word[i:i + 2] for i in range(len(word) - 1))


class LexicalRetriever:
    def __init__(self, faqs, method):
        self.faqs = faqs
        self.method = method
        questions = [faq.question for faq in faqs]
        if method == "tfidf":
            self.vectorizer = TfidfVectorizer(analyzer=character_features)
            self.corpus = self.vectorizer.fit_transform(questions)
        elif method == "bm25":
            self.corpus = BM25Okapi([list(character_features(q)) for q in questions],
                                    k1=1.5, b=0.75)
        else:
            raise ValueError(f"未知词法基线：{method}")

    def search(self, query, top_k=3):
        if not query.strip():
            return []
        if self.method == "tfidf":
            scores = (self.corpus @ self.vectorizer.transform([query]).T).toarray().ravel()
        else:
            scores = self.corpus.get_scores(list(character_features(query)))
        return rank(self.faqs, scores, top_k)
