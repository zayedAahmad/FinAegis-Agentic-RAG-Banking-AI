from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class RetrievedClause:
    title: str
    text: str
    source: str
    score: float


class PolicyRetriever:
    def __init__(self, policy_text: str, source: str):
        self.source = source
        self.chunks = self._chunk(policy_text)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedClause]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix)[0]
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            RetrievedClause(
                title=f"Policy clause {index + 1}",
                text=self.chunks[index],
                source=self.source,
                score=float(score),
            )
            for index, score in ranked
            if score > 0
        ]

    def retrieve_many(self, queries: list[str], top_k: int = 2) -> list[RetrievedClause]:
        seen = set()
        results = []
        for query in queries:
            for clause in self.retrieve(query, top_k=top_k):
                key = clause.text[:120]
                if key not in seen:
                    seen.add(key)
                    results.append(clause)
        return sorted(results, key=lambda item: item.score, reverse=True)

    def _chunk(self, text: str) -> list[str]:
        raw_parts = [part.strip() for part in text.replace("\r\n", "\n").split("\n\n")]
        chunks = [part for part in raw_parts if len(part) > 30]
        return chunks or [text[:1000]]
