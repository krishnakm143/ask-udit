"""Hybrid retrieval: Okapi BM25 + TF-IDF cosine, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .knowledge import Chunk

STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these", "those", "he", "him", "his", "she", "her", "they", "them", "their", "you", "your", "i", "me", "my", "we", "our", "us", "what", "which", "who", "whom", "how", "when", "where", "why", "does", "do", "did", "has", "have", "had", "can", "could", "would", "should", "will", "shall", "may", "might", "about", "tell", "show", "give", "me", "please", "any", "some", "more", "most", "much", "udit", "mishra", "built", "build", "building", "made", "make", "done", "used", "use", "using", "there", "here", "also", "just", "than", "then", "so", "if", "into", "over", "such", "very", "not", "no", "yes", "all", "know"]
)

# Query-side expansion so offline retrieval understands common recruiter vocabulary.
SYNONYMS: dict[str, list[str]] = {
    "rag": ["retrieval", "augmented", "vector"],
    "retrieval": ["rag"],
    "llm": ["langchain", "langgraph", "model"],
    "agent": ["agentic", "langgraph", "multi-agent"],
    "agents": ["agentic", "langgraph", "multi-agent"],
    "voice": ["stt", "tts", "speech"],
    "speech": ["voice", "stt", "tts"],
    "ml": ["machine", "learning", "scikit-learn"],
    "job": ["experience", "role"],
    "jobs": ["experience", "role"],
    "work": ["experience"],
    "worked": ["experience"],
    "employer": ["experience"],
    "company": ["experience"],
    "degree": ["education", "bca", "mca"],
    "study": ["education"],
    "studied": ["education"],
    "college": ["education", "university"],
    "university": ["education"],
    "certification": ["certifications"],
    "certified": ["certifications"],
    "vector": ["qdrant", "faiss", "pgvector"],
    "database": ["postgresql", "redis", "neo4j"],
    "databases": ["postgresql", "redis", "neo4j"],
    "deploy": ["docker", "deployment"],
    "deployment": ["docker"],
    "devops": ["docker", "ci/cd"],
    "frontend": ["react", "next.js"],
    "memory": ["loopmind"],
    "observability": ["langsmith", "tracing"],
    "guardrails": ["guardrail", "safety"],
    "opensource": ["open-source", "pypi"],
    "github": ["open-source"],
}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9][a-z0-9+#./-]*[a-z0-9+#]|[a-z0-9]", text.lower())
    out = []
    for t in toks:
        t = t.strip("./-")
        if not t or t in STOPWORDS:
            continue
        out.append(_stem(t))
        if any(ch in t for ch in "/-"):
            out.extend(_stem(p) for p in re.split(r"[/-]", t) if p and p not in STOPWORDS and len(p) > 1)
    return out


def _stem(t: str) -> str:
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss") and not any(c in t for c in "./"):
        return t[:-1]
    return t


def expand_query(tokens: list[str]) -> list[str]:
    out = list(tokens)
    for t in tokens:
        out.extend(tokenize(" ".join(SYNONYMS.get(t, []))))
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = float(self.lens.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, tf in enumerate(self.docs):
            s = 0.0
            for q in query:
                if q not in tf:
                    continue
                f = tf[q]
                s += self.idf.get(q, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1)))
            out[i] = s
        return out


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    bm25: float
    cosine: float

    def as_dict(self) -> dict:
        return {
            "id": self.chunk.id,
            "title": self.chunk.title,
            "text": self.chunk.text,
            "kind": self.chunk.kind,
            "url": self.chunk.url,
            "score": round(self.score, 5),
            "bm25": round(self.bm25, 3),
            "cosine": round(self.cosine, 3),
        }


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        corpus = [f"{c.title}\n{c.text}" for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in corpus])
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 5, min_cosine: float = 0.0) -> list[Hit]:
        if not self.chunks:
            return []
        q_tokens = expand_query(tokenize(query))
        if not q_tokens:
            return []
        bm = self.bm25.scores(q_tokens)
        qv = self.vectorizer.transform([" ".join(q_tokens)])
        cos = (self.matrix @ qv.T).toarray().ravel()
        fused = np.zeros(len(self.chunks))
        for scores in (bm, cos):
            order = np.argsort(-scores, kind="stable")
            for rank, idx in enumerate(order):
                if scores[idx] <= 0:
                    break
                fused[idx] += 1.0 / (self.rrf_k + rank + 1)
        order = np.argsort(-fused, kind="stable")
        hits = []
        for idx in order[:k]:
            if fused[idx] <= 0 or cos[idx] < min_cosine:
                continue
            hits.append(Hit(self.chunks[idx], float(fused[idx]), float(bm[idx]), float(cos[idx])))
        return hits

    @staticmethod
    def confidence(hits: list[Hit]) -> float:
        """Max cosine similarity of the hits: a cheap 'do we actually know about this' signal."""
        return max((h.cosine for h in hits), default=0.0)
