"""Hybrid search: meaning and keywords separately, merged by rank."""
import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import config as C
from .lexical import BM25
from .models import embedder, reranker


@dataclass
class Hit:
    id: int
    doc: str
    page: int
    section: str
    text: str
    boxes: list
    ends: list
    size: list
    score: float = 0.0
    found_by: list[str] = field(default_factory=list)


class Index:
    def __init__(self):
        d = json.loads((C.DATA / "chunks.json").read_text(encoding="utf-8"))
        self.docs, self.chunks = d["docs"], d["chunks"]
        self.vectors = np.load(C.DATA / "vectors.npy").astype(np.float32)
        self.bm25 = BM25.load(C.DATA / "bm25.json")

    def dense(self, question: str, k: int) -> list[int]:
        # exact search: under a thousand vectors this takes well under a millisecond, so an ANN index would only add error
        return [int(i) for i in np.argsort(-(self.vectors @ embedder().encode([question], query=True)[0]))[:k]]

    def hybrid(self, question: str, k: int) -> dict[int, tuple[float, list[str]]]:
        """Reciprocal rank fusion. Ranks are comparable between the two searches; raw scores are not."""
        fused: dict[int, tuple[float, list[str]]] = {}
        for name, ids in (("meaning", self.dense(question, k)), ("keywords", self.bm25.search(question, k))):
            for rank, i in enumerate(ids):
                s, by = fused.get(i, (0.0, []))
                fused[i] = (s + 1 / (C.RRF_K + rank + 1), [*by, name])
        return dict(sorted(fused.items(), key=lambda kv: -kv[1][0]))

    def search(self, question: str, k: int = C.TOP_K) -> list[Hit]:
        """Hybrid order. The reranker only supplies the score used to refuse questions the documents can't answer:
        letting it choose the order, alone or as a vote, made results worse in our tests (see evals)."""
        fused = self.hybrid(question, C.CANDIDATES)
        ids = list(fused)[:k]
        scores = reranker().score(question, [self.chunks[i]["text"] for i in ids]) if ids else []
        return [self.hit(i, float(s), fused[i][1]) for i, s in zip(ids, scores)]

    def hit(self, i: int, score: float = 0.0, found_by: list[str] | None = None) -> Hit:
        return Hit(id=i, score=round(score, 2), found_by=found_by or [], **self.chunks[i])


@lru_cache(1)
def index() -> Index:
    return Index()
