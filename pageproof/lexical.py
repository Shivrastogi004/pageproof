"""BM25 keyword search. Catches exact terms (names, codes, acronyms) that embeddings blur together."""
import json
import math
from collections import Counter, defaultdict

import numpy as np

from .text import tokens


class BM25:
    def __init__(self, postings: dict, lengths: list[int], k1: float = 1.4, b: float = 0.75):
        self.postings, self.lengths, self.k1, self.b = postings, np.asarray(lengths, dtype=np.float32), k1, b
        self.avg = float(self.lengths.mean()) if len(lengths) else 1.0

    @classmethod
    def build(cls, texts: list[str]) -> "BM25":
        postings, lengths = defaultdict(list), []
        for i, t in enumerate(texts):
            ts = tokens(t)
            lengths.append(len(ts))
            for w, n in Counter(ts).items():
                postings[w].append([i, n])
        return cls(dict(postings), lengths)

    def search(self, query: str, k: int) -> list[int]:
        n, scores = len(self.lengths), np.zeros(len(self.lengths), dtype=np.float32)
        for w in set(tokens(query)):
            hits = self.postings.get(w)
            if not hits:
                continue
            idf = math.log(1 + (n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, tf in hits:
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg))
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order if scores[i] > 0]

    def save(self, path) -> None:
        path.write_text(json.dumps({"p": self.postings, "l": [int(x) for x in self.lengths]}), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "BM25":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d["p"], d["l"])
