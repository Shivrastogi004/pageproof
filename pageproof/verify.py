"""The proof step. A sentence survives only if a real sentence in the sources proves it.

A small model reads well and invents freely, so its own citations cannot be trusted. Here the citation is found
after the fact. For each written sentence:

  1. find the closest sentences in the retrieved passages
  2. ask a natural language inference model whether any of them proves it
  3. check that every number it states is in that source sentence

Word or embedding similarity is not enough for step 2: "the framework is mandatory" and "the framework is voluntary"
look almost identical. On the false claims in evals/claims.jsonl, similarity caught 3 of 12 and this approach catches 11.
"""
from dataclasses import dataclass

import numpy as np

from . import config as C
from .models import embedder, judge
from .search import Hit
from .text import numbers, sentences, tokens

CONTRADICTS, PROVES = 0, 1


@dataclass
class Check:
    sentence: str
    ok: bool
    source: int  # position in the list of hits
    quote: str
    proof: float
    reason: str = ""


class Verifier:
    def __init__(self, hits: list[Hit]):
        self.spans: list[tuple[int, str]] = []  # single sentences, and pairs, because one written sentence often merges two
        for h, hit in enumerate(hits):
            s = [x for x in sentences(hit.text) if len(x.split()) >= 4]
            self.spans += [(h, x) for x in s] + [(h, f"{a} {b}") for a, b in zip(s, s[1:])]
        self.vec = embedder().encode([t for _, t in self.spans]) if self.spans else np.zeros((0, 384))

    def check(self, sentence: str) -> Check:
        if not self.spans or len(set(tokens(sentence))) < 2 or sentence.endswith("?"):
            return Check(sentence, False, -1, "", 0.0, "says nothing that can be checked")
        near = np.argsort(-(self.vec @ embedder().encode([sentence])[0]))[: C.SPANS]
        p = judge().judge([(self.spans[i][1], sentence) for i in near])
        best = int(p[:, PROVES].argmax())
        h, quote = self.spans[near[best]]
        proof, against = float(p[best, PROVES]), float(p[:, CONTRADICTS].max())
        missing = sorted(numbers(sentence) - numbers(quote))
        if proof < C.MIN_PROOF:
            reason = "the source says otherwise" if against > 0.9 else "no source sentence proves this"
        else:
            reason = f"the number {', '.join(missing)} is not in the source" if missing else ""
        return Check(sentence, not reason, h, quote, round(proof, 2), reason)
