"""Measures the parts separately, so a change can be judged. Usage: python -m evals.run [-v] [--save]

Gold passages come from a phrase the right passage must contain, checked against the document text.
They never come from this project's own search, so the search cannot mark its own homework.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from pageproof import config as C
from pageproof.models import reranker
from pageproof.search import index
from pageproof.verify import Verifier

HERE = Path(__file__).parent


def load() -> tuple[list[dict], list[dict]]:
    qs = [json.loads(x) for x in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x]
    for q in qs:
        if q["doc"]:
            rx = re.compile(q["gold"], re.I | re.S)
            q["ids"] = {i for i, c in enumerate(index().chunks) if c["doc"] == q["doc"] and rx.search(c["text"])}
            assert q["ids"], f"no passage contains the gold phrase: {q['q']}"
    return [q for q in qs if q["doc"]], [q for q in qs if not q["doc"]]


def retrieval(qs: list[dict]) -> dict:
    ix, out = index(), {}

    def hybrid(q):
        return list(ix.hybrid(q, C.CANDIDATES))

    def reranked(q, n, weight):
        """Tried and rejected: the reranker as the only judge, or as a weighted vote next to the hybrid order."""
        ids = hybrid(q)[:n]
        rank = {i: r for r, (i, _) in enumerate(sorted(zip(ids, reranker().score(q, [ix.chunks[i]["text"] for i in ids])), key=lambda t: -t[1]))}
        return sorted(ids, key=lambda i: -((weight is not None) / (5 + ids.index(i) + 1) + (weight or 1) / (5 + rank[i] + 1)))

    ways = {
        "keywords only": lambda q: ix.bm25.search(q, 20),
        "meaning only": lambda q: ix.dense(q, 20),
        "hybrid (used)": hybrid,
        "hybrid, reranker votes": lambda q: reranked(q, 8, 1.5),
        "hybrid, reranker decides": lambda q: reranked(q, 16, None),
    }
    for name, f in ways.items():
        ranks, t = [], time.perf_counter()
        for q in qs:
            got = f(q["q"])
            ranks.append(next((r for r, i in enumerate(got, 1) if i in q["ids"]), None))
        out[name] = {
            "hit@1": round(float(np.mean([r == 1 for r in ranks])), 3),
            "hit@3": round(float(np.mean([bool(r and r <= 3) for r in ranks])), 3),
            "hit@4": round(float(np.mean([bool(r and r <= 4) for r in ranks])), 3),
            "mrr": round(float(np.mean([1 / r if r else 0 for r in ranks])), 3),
            "ms": round((time.perf_counter() - t) / len(qs) * 1000),
            "missed": [q["q"] for q, r in zip(qs, ranks) if not r or r > 3],
        }
    return out


def checking() -> dict:
    """True and false claims about the documents. The checker should keep the first and drop the second."""
    claims = [json.loads(x) for x in (HERE / "claims.jsonl").read_text(encoding="utf-8").splitlines() if x]
    got = [(c, Verifier(index().search(c["claim"])).check(c["claim"])) for c in claims]
    return {
        "true claims kept": f"{sum(k.ok for c, k in got if c['true'])}/{sum(c['true'] for c in claims)}",
        "false claims caught": f"{sum(not k.ok for c, k in got if not c['true'])}/{sum(not c['true'] for c in claims)}",
        "wrong": [c["claim"] for c, k in got if c["true"] != k.ok],
    }


def refusal(good: list[dict], bad: list[dict]) -> dict:
    top = lambda qs: [max(h.score for h in index().search(q["q"])) for q in qs]  # noqa: E731
    g, b = top(good), top(bad)
    return {"answers what it should": f"{sum(s >= C.MIN_RELEVANCE for s in g)}/{len(g)}", "refuses what it should": f"{sum(s < C.MIN_RELEVANCE for s in b)}/{len(b)}", "lowest good score": min(g), "highest bad score": max(b)}


if __name__ == "__main__":
    good, bad = load()
    index().search("warm up")
    res = {"questions": len(good), "unanswerable": len(bad), "passages": len(index().chunks), "retrieval": retrieval(good), "refusal": refusal(good, bad), "checking": checking()}
    for k, v in res["retrieval"].items():
        print(f"{k:24} hit@1 {v['hit@1']:.0%}  hit@3 {v['hit@3']:.0%}  hit@4 {v['hit@4']:.0%}  mrr {v['mrr']:.2f}  {v['ms']} ms")
        if "-v" in sys.argv:
            print("   missed:", v["missed"])
    print(res["refusal"])
    print(res["checking"])
    if "--save" in sys.argv:
        (HERE / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
