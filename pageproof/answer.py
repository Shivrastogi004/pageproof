"""Question in, checked answer out, as a stream of events the interface can show live."""
import re
import time
from collections.abc import Iterator

from . import config as C
from .models import reranker, writer
from .search import Hit, index
from .text import sentences
from .trace import trace
from .verify import Verifier

SYSTEM = (
    "You answer questions using only the facts you are given. Write two or three short sentences in plain English. "
    "Stay close to the wording of the facts. Never add anything that is not in them. Do not use lists."
)


def rank_sentences(question: str, hits: list[Hit]) -> list[tuple[int, str]]:
    """Every sentence in the retrieved passages, best match for the question first."""
    pool = [(h, s) for h, hit in enumerate(hits) for s in sentences(hit.text) if 6 <= len(s.split()) <= 70]
    if not pool:
        return [(0, hits[0].text[:400])]
    score = reranker().score(question, [s for _, s in pool])
    return [pool[i] for i in sorted(range(len(pool)), key=lambda i: -score[i])]


def prompt(question: str, best: list[tuple[int, str]]) -> str:
    """A small model does better with six relevant sentences than with three full passages, and starts sooner."""
    return "Facts:\n" + "\n".join(f"- {s}" for _, s in best[: C.FACTS]) + f"\n\nUsing only these facts, answer: {question}"


def answer(question: str, write: bool = True) -> Iterator[dict]:
    t0, ms = time.perf_counter(), {}

    def lap(name: str) -> None:
        ms[name] = round((time.perf_counter() - t0) * 1000 - sum(ms.values()))

    with trace(question) as tr:
        hits = index().search(question)
        lap("search")
        tr.step("search", question, [{"doc": h.doc, "page": h.page, "score": h.score} for h in hits])
        top = max((h.score for h in hits), default=-99.0)
        if top < C.MIN_RELEVANCE:
            yield {"type": "refused", "text": "These documents don't answer that, so I won't guess.", "best": top, "ms": ms}
            tr.score("answered", 0)
            return
        yield {"type": "sources", "hits": [vars(h) for h in hits], "ms": dict(ms)}
        best = rank_sentences(question, hits)
        lap("pick_sentences")
        # word for word, on screen before the small model has read its first token
        yield {"type": "quotes", "quotes": [{"source": h, "quote": s} for h, s in best[:2]], "facts": [s for _, s in best[: C.FACTS]], "ms": dict(ms)}

        llm, kept, dropped = writer() if write else None, 0, 0
        if llm:
            check, buf, draft, said = Verifier(hits), "", "", set()

            def judge(s: str) -> dict | None:
                nonlocal kept, dropped
                s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*|\*\*", "", s).strip()
                if len(s.split()) < 4 or s.endswith("?") or s.lower() in said:  # small models often repeat the question first
                    return None
                said.add(s.lower())
                c = check.check(s)
                kept, dropped = kept + c.ok, dropped + (not c.ok)
                return {"type": "sentence", **vars(c)}

            for piece in llm.stream(SYSTEM, prompt(question, best)):
                draft, buf = draft + piece, buf + piece
                yield {"type": "draft", "text": piece}
                done = [x for part in buf.split("\n") for x in sentences(part)]
                if len(done) > 1:  # every sentence but the last is finished
                    for s in done[:-1]:
                        if e := judge(s):
                            yield e
                    buf = done[-1] + (" " if buf[-1:].isspace() else "")
            if re.search(r"[.!?][\"”)]?\s*$", buf) and (e := judge(buf)):  # a sentence cut off by the length limit is not checked, it is left out
                yield e
            lap("write_and_check")
            tr.step("write", prompt(question, best), draft)
        tr.score("answered", 1)
        if kept + dropped:
            tr.score("sentences_supported", round(kept / (kept + dropped), 3))
        yield {"type": "done", "mode": "written" if kept else "quoted", "writer": bool(llm), "kept": kept, "dropped": dropped, "ms": ms}
