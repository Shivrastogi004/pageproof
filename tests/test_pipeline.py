"""These run the real search and judge models. The writer is replaced, so the suite needs no large download."""
import pytest
from fastapi.testclient import TestClient

from pageproof import answer as A
from pageproof import api
from pageproof.lexical import BM25
from pageproof.search import index
from pageproof.verify import Verifier


class FakeWriter:
    """Writes one true sentence and one invented one."""

    def __init__(self, text):
        self.text = text

    def stream(self, system, user):
        for w in self.text.split(" "):
            yield w + " "


def events(monkeypatch, question, text=None):
    monkeypatch.setattr(A, "writer", lambda: FakeWriter(text) if text else None)
    return list(A.answer(question))


def test_bm25_prefers_the_rare_word():
    assert BM25.build(["the cat sat", "the dog sat", "a zebra ran"]).search("zebra", 2) == [2]


def test_hybrid_search_finds_the_right_document():
    assert "ai-rmf" in {h.doc for h in index().search("Is the AI RMF voluntary?")}


def test_unanswerable_question_is_refused(monkeypatch):
    assert [e["type"] for e in events(monkeypatch, "How do I bake sourdough bread?")] == ["refused"]


def test_quotes_are_copied_exactly(monkeypatch):
    es = events(monkeypatch, "What is confabulation in generative AI?")
    hits = next(e for e in es if e["type"] == "sources")["hits"]
    quotes = next(e for e in es if e["type"] == "quotes")["quotes"]
    assert quotes and all(q["quote"] in hits[q["source"]]["text"] for q in quotes)
    assert es[-1]["mode"] == "quoted"


def test_invented_sentence_is_removed(monkeypatch):
    es = events(
        monkeypatch,
        "What is confabulation in generative AI?",
        "Confabulation is when generative AI systems confidently present erroneous or false content. It is caused by malware on 97 percent of laptops.",
    )
    got = {e["sentence"][:16]: e["ok"] for e in es if e["type"] == "sentence"}
    assert got == {"Confabulation is": True, "It is caused by ": False}
    assert (es[-1]["kept"], es[-1]["dropped"]) == (1, 1)


@pytest.mark.parametrize("claim", ["The AI Risk Management Framework is mandatory for all companies.", "The AI RMF core has six functions."])
def test_opposite_and_wrong_number_are_caught(claim):
    assert not Verifier(index().search(claim)).check(claim).ok


def test_api_streams_caches_and_limits(monkeypatch):
    monkeypatch.setattr(A, "writer", lambda: None)
    monkeypatch.setattr(api, "PER_MINUTE", 3)
    c = TestClient(api.app)
    first, again = c.get("/api/ask", params={"q": "What is risk tolerance?"}), c.get("/api/ask", params={"q": "what is risk tolerance"})
    assert first.headers["content-type"].startswith("text/event-stream") and '"cached"' not in first.text and '"cached": true' in again.text
    assert c.get("/api/ask", params={"q": "hi"}).status_code == 422
    assert [c.get("/api/ask", params={"q": "What is risk tolerance?"}).status_code for _ in range(2)] == [200, 429]
    assert c.get("/app.js").headers["content-type"].startswith("text/javascript")
