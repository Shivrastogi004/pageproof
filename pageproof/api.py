"""The web service: one streaming endpoint, plus the interface."""
import json
import mimetypes
import threading
import time
from collections import OrderedDict, defaultdict, deque

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from . import config as C
from .answer import SYSTEM, answer
from .search import index

# some Windows machines register .js as text/plain, and browsers refuse to run that as a module
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("image/webp", ".webp")

app = FastAPI(title="PageProof", version=__version__)
PER_MINUTE = 20
_calls: dict[str, deque] = defaultdict(deque)
_cache: OrderedDict[str, list[dict]] = OrderedDict()
_one_writer = threading.Lock()  # the small model uses every core, so two answers at once would both crawl


def has_writer() -> bool:
    return (C.MODELS / "llm" / "model.onnx").exists()


def allow(who: str) -> None:
    now, calls = time.monotonic(), _calls[who]
    while calls and now - calls[0] > 60:
        calls.popleft()
    if len(calls) >= PER_MINUTE:
        raise HTTPException(429, "That is a lot of questions. Please wait a minute.")
    calls.append(now)


def run(question: str):
    """Repeat questions come from memory. Drafts are not kept, only what survived checking."""
    key = " ".join(question.lower().split()).rstrip("?")
    if key in _cache:
        _cache.move_to_end(key)
        yield from ({**e, "cached": True} for e in _cache[key])
        return
    kept, lock = [], _one_writer if has_writer() else None
    if lock:
        lock.acquire()
    try:
        for e in answer(question):
            if e["type"] != "draft":
                kept.append(e)
            yield e
    finally:
        if lock:
            lock.release()
    _cache[key] = kept
    if len(_cache) > 256:
        _cache.popitem(last=False)


@app.get("/api/ask")
def ask(request: Request, q: str = Query(min_length=3, max_length=300)):
    allow(request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0])

    def events():
        for e in run(q.strip()):
            yield f"data: {json.dumps(e, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/about")
def about():
    results = C.ROOT / "evals" / "results.json"
    return {
        "version": __version__,
        "writer": has_writer(),
        "system": SYSTEM,
        "docs": index().docs,
        "passages": len(index().chunks),
        "results": json.loads(results.read_text(encoding="utf-8")) if results.exists() else None,
    }


if C.WEB.exists():
    app.mount("/", StaticFiles(directory=C.WEB, html=True))
