"""Optional Langfuse tracing. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to switch it on; otherwise it does nothing."""
import logging
import os
from contextlib import contextmanager

log = logging.getLogger("pageproof")


class _Off:
    def step(self, name, given, got):
        log.debug("%s", name)

    def score(self, name, value):
        log.debug("%s=%s", name, value)


class _On:
    def __init__(self, client):
        self.c = client

    def step(self, name, given, got):
        with self.c.start_as_current_observation(name=name, input=given, output=got):
            pass

    def score(self, name, value):
        self.c.score_current_trace(name=name, value=value)


@contextmanager
def trace(question: str):
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        yield _Off()
        return
    try:
        from langfuse import get_client

        client = get_client()
    except Exception:  # tracing must never break an answer
        log.warning("Langfuse is configured but could not start", exc_info=True)
        yield _Off()
        return
    with client.start_as_current_observation(name="ask", input=question):
        yield _On(client)
