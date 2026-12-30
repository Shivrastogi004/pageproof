import json

import pytest

from pageproof import config as C
from pageproof.ingest import clean, is_bibliography


def test_soft_hyphens():
    assert clean("con\u00adtrol") == "control" and clean("control\u00ad") == "control-"


def test_reference_lists_are_recognised():
    assert is_bibliography("Oh, S. Air gap, 2024. URL: https://arxiv.org/abs/2405.05175, arXiv: 2405.05175, doi:10.48550/x")
    assert not is_bibliography("Data poisoning attacks happen when an adversary changes training data before a model learns from it.")


@pytest.fixture(scope="module")
def chunks():
    return json.loads((C.DATA / "chunks.json").read_text(encoding="utf-8"))


def test_every_chunk_can_be_highlighted(chunks):
    for c in chunks["chunks"]:
        assert len(c["boxes"]) == len(c["ends"]) and c["ends"][-1] == len(c["text"]) and c["ends"] == sorted(c["ends"])
        w, h = c["size"]
        assert all(-1 <= x0 < x1 <= w + 1 and -1 <= y0 < y1 <= h + 1 for x0, y0, x1, y1 in c["boxes"])


def test_every_cited_page_has_an_image(chunks):
    assert all((C.WEB / "pages" / c["doc"] / f"{c['page']}.webp").exists() for c in chunks["chunks"])
