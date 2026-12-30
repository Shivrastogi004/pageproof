"""PDFs in, search index out. Each chunk stays on one page and remembers where on that page it sits."""
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as C
from .lexical import BM25
from .models import Embedder

SKIP = re.compile(r"^(references|bibliography|table of contents|contents|list of (tables|figures)|glossary|index|acknowledg)", re.I)


BIB = re.compile(r"arxiv|doi[:.]|https?://|\bvol\.|\bpp\.|proceedings|et al\.,", re.I)


def is_bibliography(text: str) -> bool:
    """Reference lists match every topic and answer nothing."""
    return len(BIB.findall(text)) >= max(3, len(text.split()) / 28)


def clean(raw: str) -> str:
    raw = re.sub("\u00ad(?=.)", "", raw).replace("\u00ad", "-")  # a soft hyphen matters only at the end of a line
    raw = raw.replace("\ufb01", "fi").replace("\ufb02", "fl")
    raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)  # words hyphenated across lines
    return re.sub(r"\s+", " ", raw).strip()


def sections(doc) -> list[str]:
    """The chapter path for every page, from the PDF outline."""
    path, out, toc = {}, [""] * len(doc), sorted(doc.get_toc(), key=lambda t: t[2])
    i = 0
    for page in range(len(doc)):
        while i < len(toc) and toc[i][2] <= page + 1:
            level, title, _ = toc[i]
            path = {k: v for k, v in path.items() if k < level} | {level: clean(title)}
            i += 1
        out[page] = " > ".join(path[k] for k in sorted(path))
    return out


def page_lines(page) -> list[tuple[list, str, bool]]:
    """(box, text, is_last_line_of_paragraph) for every line of body text. Headings live in the section path instead."""
    out = []
    for block in page.get_text("dict")["blocks"]:
        lines = [(ln["bbox"], clean("".join(s["text"] for s in ln["spans"]))) for ln in block.get("lines", [])]
        lines = [(box, t) for box, t in lines if t]
        words = " ".join(t for _, t in lines).split()
        if not lines or (len(words) <= 10 and not re.search(r"[.:;!?]$", words[-1])):
            continue
        out += [([round(v, 1) for v in box], t, i == len(lines) - 1) for i, (box, t) in enumerate(lines)]
    return out


def chunk_document(doc_id: str, doc) -> list[dict]:
    """Passages of up to CHUNK_WORDS that end where a paragraph or sentence ends, never crossing a page.

    Every line keeps its position on the page and where it sits in the passage, so the interface can highlight
    the exact lines behind a sentence.
    """
    pages = [page_lines(p) for p in doc]
    # headers and footers repeat at the same height on many pages
    key = lambda box, t: (round(box[1] / 6), re.sub(r"\d+", "#", t)[:60])  # noqa: E731
    seen = Counter(k for lines in pages for k in {key(b, t) for b, t, _ in lines})
    secs, chunks = sections(doc), []
    size_of = [[round(p.rect.width, 1), round(p.rect.height, 1)] for p in doc]  # some pages are landscape
    for n, lines in enumerate(pages):
        if any(SKIP.match(s) for s in secs[n].split(" > ")):
            continue
        lines = [x for x in lines if seen[key(x[0], x[1])] < max(4, len(doc) * 0.08)]
        whole = " ".join(t for _, t, _ in lines)
        if len(whole.split()) < 35 or whole.count(". . .") > 3 or whole.count("....") > 3:
            continue
        text, boxes, ends = "", [], []

        def flush(n=n):
            nonlocal text, boxes, ends
            if len(text.split()) >= 12 and not is_bibliography(text):
                chunks.append({"doc": doc_id, "page": n + 1, "section": secs[n], "text": text, "boxes": boxes, "ends": ends, "size": size_of[n]})
            text, boxes, ends = "", [], []

        for i, (box, t, last) in enumerate(lines):
            if text.endswith("-") and t[:1].islower():
                text = text[:-1] + t  # a word split across two lines
            else:
                text = f"{text} {t}".strip()
            boxes.append(box)
            ends.append(len(text))
            size, following = len(text.split()), 0
            if last:
                for _, u, end in lines[i + 1 :]:
                    following += len(u.split())
                    if end:
                        break
            if (last and size + following > C.CHUNK_WORDS) or (size > C.CHUNK_WORDS and re.search(r"[.!?][\"”)]?$", t)):
                flush()
        flush()
    return chunks


def render_pages(job: tuple[str, list[int]]) -> None:
    """Page images, so the reader can see the highlighted passage. Existing files are kept."""
    import pymupdf
    from PIL import Image

    doc_id, pages = job
    out = C.WEB / "pages" / doc_id
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(C.PDFS / f"{doc_id}.pdf")
    for page in pages:
        path = out / f"{page}.webp"
        if not path.exists():
            pix = doc[page - 1].get_pixmap(dpi=100, colorspace="gray")
            Image.frombytes("L", (pix.width, pix.height), pix.samples).save(path, quality=52, method=4)


def build(render: bool = True) -> dict:
    import pymupdf

    C.DATA.mkdir(exist_ok=True)
    chunks, meta, jobs = [], {}, []
    for doc_id, (title, code, url) in C.DOCS.items():
        doc = pymupdf.open(C.PDFS / f"{doc_id}.pdf")
        part = chunk_document(doc_id, doc)
        chunks += part
        meta[doc_id] = {"title": title, "code": code, "url": url, "pages": len(doc), "chunks": len(part)}
        if render:
            jobs.append((doc_id, sorted({c["page"] for c in part})))
        print(f"{doc_id:18} {len(doc):4} pages -> {len(part)} chunks")
    if jobs:
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(render_pages, jobs))
    # the chapter path goes into the embedding, so a passage keeps its context
    full = [f"{meta[c['doc']]['title']}. {c['section']}. {c['text']}" for c in chunks]
    vectors = Embedder().encode(full)
    np.save(C.DATA / "vectors.npy", vectors.astype(np.float16))
    (C.DATA / "chunks.json").write_text(json.dumps({"docs": meta, "chunks": chunks}, ensure_ascii=False), encoding="utf-8")
    BM25.build(full).save(C.DATA / "bm25.json")
    print(f"{len(chunks)} chunks, {vectors.shape[1]} dimensions")
    return meta


if __name__ == "__main__":
    build()
