"""Lets the small model answer every question, and counts what the checker let through. Slow: about ten seconds a question.

Usage: python -m evals.writing    Saves every answer to evals/answers.jsonl so a person can read them.
"""
import json
import time
from pathlib import Path

from pageproof.answer import answer
from pageproof.models import writer

HERE = Path(__file__).parent

if __name__ == "__main__":
    assert writer(), "models/llm is missing: run python -m pageproof.download"
    qs = [json.loads(x) for x in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x]
    rows, first, total = [], [], []
    for q in (q for q in qs if q["doc"]):
        t, row = time.perf_counter(), {"q": q["q"], "kept": [], "removed": []}
        for e in answer(q["q"]):
            if e["type"] == "quotes":
                first.append(time.perf_counter() - t)
            if e["type"] == "sentence":
                row["kept" if e["ok"] else "removed"].append(e["sentence"] if e["ok"] else [e["sentence"], e["reason"]])
        total.append(time.perf_counter() - t)
        rows.append(row)
    (HERE / "answers.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    kept, removed = sum(len(r["kept"]) for r in rows), sum(len(r["removed"]) for r in rows)
    out = {"questions": len(rows), "sentences written": kept + removed, "proven": kept, "removed": removed, "answers with a proven sentence": sum(bool(r["kept"]) for r in rows), "median seconds to quotes": round(sorted(first)[len(first) // 2], 2), "median seconds to finish": round(sorted(total)[len(total) // 2], 1)}
    (HERE / "writing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out)
