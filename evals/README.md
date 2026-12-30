# How PageProof is measured

Each part is measured on its own, so a change can be judged by what it was meant to improve.

| File | What it holds |
|:--|:--|
| [`questions.jsonl`](questions.jsonl) | 40 questions in everyday words, each with a phrase the right passage must contain, and 12 questions the documents can't answer |
| [`claims.jsonl`](claims.jsonl) | 12 true and 12 false claims. The false ones reuse the documents' own words, with the meaning changed |
| [`run.py`](run.py) | Search, refusal and proof checks. About three minutes on a laptop |
| [`writing.py`](writing.py) | The small model answers every question. Slow |
| [`results.json`](results.json), [`writing.json`](writing.json), [`answers.jsonl`](answers.jsonl) | The latest results, including every sentence kept or removed |

## Keeping it honest

- **Right answers come from the documents.** A passage counts as right if it is in the right document and contains the key phrase. This project's own search never decides.
- **Failures are printed.** `python -m evals.run -v` lists every question each method missed.
- **What was rejected stays in the code**, so the comparison can be repeated.

## Known weak spots

- 52 questions and 24 claims are enough to spot a bad idea, not to separate two good ones.
- The refusal threshold sits between the lowest score of a real question and the highest score of an unanswerable one, on these same questions. New questions may fall on the wrong side.
- The key-phrase rule is strict. A good passage that uses different words counts as a miss.
- One person wrote all the questions.
