# PageProof

**A RAG system that proves every sentence on the page it came from, and crosses out what the AI makes up.**

[**Try it live**](https://shiv-pageproof.vercel.app) · runs on four small open models · no API key · no GPU

![The small model claims the framework is mandatory. PageProof crosses it out: the source says otherwise](docs/img/removed.png)

It answers questions about six official NIST guides on AI risk and security: 387 pages, 793 passages.

## The problem

Small language models write fluently and invent freely. Given a source about data poisoning, Qwen2.5 0.5B answered that it is caused by *"malware"* and *"network attacks"*. Neither is in the source. Asked if a voluntary framework is mandatory, Qwen3 0.6B said *"Yes"*.

Most RAG systems ask the model to cite its sources and trust what it says. PageProof does the opposite: it finds the proof afterwards, and removes any sentence that has none.

![A proven answer, with the exact lines highlighted on the source page](docs/img/answer.png)

## How it works

```mermaid
flowchart LR
  Q[Question] --> D[Search by meaning<br/>bge-small] & K[Search by keywords<br/>BM25]
  D & K --> F[Merge by rank<br/>RRF]
  F --> G{Close enough?<br/>MiniLM reranker}
  G -- no --> R[Say so,<br/>don't guess]
  G -- yes --> B[Pick the best sentences]
  B --> W1[Show them word for word<br/>about 1 second]
  B --> W[Small model writes<br/>Qwen3 0.6B]
  W --> V{Does a source sentence<br/>prove this one?<br/>DeBERTa NLI}
  V -- yes --> H[Keep it and highlight<br/>the exact lines]
  V -- no --> X[Cross it out<br/>and say why]
```

| Step | File |
|:--|:--|
| Split PDFs into passages that end at a paragraph or sentence, and remember every line's position | [`ingest.py`](pageproof/ingest.py) |
| Search by meaning and by keywords, then merge | [`search.py`](pageproof/search.py), [`lexical.py`](pageproof/lexical.py) |
| Run the four models on ONNX Runtime, including a text generation loop with a key-value cache | [`models.py`](pageproof/models.py) |
| Prove or reject each sentence | [`verify.py`](pageproof/verify.py) |
| Stream it all, cache repeats, limit abuse | [`answer.py`](pageproof/answer.py), [`api.py`](pageproof/api.py) |

## What the measurements showed

40 real questions, 12 questions the documents can't answer, and 24 true or false claims. The right passage for each question was picked from the document text, never from this search. Details are in [`evals/`](evals).

| Search method | Right passage in top 3 | Time |
|:--|--:|--:|
| Keywords only | 65% | 1 ms |
| Meaning only | 72% | 26 ms |
| **Hybrid (used)** | **78%** | **9 ms** |
| Hybrid, reranker as a vote | 78% | 963 ms |
| Hybrid, reranker decides | 70% | 1,552 ms |

| Check | Result |
|:--|--:|
| Unanswerable questions refused | 12 of 12 |
| Real questions answered | 40 of 40 |
| False claims caught, by word similarity | 3 of 12 |
| **False claims caught, by the proof model** | **11 of 12** |
| True claims kept | 10 of 12 |
| Sentences the small model wrote for the 40 questions | 62 |
| Removed because no source sentence proves them | 24 (39%) |

I then read the 38 sentences it kept. About 5 are still wrong or misleading, for example naming the three kinds of AI bias incorrectly. Every answer is in [`evals/answers.jsonl`](evals/answers.jsonl), so you can judge for yourself.

Four things I would not have guessed:

1. **The reranker didn't help the order.** It cost a hundred times more time and never beat plain hybrid search here. I kept it for the two jobs it does well: spotting questions the documents can't answer, and picking the best sentences.
2. **Similarity can't catch a lie.** *"The framework is mandatory"* and *"The framework is voluntary"* look nearly identical to an embedding model. A natural language inference model tells them apart.
3. **Less context gave better answers.** Six relevant sentences worked better than three full passages. With the passages, the small model rambled and repeated its instructions.
4. **Compression matters as much as model choice.** In a six-question comparison, the same Qwen2.5 model gave clearer answers in 4-bit than in 8-bit, and ran faster.

**Limits.** The test set is small, so a question or two either way is noise. The refusal threshold was chosen on these same questions. The proof model misses some false sentences and removes some true ones, which is why the word-for-word quotes always come first.

## Run it

```bash
git clone https://github.com/Shivrastogi004/pageproof.git
cd pageproof
pip install -e ".[build,dev]"
python -m pageproof.download          # about 750 MB; add --no-writer for 160 MB and quotes only
python -m uvicorn pageproof.api:app   # then open http://localhost:8000
```

Or with Docker: `docker build -t pageproof . && docker run -p 8000:8000 pageproof`

| Command | What it does |
|:--|:--|
| `pytest` | 16 tests, using the real search and proof models |
| `python -m evals.run -v` | Repeats every measurement above |
| `python -m evals.writing` | Lets the small model answer all 40 questions |
| `python -m pageproof.ingest` | Rebuilds the index. Add your own PDFs in [`config.py`](pageproof/config.py) |

**Tracing:** `pip install -e ".[trace]"`, then set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`. Every question, search, prompt and proof score appears in [Langfuse](https://langfuse.com).

## The live demo

The website searches and quotes on a small server function. The writing model is too big for that, so on devices with WebGPU it can run **in the visitor's own browser**, together with the proof model. It costs nothing to host.

## Choices, and when I would change them

- **No vector database.** Exact search over 793 vectors takes under a millisecond. Past roughly 100,000 passages I would move to Qdrant.
- **No framework.** The whole pipeline is under 800 lines, so LangChain would hide the parts that matter here.
- **Passages never cross a page**, so a citation always points to one page.

## Licences

The code is MIT. Models: [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT), [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) and [DeBERTa NLI](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) (Apache 2.0). The documents are works of the US government, from [NIST](https://www.nist.gov). This project is not affiliated with NIST and is not compliance advice.
