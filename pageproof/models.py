"""Four small open models, one runtime. No PyTorch, no GPU, no API key.

Embedder  bge-small-en-v1.5       34 MB   finds passages with a similar meaning
Reranker  ms-marco-MiniLM-L-6-v2  23 MB   reads question and passage together, scores the match
Writer    Qwen3-0.6B             589 MB   writes the answer
Judge     nli-deberta-v3-xsmall   83 MB   decides whether a source sentence really proves a written one
"""
from collections.abc import Iterator
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import config as C


def _session(name: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = C.THREADS
    opts.log_severity_level = 3
    return ort.InferenceSession(str(C.MODELS / name / "model.onnx"), opts, providers=["CPUExecutionProvider"])


class _Encoder:
    folder = ""
    max_len = 512

    def __init__(self):
        self.sess = _session(self.folder)
        self.names = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(str(C.MODELS / self.folder / "tokenizer.json"))
        self.tok.enable_truncation(self.max_len)
        self.tok.enable_padding()

    def _run(self, batch: list) -> np.ndarray:
        enc = self.tok.encode_batch(batch)
        feed = {"input_ids": [e.ids for e in enc], "attention_mask": [e.attention_mask for e in enc], "token_type_ids": [e.type_ids for e in enc]}
        return self.sess.run(None, {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.names})[0]

    def _batched(self, items: list, size: int) -> np.ndarray:
        order = sorted(range(len(items)), key=lambda i: len(str(items[i])))  # similar lengths together: less padding
        parts = [self._run([items[i] for i in order[j : j + size]]) for j in range(0, len(items), size)]
        parts = [p[:, 0] for p in parts]
        out = np.concatenate(parts)
        return out[np.argsort(order)]


class Embedder(_Encoder):
    folder = "embed"
    QUERY = "Represent this sentence for searching relevant passages: "  # bge was trained with this prefix on questions

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        v = self._batched([self.QUERY + t for t in texts] if query else list(texts), 16)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Reranker(_Encoder):
    folder = "rerank"

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        return self._batched([(question, p) for p in passages], 12)


class Judge(_Encoder):
    """Natural language inference: does the first sentence prove the second, contradict it, or neither?"""

    folder = "judge"

    def judge(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """One row per pair: probabilities of (contradicts, proves, neither)."""
        enc = self.tok.encode_batch(pairs)
        feed = {"input_ids": [e.ids for e in enc], "attention_mask": [e.attention_mask for e in enc], "token_type_ids": [e.type_ids for e in enc]}
        z = self.sess.run(None, {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.names})[0]
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


class Writer:
    """Qwen3-0.6B with a key-value cache, so each new token costs one step instead of re-reading the prompt."""

    OPENING = "<think>\n\n</think>\n\n"  # an empty thought: answers straight away instead of reasoning aloud

    def __init__(self):
        self.sess = _session("llm")
        self.tok = Tokenizer.from_file(str(C.MODELS / "llm" / "tokenizer.json"))
        self.stop = {self.tok.token_to_id("<|im_end|>"), self.tok.token_to_id("<|endoftext|>")}
        self.outputs = [o.name for o in self.sess.get_outputs()]
        self.cache = [(i.name, [d if isinstance(d, int) else None for d in i.shape]) for i in self.sess.get_inputs() if i.name.startswith("past")]

    def stream(self, system: str, user: str, max_new: int = C.MAX_NEW_TOKENS) -> Iterator[str]:
        prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{self.OPENING}"
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        past = {n: np.zeros((1, s[1], 0, s[3]), dtype=np.float32) for n, s in self.cache}
        step, seen, out, shown = np.array([ids], dtype=np.int64), len(ids), [], ""
        for _ in range(max_new):
            feed = {"input_ids": step, "attention_mask": np.ones((1, seen), dtype=np.int64), "position_ids": np.arange(seen - step.shape[1], seen, dtype=np.int64)[None], **past}
            res = self.sess.run(None, feed)
            logits = res[0][0, -1].astype(np.float32)
            if out:  # gentle repetition penalty: small models loop without it
                recent = np.array(list(set(out[-64:])))
                logits[recent] = np.where(logits[recent] > 0, logits[recent] / 1.08, logits[recent] * 1.08)
            nxt = int(logits.argmax())
            if nxt in self.stop:
                return
            past = {n.replace("present", "past_key_values"): v for n, v in zip(self.outputs[1:], res[1:])}
            out.append(nxt)
            seen += 1
            step = np.array([[nxt]], dtype=np.int64)
            text = self.tok.decode(out)
            if not text.endswith("\ufffd") and len(text) > len(shown):  # wait for complete characters
                yield text[len(shown) :]
                shown = text


@lru_cache(1)
def embedder() -> Embedder:
    return Embedder()


@lru_cache(1)
def reranker() -> Reranker:
    return Reranker()


@lru_cache(1)
def judge() -> Judge:
    return Judge()


@lru_cache(1)
def writer() -> Writer | None:
    """None when the model file is absent: the app then quotes the documents instead of writing."""
    return Writer() if (C.MODELS / "llm" / "model.onnx").exists() else None
