"""Every setting in one place. Override any of them with an environment variable of the same name."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.getenv("PAGEPROOF_MODELS", ROOT / "models"))
DATA = Path(os.getenv("PAGEPROOF_DATA", ROOT / "data"))
PDFS = ROOT / "docs" / "pdf"
WEB = ROOT / "public"


def _num(name: str, default: float) -> float:
    return type(default)(os.getenv(name, default))


CHUNK_WORDS = _num("CHUNK_WORDS", 170)  # about 230 tokens: one idea, well inside the encoder's 512 limit
CANDIDATES = _num("CANDIDATES", 30)  # passages each search contributes
RRF_K = _num("RRF_K", 60)  # standard constant from the reciprocal rank fusion paper
TOP_K = _num("TOP_K", 4)  # passages searched for the best sentences
FACTS = _num("FACTS", 6)  # sentences handed to the writer
MIN_RELEVANCE = _num("MIN_RELEVANCE", -5.5)  # reranker score below which we say "not in these documents"
MIN_PROOF = _num("MIN_PROOF", 0.7)  # probability that the source proves the sentence
SPANS = _num("SPANS", 5)  # source sentences the judge compares each written sentence with
MAX_NEW_TOKENS = _num("MAX_NEW_TOKENS", 120)
THREADS = _num("THREADS", 0)  # 0 lets ONNX Runtime decide

DOCS = {
    "ai-rmf": ("AI Risk Management Framework", "NIST AI 100-1", "https://doi.org/10.6028/NIST.AI.100-1"),
    "genai-profile": ("Generative AI Profile", "NIST AI 600-1", "https://doi.org/10.6028/NIST.AI.600-1"),
    "adversarial-ml": ("Adversarial Machine Learning", "NIST AI 100-2e2025", "https://doi.org/10.6028/NIST.AI.100-2e2025"),
    "bias": ("Identifying and Managing Bias in AI", "NIST SP 1270", "https://doi.org/10.6028/NIST.SP.1270"),
    "secure-genai-dev": ("Secure Development for Generative AI", "NIST SP 800-218A", "https://doi.org/10.6028/NIST.SP.800-218A"),
    "csf-2": ("Cybersecurity Framework 2.0", "NIST CSWP 29", "https://doi.org/10.6028/NIST.CSWP.29"),
}
