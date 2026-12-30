"""Fetches the four open models from Hugging Face. Usage: python -m pageproof.download [--no-writer]"""
import sys
import urllib.request

from . import config as C

HF = "https://huggingface.co"
FILES = {
    "embed": ("Xenova/bge-small-en-v1.5", "onnx/model_quantized.onnx"),
    "rerank": ("Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model_quantized.onnx"),
    "judge": ("Xenova/nli-deberta-v3-xsmall", "onnx/model_quantized.onnx"),
    "llm": ("onnx-community/Qwen3-0.6B-ONNX", "onnx/model_quantized.onnx"),
}


def fetch(url: str, path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")  # a stopped download never looks finished
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        size, done = int(r.headers.get("Content-Length", 0)), 0
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            if size > 1 << 24:
                print(f"\r{path.parent.name:8} {done >> 20:4} of {size >> 20} MB", end="", flush=True)
    part.replace(path)
    print(f"\r{path.parent.name}/{path.name} ready" + " " * 20)


if __name__ == "__main__":
    for folder, (repo, model) in FILES.items():
        if folder == "llm" and "--no-writer" in sys.argv:
            continue
        fetch(f"{HF}/{repo}/resolve/main/tokenizer.json", C.MODELS / folder / "tokenizer.json")
        fetch(f"{HF}/{repo}/resolve/main/{model}", C.MODELS / folder / "model.onnx")
