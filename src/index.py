"""Build FAISS dense index (intfloat/e5-base-v2) and BM25 sparse index over data/chunks.jsonl."""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

try:
    import faiss  # type: ignore
except Exception:
    faiss = None

from src.config import load_config

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Consistent lowercase alphanumeric tokenizer shared by indexing and retrieval."""
    return TOKEN_RE.findall(text.lower())


def load_chunks(chunks_path: Path) -> List[Dict]:
    with open(chunks_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_indices() -> Dict[str, int]:
    cfg = load_config()
    chunks_path = Path(cfg["corpus"]["chunks_jsonl"])
    index_dir = Path(cfg["corpus"]["index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks(chunks_path)
    if not chunks:
        raise RuntimeError(f"No chunks found in {chunks_path}. Run src.chunk first.")

    # 1. Dense embeddings (e5 passage prefix + title/section context + L2 normalization -> inner product == cosine)
    emb_cfg = cfg["embedding"]
    model = SentenceTransformer(emb_cfg["model_name"])
    texts = [
        f"{emb_cfg['passage_prefix']}{c['title']} | {c['section']}\n{c['text']}"
        for c in chunks
    ]
    vecs = model.encode(
        texts,
        batch_size=int(emb_cfg.get("batch_size", 32)),
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    vecs = np.asarray(vecs, dtype="float32")
    np.save(index_dir / "embeddings.npy", vecs)
    backend = "numpy_flat_ip"
    if faiss is not None:
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, str(index_dir / "faiss.index"))
        backend = "faiss_flat_ip"

    # 2. BM25 over the exact same chunks
    tokenized = [tokenize(f"{c['title']} {c['section']} {c['text']}") for c in chunks]
    bm25 = BM25Okapi(tokenized)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    return {"chunks": len(chunks), "dim": int(vecs.shape[1]), "dense_backend": backend}


def main() -> None:
    stats = build_indices()
    print("Built hybrid index:", json.dumps(stats))


if __name__ == "__main__":
    main()
