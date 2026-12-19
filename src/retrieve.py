"""Hybrid retriever combining FAISS dense search and BM25 with RRF fusion and cross-encoder reranking."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss  # type: ignore
except Exception:
    faiss = None

try:
    from sentence_transformers import CrossEncoder  # type: ignore
except Exception:
    CrossEncoder = None

from src.config import load_config
from src.index import load_chunks, tokenize


def minmax(scores: List[float]) -> List[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.0] * len(scores)
    return [(v - lo) / (hi - lo) for v in scores]


class HybridRetriever:
    """Hybrid dense (e5 + FAISS) + sparse (BM25) retriever with RRF and optional cross-encoder reranking."""

    def __init__(self, config_path: str = "config.yaml", alpha: Optional[float] = None) -> None:
        self.cfg = load_config(config_path)
        ret_cfg = self.cfg["retrieval"]
        self.alpha = float(alpha if alpha is not None else ret_cfg["alpha"])
        self.candidate_pool = int(ret_cfg.get("candidate_pool", 50))
        self.rerank_top_k = int(ret_cfg.get("rerank_top_k", 20))
        self.rrf_k = int(ret_cfg.get("rrf_k", 60))
        self.use_reranker = bool(ret_cfg.get("use_reranker", True))
        self.reranker_model_name = str(ret_cfg.get("reranker_model", "BAAI/bge-reranker-base"))
        self._reranker: Any = None
        self._reranker_failed = False

        index_dir = Path(self.cfg["corpus"]["index_dir"])
        chunks_path = Path(self.cfg["corpus"]["chunks_jsonl"])

        self.chunks = load_chunks(chunks_path)
        faiss_path = index_dir / "faiss.index"
        if faiss is not None and faiss_path.exists():
            self.faiss_index = faiss.read_index(str(faiss_path))
            self.embeddings = None
        else:
            self.faiss_index = None
            self.embeddings = np.load(index_dir / "embeddings.npy")
        with open(index_dir / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.embedder = SentenceTransformer(self.cfg["embedding"]["model_name"])
        self.query_prefix = self.cfg["embedding"]["query_prefix"]

    def _get_reranker(self) -> Any:
        if not self.use_reranker or self._reranker_failed or CrossEncoder is None:
            return None
        if self._reranker is None:
            try:
                self._reranker = CrossEncoder(self.reranker_model_name)
            except Exception:
                self._reranker_failed = True
                return None
        return self._reranker

    def retrieve_with_pool(
        self,
        query: str,
        top_k: int = 5,
        pool_k: int = 20,
        alpha: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Retrieve top_k chunks and also return the top pool_k candidate chunk IDs (e.g. for Recall@20)."""
        w = self.alpha if alpha is None else float(alpha)
        n = len(self.chunks)
        if n == 0:
            return [], []

        pool_limit = min(n, max(self.candidate_pool, self.rerank_top_k, pool_k, top_k))

        # 1. Dense scores via FAISS flat IP (or numpy fallback)
        q_vec = self.embedder.encode(
            [f"{self.query_prefix}{query}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_vec = np.asarray(q_vec, dtype="float32")
        if self.faiss_index is not None:
            sims, idxs = self.faiss_index.search(q_vec, pool_limit)
            dense_top = [(int(idx), float(score)) for score, idx in zip(sims[0], idxs[0]) if 0 <= idx < n]
        else:
            all_d = self.embeddings @ q_vec[0]
            top_d_idx = np.argsort(all_d)[::-1][:pool_limit]
            dense_top = [(int(i), float(all_d[i])) for i in top_d_idx]

        # 2. BM25 sparse scores
        bm25_scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype="float64")
        top_b_idx = np.argsort(bm25_scores)[::-1][:pool_limit]
        bm25_top = [(int(i), float(bm25_scores[i])) for i in top_b_idx]

        # 3. Weighted Reciprocal Rank Fusion (avoids global min-max distortion from BM25 outliers)
        dense_rank: Dict[int, int] = {idx: rank for rank, (idx, _) in enumerate(dense_top, 1)}
        dense_raw: Dict[int, float] = {idx: sc for idx, sc in dense_top}
        bm25_rank: Dict[int, int] = {idx: rank for rank, (idx, _) in enumerate(bm25_top, 1)}
        bm25_raw: Dict[int, float] = {idx: sc for idx, sc in bm25_top}

        candidate_ids = set(dense_rank.keys()) | set(bm25_rank.keys())
        rrf_scores: Dict[int, float] = {}
        for idx in candidate_ids:
            d_part = w * (1.0 / (self.rrf_k + dense_rank[idx])) if idx in dense_rank else 0.0
            b_part = (1.0 - w) * (1.0 / (self.rrf_k + bm25_rank[idx])) if idx in bm25_rank else 0.0
            rrf_scores[idx] = d_part + b_part

        rerank_limit = min(len(candidate_ids), max(self.rerank_top_k, pool_k, top_k))
        fused_indices = sorted(candidate_ids, key=lambda i: rrf_scores[i], reverse=True)[:rerank_limit]

        # 4. Optional Cross-Encoder Reranking on top candidates
        reranker = self._get_reranker()
        rerank_scores: Dict[int, float] = {}
        if reranker is not None and fused_indices:
            pairs = [
                (query, f"{self.chunks[i]['title']} | {self.chunks[i]['section']}\n{self.chunks[i]['text']}")
                for i in fused_indices
            ]
            ce_out = reranker.predict(pairs, show_progress_bar=False)
            for idx, sc in zip(fused_indices, ce_out):
                rerank_scores[idx] = float(sc)
            ranked_indices = sorted(fused_indices, key=lambda i: rerank_scores[i], reverse=True)
        else:
            ranked_indices = fused_indices

        pool_chunk_ids = [self.chunks[i]["chunk_id"] for i in ranked_indices[:pool_k]]
        results: List[Dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            chunk = dict(self.chunks[idx])
            chunk["score"] = round(rerank_scores.get(idx, rrf_scores[idx]), 6)
            chunk["rrf_score"] = round(rrf_scores[idx], 6)
            chunk["dense_score"] = round(dense_raw.get(idx, 0.0), 6)
            chunk["bm25_score"] = round(bm25_raw.get(idx, 0.0), 6)
            results.append(chunk)
        return results, pool_chunk_ids

    def retrieve(self, query: str, top_k: int = 5, alpha: Optional[float] = None) -> List[Dict[str, Any]]:
        results, _ = self.retrieve_with_pool(query, top_k=top_k, pool_k=max(self.rerank_top_k, top_k), alpha=alpha)
        return results
