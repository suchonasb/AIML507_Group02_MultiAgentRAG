"""Single-agent RAG baselines B1 (top-5) and B2 (matched unique-chunk top-k) with identical citation/abstention rules."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from src.agents import build_answer_prompt, verify_citations
from src.config import load_config
from src.llm import LLMClient, UsageStats
from src.retrieve import HybridRetriever


class SingleAgentRAGBaseline:
    """Conventional single-prompt RAG baseline sharing the same corpus, retriever, LLM, and citation rules."""

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        llm: Optional[LLMClient] = None,
        config_path: str = "config.yaml",
    ) -> None:
        self.cfg = load_config(config_path)
        self.retriever = retriever or HybridRetriever(config_path=config_path)
        self.llm = llm or LLMClient(
            temperature=float(self.cfg["llm"]["temperature"]),
            judge_scoring_mode=self.cfg["llm"].get("judge_scoring_mode", "auto"),
        )
        self.max_tokens = int(self.cfg["llm"]["max_tokens"])
        if self.llm.backend == "hf":
            self.llm._get_hf()

    def run(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        self.llm.stats = UsageStats()
        t0 = time.perf_counter()

        chunks, pool20_ids = self.retriever.retrieve_with_pool(question, top_k=top_k, pool_k=max(20, top_k))
        evidence_map: Dict[str, Dict[str, Any]] = {}
        ev_lines: List[str] = []
        for idx, c in enumerate(chunks, 1):
            eid = f"E{idx}"
            evidence_map[eid] = c
            ev_lines.append(f"[{eid}] (Paper {c['paper_id']}, {c['section']}) Passage: {c['text']}")

        prompt = build_answer_prompt(question, ev_lines)
        answer_text = self.llm.generate(prompt, max_tokens=self.max_tokens).strip()
        citations, unverified, uncited = verify_citations(answer_text, evidence_map)
        low = answer_text.lower()
        if low.startswith("insufficient evidence"):
            status = "insufficient"
        elif "not supported" in low or "not mentioned" in low:
            status = "partial"
        else:
            status = "answered"

        usage = self.llm.stats.to_dict()
        usage["wall_seconds"] = round(time.perf_counter() - t0, 4)

        return {
            "question": question,
            "top_k": top_k,
            "retrieved_chunk_ids": [c["chunk_id"] for c in chunks],
            "retrieved_top20_chunk_ids": pool20_ids[:20],
            "retrieved_passages": chunks,
            "answer": {
                "answer_text": answer_text,
                "citations": [c.model_dump() for c in citations],
                "unverified_citations": unverified,
                "uncited_sentences": uncited,
                "status": status,
            },
            "usage": usage,
        }
