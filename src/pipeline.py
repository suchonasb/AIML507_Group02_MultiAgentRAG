"""End-to-end Multi-Agent RAG pipeline with structured JSONL logging and ablation toggles."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from src.agents import (
    AnswerGeneratorAgent,
    DecomposerAgent,
    GeneratorAgent,
    JudgeAgent,
)
from src.config import load_config
from src.llm import LLMClient, UsageStats
from src.retrieve import HybridRetriever


class MultiAgentRAGPipeline:
    """Orchestrates Decomposer -> Hybrid Search -> Generator -> Judge (+ Feedback) -> Answer Generator."""

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        llm: Optional[LLMClient] = None,
        config_path: str = "config.yaml",
        use_decomposer: bool = True,
        use_judge: bool = True,
    ) -> None:
        self.cfg = load_config(config_path)
        self.retriever = retriever or HybridRetriever(config_path=config_path)
        self.llm = llm or LLMClient(
            temperature=float(self.cfg["llm"]["temperature"]),
            judge_scoring_mode=self.cfg["llm"].get("judge_scoring_mode", "auto"),
        )
        self.use_decomposer = use_decomposer
        self.use_judge = use_judge

        self.decomposer = DecomposerAgent(self.llm, max_sub_questions=int(self.cfg["agents"]["max_sub_questions"]))
        self.generator = GeneratorAgent(self.llm)
        self.judge = JudgeAgent(
            self.llm,
            n=float(self.cfg["agents"]["judge_n"]),
            floor=float(self.cfg["agents"].get("judge_floor", -6.0)),
            min_keep=int(self.cfg["agents"].get("judge_min_keep", 2)),
        )
        self.answer_gen = AnswerGeneratorAgent(self.llm)

        self.top_k = int(self.cfg["retrieval"]["top_k"])
        self.max_retries = int(self.cfg["agents"]["max_feedback_retries"])
        self.max_tokens = int(self.cfg["llm"]["max_tokens"])
        if self.llm.backend == "hf":
            self.llm._get_hf()

    def run(self, question: str) -> Dict[str, Any]:
        self.llm.stats = UsageStats()
        t0 = time.perf_counter()

        # 1. Decomposer
        if self.use_decomposer:
            decomp = self.decomposer.run(question)
        else:
            from src.agents import DecomposerMessage

            decomp = DecomposerMessage(split=False, sub_questions=[question], parse_fallback=False)

        sub_traces: List[Dict[str, Any]] = []
        kept_by_chunk: Dict[str, Dict[str, Any]] = {}
        per_sq_ret_ids: List[List[str]] = []
        per_sq_top20_ids: List[List[str]] = []
        missing_subs: List[str] = []

        # 2. Per-sub-question Retrieval -> Generator -> Judge (+ 1-shot Feedback)
        for sq in decomp.sub_questions:
            chunks, pool20_ids = self.retriever.retrieve_with_pool(sq, top_k=self.top_k, pool_k=20)
            sq_ret = [c["chunk_id"] for c in chunks]
            sq_top20 = list(pool20_ids)

            gen_msgs = self.generator.run_many(sq, chunks)
            gen_items = list(zip(gen_msgs, chunks))
            if self.use_judge:
                judge_msgs = self.judge.filter_batch(gen_items)
            else:
                from src.agents import JudgeMessage

                judge_msgs = [
                    JudgeMessage(chunk_id=g.chunk_id, score=1.0, scoring_method="ablation_no_judge", keep=(g.answer != "NONE"))
                    for g, _ in gen_items
                ]

            kept_for_sq = [c for (g, c), j in zip(gen_items, judge_msgs) if j.keep]
            feedback_msg = None

            # Feedback loop if Judge keeps 0 chunks
            if not kept_for_sq and self.max_retries > 0 and self.use_judge:
                feedback_msg = self.judge.rewrite_query(sq)
                retry_chunks, retry_pool20_ids = self.retriever.retrieve_with_pool(
                    feedback_msg.reformulated_query, top_k=self.top_k, pool_k=20
                )
                sq_top20.extend(retry_pool20_ids)
                sq_ret.extend(c["chunk_id"] for c in retry_chunks)
                retry_msgs = self.generator.run_many(sq, retry_chunks)
                retry_gen = list(zip(retry_msgs, retry_chunks))
                retry_judge = self.judge.filter_batch(retry_gen)
                kept_for_sq = [c for (g, c), j in zip(retry_gen, retry_judge) if j.keep]
                gen_items.extend(retry_gen)
                judge_msgs.extend(retry_judge)
                chunks.extend(retry_chunks)

            per_sq_ret_ids.append(sq_ret)
            per_sq_top20_ids.append(sq_top20)

            gen_map = {g.chunk_id: g.answer for g, _ in gen_items}
            span_map = {g.chunk_id: g.evidence_span for g, _ in gen_items}
            if not kept_for_sq:
                missing_subs.append(sq)
            else:
                for c in kept_for_sq:
                    if c["chunk_id"] not in kept_by_chunk:
                        c_copy = dict(c)
                        c_copy["sub_question"] = sq
                        c_copy["extracted_answer"] = gen_map.get(c["chunk_id"], "")
                        c_copy["evidence_span"] = span_map.get(c["chunk_id"], "")
                        kept_by_chunk[c["chunk_id"]] = c_copy

            sub_traces.append(
                {
                    "sub_question": sq,
                    "retrieved_chunk_ids": [c["chunk_id"] for c in chunks],
                    "generator_messages": [g.model_dump() for g, _ in gen_items],
                    "judge_messages": [j.model_dump() for j in judge_msgs],
                    "feedback_message": feedback_msg.model_dump() if feedback_msg else None,
                    "kept_chunk_ids": [c["chunk_id"] for c in kept_for_sq],
                }
            )

        # Interleave retrieved IDs round-robin across sub-questions so top-5 / top-20 cover all parts
        def _interleave_unique(lists: List[List[str]]) -> List[str]:
            seen = set()
            out: List[str] = []
            max_len = max((len(lst) for lst in lists), default=0)
            for idx in range(max_len):
                for lst in lists:
                    if idx < len(lst) and lst[idx] not in seen:
                        seen.add(lst[idx])
                        out.append(lst[idx])
            return out

        retrieved_all_ids = _interleave_unique(per_sq_ret_ids)
        retrieved_top20_ids = _interleave_unique(per_sq_top20_ids)

        # 3. Answer Generator + Citation Verification
        kept_list = list(kept_by_chunk.values())
        answer_msg = self.answer_gen.run(
            question=question,
            kept_passages=kept_list,
            missing_subquestions=missing_subs,
            max_tokens=self.max_tokens,
        )

        total_seconds = round(time.perf_counter() - t0, 4)
        usage = self.llm.stats.to_dict()
        usage["wall_seconds"] = total_seconds

        return {
            "question": question,
            "decomposer": decomp.model_dump(),
            "sub_traces": sub_traces,
            "retrieved_unique_chunk_ids": retrieved_all_ids,
            "retrieved_top20_chunk_ids": retrieved_top20_ids,
            "kept_chunk_ids": [c["chunk_id"] for c in kept_list],
            "kept_passages": kept_list,
            "answer": answer_msg.model_dump(),
            "usage": usage,
        }
