"""Command-line demo printing agent messages, retrieved chunks, Judge scores, and cited answer."""
from __future__ import annotations

import argparse
import json

from src.pipeline import MultiAgentRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Agent RAG CLI Demo")
    parser.add_argument("--question", type=str, required=True, help="Research question to answer.")
    parser.add_argument("--json", action="store_true", help="Print full JSON trace.")
    args = parser.parse_args()

    pipe = MultiAgentRAGPipeline()
    res = pipe.run(args.question)

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    print("\n=== QUESTION ===")
    print(res["question"])

    print("\n=== 1. DECOMPOSER ===")
    print(f"Split: {res['decomposer']['split']} | Sub-questions: {res['decomposer']['sub_questions']}")

    print("\n=== 2 & 3. RETRIEVAL, GENERATOR & JUDGE ===")
    for st in res["sub_traces"]:
        print(f"\nSub-question: {st['sub_question']}")
        print(f"  Retrieved ({len(st['retrieved_chunk_ids'])}): {st['retrieved_chunk_ids']}")
        for j in st["judge_messages"]:
            print(f"  Judge [{j['chunk_id']}] -> score={j['score']} ({j['scoring_method']}) keep={j['keep']}")
        if st["feedback_message"]:
            print(f"  Feedback rewrite -> {st['feedback_message']['reformulated_query']}")
        print(f"  Kept: {st['kept_chunk_ids']}")

    print("\n=== 4. FINAL CITED ANSWER ===")
    print(f"Status: {res['answer']['status']}")
    print(res["answer"]["answer_text"])
    if res["answer"]["citations"]:
        print("\nCitations:")
        for c in res["answer"]["citations"]:
            print(f"  [{c['evidence_id']}] {c['chunk_id']} (offsets {c['start_offset']}-{c['end_offset']})")

    print("\n=== USAGE ===")
    print(res["usage"])


if __name__ == "__main__":
    main()
