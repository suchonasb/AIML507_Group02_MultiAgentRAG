"""Run B1, Multi-Agent RAG, B2, and optional ablations on tune or test questions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from src.baseline import SingleAgentRAGBaseline
from src.config import load_config
from src.llm import LLMClient
from src.pipeline import MultiAgentRAGPipeline
from src.retrieve import HybridRetriever


def load_questions(path: Path, split: str, limit: int | None = None) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return rows[:limit] if limit is not None else rows


def save_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG experiments.")
    parser.add_argument("--split", choices=["tune", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N questions in split.")
    parser.add_argument("--ablations", action="store_true", help="Also run no_decomposer and no_judge ablations.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing JSONL logs if already saved.")
    args = parser.parse_args()

    cfg = load_config()
    questions = load_questions(Path(cfg["corpus"]["questions_csv"]), split=args.split, limit=args.limit)
    results_dir = Path(cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    retriever = HybridRetriever()
    llm = LLMClient(
        temperature=float(cfg["llm"]["temperature"]),
        judge_scoring_mode=cfg["llm"].get("judge_scoring_mode", "auto"),
    )

    b1_runner = SingleAgentRAGBaseline(retriever=retriever, llm=llm)
    ma_runner = MultiAgentRAGPipeline(retriever=retriever, llm=llm, use_decomposer=True, use_judge=True)

    # 1. B1 (top-k)
    b1_path = results_dir / f"{args.split}_b1.jsonl"
    if args.skip_existing and b1_path.exists():
        print(f"Skipping B1; reusing {b1_path}")
    else:
        b1_logs = []
        for q in tqdm(questions, desc=f"B1 ({args.split})"):
            res = b1_runner.run(q["question"], top_k=int(cfg["retrieval"]["top_k"]))
            res["id"] = q["id"]
            res["type"] = q["type"]
            b1_logs.append(res)
        save_jsonl(b1_path, b1_logs)

    # 2. Multi-Agent RAG
    ma_path = results_dir / f"{args.split}_multi_agent.jsonl"
    if args.skip_existing and ma_path.exists():
        print(f"Skipping Multi-Agent; reusing {ma_path}")
        with open(ma_path, encoding="utf-8") as f:
            ma_logs = [json.loads(line) for line in f if line.strip()]
        unique_k_map: Dict[str, int] = {
            r["id"]: max(1, len(r["retrieved_unique_chunk_ids"])) for r in ma_logs
        }
    else:
        ma_logs = []
        unique_k_map = {}
        for q in tqdm(questions, desc=f"Multi-Agent ({args.split})"):
            res = ma_runner.run(q["question"])
            res["id"] = q["id"]
            res["type"] = q["type"]
            ma_logs.append(res)
            unique_k_map[q["id"]] = max(1, len(res["retrieved_unique_chunk_ids"]))
        save_jsonl(ma_path, ma_logs)

    # 3. B2 (top-k matched to multi-agent unique retrieved chunks)
    b2_path = results_dir / f"{args.split}_b2.jsonl"
    if args.skip_existing and b2_path.exists():
        print(f"Skipping B2; reusing {b2_path}")
    else:
        b2_logs = []
        for q in tqdm(questions, desc=f"B2 ({args.split})"):
            k = unique_k_map[q["id"]]
            res = b1_runner.run(q["question"], top_k=k)
            res["id"] = q["id"]
            res["type"] = q["type"]
            b2_logs.append(res)
        save_jsonl(b2_path, b2_logs)

    # 4. Optional ablations
    if args.ablations:
        for name, use_d, use_j in [("no_decomposer", False, True), ("no_judge", True, False)]:
            ab_path = results_dir / f"{args.split}_{name}.jsonl"
            if args.skip_existing and ab_path.exists():
                print(f"Skipping {name}; reusing {ab_path}")
                continue
            ab_runner = MultiAgentRAGPipeline(
                retriever=retriever, llm=llm, use_decomposer=use_d, use_judge=use_j
            )
            ab_logs = []
            for q in tqdm(questions, desc=f"{name} ({args.split})"):
                res = ab_runner.run(q["question"])
                res["id"] = q["id"]
                res["type"] = q["type"]
                ab_logs.append(res)
            save_jsonl(ab_path, ab_logs)

    print(f"Saved experiment logs for {len(questions)} {args.split} questions in {results_dir}/")


if __name__ == "__main__":
    main()
