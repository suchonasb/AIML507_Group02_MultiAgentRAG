"""Format results/results.csv into readable Markdown tables by system and question type."""
from __future__ import annotations

import csv
from pathlib import Path

from src.config import load_config


def main() -> None:
    cfg = load_config()
    csv_path = Path(cfg["evaluation"]["results_csv"])
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("\n=== OVERALL RESULTS (group=ALL) ===")
    header = "| System | N | Correct (2/2) | Rubric (0-2) | Token F1 | Faithfulness | P@k | R@k | R@5 | R@20 | Cit. Corr. | Sec/q | Calls/q | Tokens/q |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for r in rows:
        if r["group"] == "ALL":
            print(
                f"| {r['system']} | {r['n']} | {r['correct_2_count']} ({r['correct_pct']}%) | "
                f"{r['mean_rubric_0_2']} | {r['mean_token_f1']} | {r['mean_faithfulness']} | "
                f"{r['precision_at_k']} | {r['recall_at_k']} | "
                f"{r.get('recall_at_5', '-')} | {r.get('recall_at_20', '-')} | {r['citation_correctness']} | "
                f"{r['mean_seconds']} | {r['mean_calls']} | {r['mean_tokens']} |"
            )

    print("\n=== BY QUESTION TYPE ===")
    print("| System | Type | N | Correct (2/2) | Token F1 | Faithfulness | P@k | R@k | R@5 | R@20 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["group"] != "ALL":
            print(
                f"| {r['system']} | {r['group']} | {r['n']} | "
                f"{r['correct_2_count']} ({r['correct_pct']}%) | {r['mean_token_f1']} | "
                f"{r['mean_faithfulness']} | {r['precision_at_k']} | {r['recall_at_k']} | "
                f"{r.get('recall_at_5', '-')} | {r.get('recall_at_20', '-')} |"
            )


if __name__ == "__main__":
    main()
