"""Blinded human evaluation export and summarization for RAG outputs."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from src.config import load_config


def _load_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return {rec["id"]: rec for rec in (json.loads(line) for line in f if line.strip())}


def _format_evidence(rec: Dict[str, Any], max_chars: int = 350) -> str:
    """Format kept/retrieved passages as [E#] snippets for human faithfulness checks."""
    passages = rec.get("kept_passages") or rec.get("retrieved_passages") or []
    lines: List[str] = []
    for idx, p in enumerate(passages, 1):
        txt = (p.get("text") or "").replace("\n", " ").strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars].rstrip() + "..."
        lines.append(f"[E{idx}] ({p.get('paper_id', '')}, {p.get('section', '')}): {txt}")
    return "\n".join(lines)


def export_sheet(
    split: str,
    systems: List[str],
    per_type: int,
    seed: int,
    out_csv: Path,
    key_path: Path,
) -> None:
    cfg = load_config()
    results_dir = Path(cfg["evaluation"]["results_dir"])
    with open(cfg["corpus"]["questions_csv"], encoding="utf-8") as f:
        q_rows = [r for r in csv.DictReader(f) if r["split"] == split]

    sys_logs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for s in systems:
        p = results_dir / f"{split}_{s}.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"Missing experiment log: {p}")
        sys_logs[s] = _load_jsonl_map(p)

    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in q_rows:
        if all(r["id"] in sys_logs[s] for s in systems):
            by_type[r["type"]].append(r)

    sampled: List[Dict[str, str]] = []
    for qtype in sorted(by_type.keys()):
        pool = list(by_type[qtype])
        rng.shuffle(pool)
        sampled.extend(pool[:per_type])

    aliases = [f"System_{chr(65 + i)}" for i in range(len(systems))]
    key_map: Dict[str, Dict[str, Any]] = {}
    sheet_rows: List[Dict[str, str]] = []

    for q in sampled:
        qid = q["id"]
        shuffled = list(systems)
        rng.shuffle(shuffled)
        for alias, sys_name in zip(aliases, shuffled):
            item_id = f"{qid}__{alias}"
            rec = sys_logs[sys_name][qid]
            key_map[item_id] = {"question_id": qid, "type": q["type"], "system": sys_name}
            sheet_rows.append(
                {
                    "item_id": item_id,
                    "question_id": qid,
                    "type": q["type"],
                    "system_alias": alias,
                    "question": q["question"],
                    "gold_answer": q["answer"],
                    "key_facts": q["key_facts"],
                    "model_answer": rec["answer"]["answer_text"],
                    "cited_passages": _format_evidence(rec),
                    "correctness_0_1_2": "",
                    "faithfulness_0_1": "",
                    "citation_ok_0_1": "",
                    "notes": "",
                }
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(sheet_rows[0].keys()) if sheet_rows else []
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sheet_rows)

    key_path.parent.mkdir(parents=True, exist_ok=True)
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key_map, f, indent=2)

    print(f"Exported {len(sheet_rows)} blinded rows ({len(sampled)} questions x {len(systems)} systems) to {out_csv}")
    print(f"Saved blinding key to {key_path}")


def _cohens_kappa(a: List[int], b: List[int]) -> Optional[float]:
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    labels = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(lbl) / n) * (b.count(lbl) / n) for lbl in labels)
    if pe >= 1.0:
        return 1.0
    return round((po - pe) / (1.0 - pe), 3)


def _parse_int(val: str, lo: int, hi: int, col: str, item_id: str) -> int:
    try:
        num = int(float(val.strip()))
    except Exception as exc:
        raise ValueError(f"Invalid {col}='{val}' for {item_id}; expected integer in [{lo}, {hi}].") from exc
    if not (lo <= num <= hi):
        raise ValueError(f"Out-of-range {col}={num} for {item_id}; expected [{lo}, {hi}].")
    return num


def summarize_sheet(
    sheet_path: Path,
    key_path: Path,
    out_csv: Path,
    sheet2_path: Optional[Path] = None,
) -> None:
    with open(key_path, encoding="utf-8") as f:
        key_map = json.load(f)
    with open(sheet_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    buckets: Dict[Tuple[str, str], List[Tuple[int, int, int]]] = defaultdict(list)
    rater1_corr: Dict[str, int] = {}
    rater1_faith: Dict[str, int] = {}

    for r in rows:
        item_id = r["item_id"]
        if item_id not in key_map:
            continue
        if not r["correctness_0_1_2"].strip():
            continue
        c = _parse_int(r["correctness_0_1_2"], 0, 2, "correctness_0_1_2", item_id)
        fa = _parse_int(r["faithfulness_0_1"], 0, 1, "faithfulness_0_1", item_id)
        ci = _parse_int(r["citation_ok_0_1"], 0, 1, "citation_ok_0_1", item_id)

        meta = key_map[item_id]
        sys_name, qtype = meta["system"], meta["type"]
        buckets[(sys_name, "ALL")].append((c, fa, ci))
        buckets[(sys_name, qtype)].append((c, fa, ci))
        rater1_corr[item_id] = c
        rater1_faith[item_id] = fa

    if not buckets:
        raise RuntimeError(f"No annotated rows found in {sheet_path}.")

    summary_rows: List[Dict[str, Any]] = []
    for (sys_name, group), vals in sorted(buckets.items()):
        n = len(vals)
        full = sum(1 for c, _, _ in vals if c == 2)
        summary_rows.append(
            {
                "system": sys_name,
                "group": group,
                "n": n,
                "correct_2_count": f"{full}/{n}",
                "correct_pct": round(100.0 * full / n, 1),
                "mean_correctness_0_2": round(mean(c for c, _, _ in vals), 3),
                "mean_faithfulness": round(mean(fa for _, fa, _ in vals), 3),
                "mean_citation_ok": round(mean(ci for _, _, ci in vals), 3),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== HUMAN EVALUATION (group=ALL) ===")
    print("| System | N | Correct (2/2) | Mean Rubric (0-2) | Faithfulness | Citation OK |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in summary_rows:
        if r["group"] == "ALL":
            print(
                f"| {r['system']} | {r['n']} | {r['correct_2_count']} ({r['correct_pct']}%) | "
                f"{r['mean_correctness_0_2']} | {r['mean_faithfulness']} | {r['mean_citation_ok']} |"
            )

    if sheet2_path and sheet2_path.exists():
        with open(sheet2_path, encoding="utf-8") as f:
            rows2 = list(csv.DictReader(f))
        c1, c2, f1, f2 = [], [], [], []
        for r in rows2:
            iid = r["item_id"]
            if iid in rater1_corr and r["correctness_0_1_2"].strip():
                c1.append(rater1_corr[iid])
                c2.append(_parse_int(r["correctness_0_1_2"], 0, 2, "correctness_0_1_2", iid))
                f1.append(rater1_faith[iid])
                f2.append(_parse_int(r["faithfulness_0_1"], 0, 1, "faithfulness_0_1", iid))
        print(
            f"\nInter-annotator Cohen's kappa (n={len(c1)}): "
            f"correctness={_cohens_kappa(c1, c2)}, faithfulness={_cohens_kappa(f1, f2)}"
        )

    print(f"\nWrote {len(summary_rows)} rows to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Blinded human evaluation export and summary.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export a blinded CSV sheet for human scoring.")
    p_exp.add_argument("--split", choices=["tune", "test"], default="test")
    p_exp.add_argument("--systems", default="b1,b2,multi_agent")
    p_exp.add_argument("--per-type", type=int, default=4, help="Questions sampled per type.")
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--out", default="results/human_eval_sheet.csv")
    p_exp.add_argument("--key", default="results/human_eval_key.json")

    p_sum = sub.add_parser("summarize", help="Unblind and summarize completed human evaluation CSV.")
    p_sum.add_argument("--sheet", default="results/human_eval_sheet.csv")
    p_sum.add_argument("--key", default="results/human_eval_key.json")
    p_sum.add_argument("--out", default="results/human_eval_summary.csv")
    p_sum.add_argument("--sheet2", default=None, help="Optional second rater CSV for Cohen's kappa.")

    args = parser.parse_args()
    if args.cmd == "export":
        export_sheet(
            split=args.split,
            systems=[s.strip() for s in args.systems.split(",") if s.strip()],
            per_type=args.per_type,
            seed=args.seed,
            out_csv=Path(args.out),
            key_path=Path(args.key),
        )
    else:
        summarize_sheet(
            sheet_path=Path(args.sheet),
            key_path=Path(args.key),
            out_csv=Path(args.out),
            sheet2_path=Path(args.sheet2) if args.sheet2 else None,
        )


if __name__ == "__main__":
    main()
