"""Compute quality, retrieval, citation, abstention, and efficiency metrics into results/results.csv."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Set, Tuple

from src.config import load_config

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "the", "and", "for", "are", "with", "that", "this", "from", "into", "when",
    "where", "which", "using", "uses", "used", "via", "over", "across", "than",
    "only", "both", "each", "such", "more", "less", "can", "how", "what", "why",
    "its", "their", "them", "they", "has", "have", "had", "not", "but", "all",
    "any", "one", "two", "three", "four", "five", "based", "between", "through",
}


def _stem(word: str) -> str:
    """Lightweight suffix stripper so inflected forms match (e.g., regenerates/regenerate)."""
    if len(word) <= 4 or word.isdigit():
        return word
    for suf in ("izations", "ization", "ations", "ation", "ments", "ment", "ities", "ity", "ness", "ing", "ies", "ied", "ers", "ed", "es", "ly", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def content_stems(text: str) -> List[str]:
    return [_stem(t) for t in tokens(text) if len(t) >= 3 and t not in STOPWORDS]


def tokens(text: str) -> List[str]:
    return TOKEN_RE.findall((text or "").lower())


def token_f1(pred: str, ref: str) -> float:
    p_toks = tokens(pred)
    r_toks = tokens(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def is_abstained(answer_text: str) -> bool:
    low = (answer_text or "").strip().lower()
    return low.startswith("insufficient evidence") or low == "insufficient"


def _split_sents(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]


def score_correctness_0_1_2(pred: str, q_row: Dict[str, str], embedder: Any = None) -> int:
    """Automated 0/1/2 grading against key_facts using lexical stems + optional semantic similarity."""
    if q_row["answerable"] == "False":
        return 2 if is_abstained(pred) else 0
    if is_abstained(pred):
        return 0
    facts = [f.strip() for f in q_row["key_facts"].split(";") if f.strip()]
    if not facts:
        return 0

    pred_sents = _split_sents(pred)
    sem_sims: List[float] = [0.0] * len(facts)
    if embedder is not None and pred_sents:
        two_sents = [f"{pred_sents[i]} {pred_sents[i + 1]}" for i in range(len(pred_sents) - 1)]
        cand_texts = pred_sents + two_sents + [pred.strip()]
        f_vecs = embedder.encode([f"query: {f}" for f in facts], normalize_embeddings=True, show_progress_bar=False)
        p_vecs = embedder.encode([f"passage: {c}" for c in cand_texts], normalize_embeddings=True, show_progress_bar=False)
        sim_mat = f_vecs @ p_vecs.T
        sem_sims = [float(sim_mat[i].max()) for i in range(len(facts))]

    p_set = set(content_stems(pred))
    covered = 0
    for idx, f in enumerate(facts):
        f_toks = content_stems(f)
        lex_ok = bool(f_toks) and (sum(1 for t in f_toks if t in p_set) / len(f_toks)) >= 0.45
        sem_ok = sem_sims[idx] >= 0.78
        if lex_ok or sem_ok:
            covered += 1
    ratio = covered / len(facts)
    if ratio >= 0.7:
        return 2
    if ratio >= 0.35:
        return 1
    return 0


def paper_id_from_chunk(chunk_id: str) -> str:
    return chunk_id.split("__")[0]


def evaluate_system(
    logs: List[Dict[str, Any]],
    q_map: Dict[str, Dict[str, str]],
    embedder: Any = None,
) -> List[Dict[str, Any]]:
    rows_out: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in logs:
        grouped["ALL"].append(rec)
        grouped[rec["type"]].append(rec)

    for group_name, items in grouped.items():
        corr_scores: List[int] = []
        f1_scores: List[float] = []
        faith_scores: List[float] = []
        p_at_k: List[float] = []
        r_at_k: List[float] = []
        r_at_5: List[float] = []
        r_at_20: List[float] = []
        pre_judge_r: List[float] = []
        cit_correct: List[float] = []
        unans_total = 0
        unans_abstained = 0
        ans_total = 0
        ans_wrong_abstained = 0
        secs: List[float] = []
        calls: List[int] = []
        toks: List[int] = []

        for rec in items:
            q = q_map[rec["id"]]
            ans_obj = rec["answer"]
            ans_text = ans_obj["answer_text"]
            abstained = is_abstained(ans_text)

            corr_scores.append(score_correctness_0_1_2(ans_text, q, embedder=embedder))
            f1_scores.append(token_f1(ans_text, q["answer"]))

            if q["answerable"] == "False":
                unans_total += 1
                if abstained:
                    unans_abstained += 1
            else:
                ans_total += 1
                if abstained:
                    ans_wrong_abstained += 1

            # Retrieval P@k / R@k at paper level
            gold_papers: Set[str] = {p.strip() for p in q["relevant_paper_ids"].split(";") if p.strip()}
            if "kept_chunk_ids" in rec:
                eval_chunks = rec["kept_chunk_ids"]
                pre_chunks = rec.get("retrieved_unique_chunk_ids", [])
            else:
                eval_chunks = rec.get("retrieved_chunk_ids", [])
                pre_chunks = eval_chunks

            if gold_papers:
                ret_papers = [paper_id_from_chunk(cid) for cid in eval_chunks]
                if ret_papers:
                    p_at_k.append(sum(1 for p in ret_papers if p in gold_papers) / len(ret_papers))
                else:
                    p_at_k.append(0.0)
                r_at_k.append(len(set(ret_papers) & gold_papers) / len(gold_papers))

                pre_papers = {paper_id_from_chunk(cid) for cid in pre_chunks}
                pre_judge_r.append(len(pre_papers & gold_papers) / len(gold_papers))

                top5_papers = {paper_id_from_chunk(cid) for cid in pre_chunks[:5]}
                r_at_5.append(len(top5_papers & gold_papers) / len(gold_papers))

                top20_chunks = rec.get("retrieved_top20_chunk_ids") or pre_chunks[:20]
                top20_papers = {paper_id_from_chunk(cid) for cid in top20_chunks[:20]}
                r_at_20.append(len(top20_papers & gold_papers) / len(gold_papers))

            # Citation correctness & lexical faithfulness proxy
            cits = ans_obj.get("citations", [])
            uncited = ans_obj.get("uncited_sentences", [])
            unver = ans_obj.get("unverified_citations", [])
            if cits:
                supported = 0
                for c in cits:
                    sw = {w for w in tokens(c["sentence"]) if len(w) >= 4}
                    mw = {w for w in tokens(c["matched_sentence"]) if len(w) >= 4}
                    if sw and (len(sw & mw) / len(sw)) >= 0.25:
                        supported += 1
                cit_correct.append(supported / (len(cits) + len(unver)))
                faith_scores.append(supported / (len(cits) + len(uncited) + len(unver)))
            elif abstained:
                faith_scores.append(1.0)
            else:
                faith_scores.append(0.0)

            usage = rec.get("usage", {})
            secs.append(float(usage.get("wall_seconds", usage.get("seconds", 0.0))))
            calls.append(int(usage.get("calls", 0)))
            toks.append(int(usage.get("total_tokens", 0)))

        n = len(items)
        full_correct = sum(1 for c in corr_scores if c == 2)
        rows_out.append(
            {
                "group": group_name,
                "n": n,
                "correct_2_count": f"{full_correct}/{n}",
                "correct_pct": round(100.0 * full_correct / n, 1) if n else 0.0,
                "mean_rubric_0_2": round(mean(corr_scores), 3) if corr_scores else 0.0,
                "mean_token_f1": round(mean(f1_scores), 3) if f1_scores else 0.0,
                "mean_faithfulness": round(mean(faith_scores), 3) if faith_scores else 0.0,
                "precision_at_k": round(mean(p_at_k), 3) if p_at_k else 0.0,
                "recall_at_k": round(mean(r_at_k), 3) if r_at_k else 0.0,
                "recall_at_5": round(mean(r_at_5), 3) if r_at_5 else 0.0,
                "recall_at_20": round(mean(r_at_20), 3) if r_at_20 else 0.0,
                "pre_judge_recall": round(mean(pre_judge_r), 3) if pre_judge_r else 0.0,
                "citation_correctness": round(mean(cit_correct), 3) if cit_correct else 0.0,
                "unans_abstain_rate": round(unans_abstained / unans_total, 3) if unans_total else None,
                "ans_wrong_abstain_rate": round(ans_wrong_abstained / ans_total, 3) if ans_total else None,
                "mean_seconds": round(mean(secs), 2) if secs else 0.0,
                "mean_calls": round(mean(calls), 2) if calls else 0.0,
                "mean_tokens": round(mean(toks), 1) if toks else 0.0,
            }
        )
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved experiment JSONL logs.")
    parser.add_argument("--split", choices=["tune", "test"], default="test")
    args = parser.parse_args()

    cfg = load_config()
    with open(cfg["corpus"]["questions_csv"], encoding="utf-8") as f:
        q_map = {r["id"]: r for r in csv.DictReader(f)}

    embedder = None
    try:
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(cfg["embedding"]["model_name"])
    except Exception:
        embedder = None

    results_dir = Path(cfg["evaluation"]["results_dir"])
    all_rows: List[Dict[str, Any]] = []
    for sys_name in ["b1", "multi_agent", "b2", "no_decomposer", "no_judge"]:
        log_path = results_dir / f"{args.split}_{sys_name}.jsonl"
        if not log_path.exists():
            continue
        with open(log_path, encoding="utf-8") as f:
            logs = [json.loads(line) for line in f if line.strip()]
        for row in evaluate_system(logs, q_map, embedder=embedder):
            row["split"] = args.split
            row["system"] = sys_name
            all_rows.append(row)

    if not all_rows:
        raise RuntimeError(f"No experiment logs found in {results_dir} for split={args.split}")

    out_csv = Path(cfg["evaluation"]["results_csv"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split", "system", "group", "n", "correct_2_count", "correct_pct",
        "mean_rubric_0_2", "mean_token_f1", "mean_faithfulness",
        "precision_at_k", "recall_at_k", "recall_at_5", "recall_at_20", "pre_judge_recall",
        "citation_correctness", "unans_abstain_rate", "ans_wrong_abstain_rate",
        "mean_seconds", "mean_calls", "mean_tokens",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote {len(all_rows)} summary rows to {out_csv}")


if __name__ == "__main__":
    main()
