"""Section-aware sentence-boundary chunking (~900 chars, 150 overlap) with offsets."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

from src.config import load_config

SENT_END_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_section(text: str, chunk_size: int = 900, overlap: int = 150, min_chars: int = 120) -> List[Dict]:
    """Split section text into overlapping windows, breaking at sentence ends when possible."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [{"start_offset": 0, "end_offset": len(text), "text": text}]

    chunks: List[Dict] = []
    n = len(text)
    start = 0
    while start < n:
        target_end = min(n, start + chunk_size)
        end = target_end
        if target_end < n:
            # Look backward up to 220 chars for a sentence boundary
            window = text[max(start + min_chars, target_end - 220) : target_end]
            matches = list(SENT_END_RE.finditer(window))
            if matches:
                end = max(start + min_chars, target_end - 220) + matches[-1].start()
            else:
                # Fallback to last whitespace
                sp = text.rfind(" ", start + min_chars, target_end)
                if sp != -1:
                    end = sp

        chunk_str = text[start:end].strip()
        if len(chunk_str) >= min_chars or not chunks:
            chunks.append({"start_offset": start, "end_offset": end, "text": chunk_str})

        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        # Snap next_start forward to word boundary
        if next_start < n and text[next_start - 1] != " ":
            sp = text.find(" ", next_start)
            if sp != -1 and sp < end:
                next_start = sp + 1
        start = next_start

    return chunks


def build_chunks() -> int:
    cfg = load_config()
    clean_jsonl = Path(cfg["corpus"]["clean_jsonl"])
    chunks_jsonl = Path(cfg["corpus"]["chunks_jsonl"])
    chunk_size = int(cfg["chunking"]["chunk_size"])
    overlap = int(cfg["chunking"]["chunk_overlap"])
    min_chars = int(cfg["chunking"]["min_chunk_chars"])

    chunks_jsonl.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    seen_counts: Dict[str, int] = {}
    with open(clean_jsonl, encoding="utf-8") as in_f, open(chunks_jsonl, "w", encoding="utf-8") as out_f:
        for line in in_f:
            sec = json.loads(line)
            pid = sec["paper_id"]
            sec_slug = re.sub(r"[^A-Za-z0-9]+", "_", sec["section"]).strip("_") or "Section"
            key = f"{pid}__{sec_slug}"
            windows = chunk_section(sec["text"], chunk_size=chunk_size, overlap=overlap, min_chars=min_chars)
            for w in windows:
                idx = seen_counts.get(key, 0)
                seen_counts[key] = idx + 1
                rec = {
                    "chunk_id": f"{key}__{idx:03d}",
                    "paper_id": pid,
                    "title": sec["title"],
                    "section": sec["section"],
                    "start_offset": w["start_offset"],
                    "end_offset": w["end_offset"],
                    "text": w["text"],
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1
    return total


def main() -> None:
    total = build_chunks()
    print(f"Wrote {total} chunks to data/chunks.jsonl")


if __name__ == "__main__":
    main()
