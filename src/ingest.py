"""Download, extract, clean, and section-split arXiv PDFs from data/papers.csv."""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from tqdm import tqdm

from src.config import load_config

LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2019": "'",
    "\u2018": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
}

SECTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.\s+)?"
    r"(Abstract|Introduction|Related Work|Background|Preliminaries|Methodology|Method|Methods|"
    r"Approach|Framework|System|Architecture|Experiments|Experimental Setup|Evaluation|Results|"
    r"Results and Discussion|Discussion|Analysis|Limitations|Conclusion|Conclusions|Future Work|"
    r"Acknowledgments|Acknowledgements|References|Bibliography|Appendix)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)


def clean_text(text: str) -> str:
    """Normalize ligatures, fix hyphenated line breaks, strip page numbers/arXiv stamps, and cut references."""
    if not text:
        return ""
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKC", text)

    # Remove arXiv margin stamps and standalone page numbers
    text = re.sub(r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[[^\]]+\]\s*\d*\s*\w*\s*\d*", " ", text)
    text = re.sub(r"(?m)^\s*(?:Page\s*)?\d{1,3}\s*$", "", text)

    # Fix hyphenated line breaks: word-\nnext -> wordnext
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    text = re.sub(r"\r\n?", "\n", text)

    # Cut References / Bibliography section if present
    ref_match = re.search(r"(?mi)^\s*(?:\d+\.?\s*)?(?:References|Bibliography)\s*$", text)
    if ref_match and ref_match.start() > len(text) * 0.4:
        text = text[: ref_match.start()]

    # Collapse excessive whitespace while keeping paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(text: str, abstract: str) -> List[Tuple[str, str]]:
    """Split cleaned full text into (section_name, section_text) pairs."""
    sections: List[Tuple[str, str]] = []
    if abstract.strip():
        sections.append(("Abstract", clean_text(abstract)))

    matches = list(SECTION_RE.finditer(text))
    if not matches:
        body = clean_text(text)
        if body:
            sections.append(("Body", body))
        return sections

    for i, m in enumerate(matches):
        sec_name = m.group(1).strip().title()
        if sec_name.lower() in {"references", "bibliography"}:
            break
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sec_body = clean_text(text[start:end])
        if sec_name.lower() == "abstract" and abstract.strip():
            continue
        if len(sec_body) >= 80:
            sections.append((sec_name, sec_body))

    if len(sections) <= 1 and len(text) > 500:
        sections.append(("Body", clean_text(text)))
    return sections


def download_pdf(url: str, dest: Path, timeout: int = 30) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "AI506-MultiAgent-RAG/1.0 (academic research)"}
    for attempt in range(2):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                dest.write_bytes(r.content)
                return True
        except Exception:
            pass
        time.sleep(1.0 * (attempt + 1))
    return False


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text using PyMuPDF (fitz) if available, else pypdf."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(pdf_path))
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n".join(pages)
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)


def ingest(limit: int | None = None, abstracts_only: bool = False, delay: float = 0.5) -> Dict[str, int]:
    cfg = load_config()
    papers_csv = Path(cfg["corpus"]["papers_csv"])
    papers_dir = Path(cfg["corpus"]["papers_dir"])
    clean_jsonl = Path(cfg["corpus"]["clean_jsonl"])
    clean_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with open(papers_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]

    stats = {"papers": 0, "pdf_ok": 0, "abstract_fallback": 0, "sections": 0}
    with open(clean_jsonl, "w", encoding="utf-8") as out_f:
        for row in tqdm(rows, desc="Ingesting papers"):
            pid = row["paper_id"].strip()
            title = row["title"].strip()
            abstract = row.get("abstract", "").strip()
            pdf_url = row.get("pdf_url", "").strip()
            stats["papers"] += 1

            raw_text = ""
            source = "abstract_only"
            if not abstracts_only and pdf_url:
                pdf_path = papers_dir / f"{pid}.pdf"
                if download_pdf(pdf_url, pdf_path):
                    try:
                        raw_text = extract_pdf_text(pdf_path)
                        if len(raw_text.strip()) > 300:
                            source = "pdf"
                            stats["pdf_ok"] += 1
                    except Exception:
                        raw_text = ""
                    time.sleep(delay)

            if source != "pdf":
                stats["abstract_fallback"] += 1
                sections = [("Abstract", clean_text(abstract))] if abstract else []
            else:
                sections = split_sections(clean_text(raw_text), abstract)

            for sec_name, sec_text in sections:
                rec = {
                    "paper_id": pid,
                    "title": title,
                    "section": sec_name,
                    "source": source,
                    "text": sec_text,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["sections"] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and clean arXiv papers.")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N papers.")
    parser.add_argument("--abstracts-only", action="store_true", help="Skip PDF download and use abstracts only.")
    parser.add_argument("--delay", type=float, default=0.3, help="Polite delay (seconds) between PDF downloads.")
    args = parser.parse_args()
    stats = ingest(limit=args.limit, abstracts_only=args.abstracts_only, delay=args.delay)
    print("Ingestion complete:", json.dumps(stats))


if __name__ == "__main__":
    main()
