"""Four-agent definitions, Pydantic structured messages, adaptive Judge threshold, and citation verifier."""
from __future__ import annotations

import json
import math
import re
from statistics import mean, pstdev
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from src.llm import LLMClient


# ---------- Structured Agent Messages ----------
class DecomposerMessage(BaseModel):
    split: bool
    sub_questions: List[str]
    parse_fallback: bool = False


class GeneratorMessage(BaseModel):
    sub_question: str
    chunk_id: str
    answer: str  # "NONE" if passage does not help
    evidence_span: str = ""


class JudgeMessage(BaseModel):
    chunk_id: str
    score: float
    scoring_method: str
    keep: bool


class FeedbackMessage(BaseModel):
    sub_question: str
    reformulated_query: str


class CitationRecord(BaseModel):
    evidence_id: str
    chunk_id: str
    paper_id: str
    section: str
    sentence: str
    matched_sentence: str
    start_offset: int
    end_offset: int


class AnswerMessage(BaseModel):
    answer_text: str
    citations: List[CitationRecord] = Field(default_factory=list)
    unverified_citations: List[str] = Field(default_factory=list)
    uncited_sentences: List[str] = Field(default_factory=list)
    status: Literal["answered", "partial", "insufficient"]


# ---------- Adaptive Threshold (MAIN-RAG / SQuAI) ----------
def kept_ids(scored: List[Tuple[str, float]], n: float = 0.5) -> List[str]:
    """Keep chunks with score >= mean(vals) - n * pstdev(vals), ignoring non-finite scores."""
    vals = [s for _, s in scored if math.isfinite(s)]
    if not vals:
        return []
    bar = mean(vals) - n * pstdev(vals)
    return [cid for cid, s in scored if math.isfinite(s) and s >= bar]


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start() :])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _as_text(s: Any) -> str:
    if isinstance(s, dict):
        s = s.get("question") or s.get("sub_question") or next(
            (v for v in s.values() if isinstance(v, str)), ""
        )
    return str(s).strip()


# ---------- Agent 1: Decomposer ----------
class DecomposerAgent:
    def __init__(self, llm: LLMClient, max_sub_questions: int = 3) -> None:
        self.llm = llm
        self.max_sub_questions = max_sub_questions

    def run(self, question: str) -> DecomposerMessage:
        prompt = (
            "You are a scientific question decomposer. Decide whether the question below compares multiple DIFFERENT papers/methods "
            "that need separate retrieval.\n"
            "Rules:\n"
            "1. If it asks about a SINGLE paper or SINGLE named method (even if it asks two aspects of that same paper/method), set split=false and keep it as 1 question.\n"
            f"2. ONLY set split=true if it compares/contrasts multiple DIFFERENT papers/methods OR spans 2+ distinct topics; split into at most {self.max_sub_questions} self-contained factual sub-questions (one per paper/method, NOT 'Compare A and B').\n"
            'Return ONLY valid JSON with plain string sub-questions: {"split": true/false, "sub_questions": ["..."]}.\n'
            'Example: {"split": true, "sub_questions": ["What is X?", "How does Y work?"]}\n\n'
            f"Question: {question}"
        )
        raw = self.llm.generate(prompt, max_tokens=220)
        data = _extract_json(raw)
        if not data or not isinstance(data.get("sub_questions"), list) or not data["sub_questions"]:
            return DecomposerMessage(split=False, sub_questions=[question], parse_fallback=True)
        subs = [t for t in (_as_text(s) for s in data["sub_questions"]) if t][: self.max_sub_questions]
        if not subs:
            return DecomposerMessage(split=False, sub_questions=[question], parse_fallback=True)
        return DecomposerMessage(split=len(subs) > 1, sub_questions=subs, parse_fallback=False)


# ---------- Agent 2: Generator (Q-A-E per passage) ----------
class GeneratorAgent:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    @staticmethod
    def _build_prompt(sub_question: str, chunk: Dict[str, Any]) -> str:
        return (
            "Extract any relevant facts, mechanisms, definitions, datasets, metrics, or partial clues from the given passage "
            "that help answer the question or describe the named paper/method. "
            "Do NOT output \"NONE\" just because the passage only covers part of the question; "
            "output answer \"NONE\" ONLY if the passage is about a completely different paper, method, or topic.\n"
            'Return ONLY valid JSON: {"answer": "...", "evidence_span": "exact quote from passage or empty"}.\n\n'
            f"Question: {sub_question}\n"
            f"Paper: {chunk['paper_id']} | {chunk['title']} ({chunk['section']})\n"
            f"Passage: {chunk['text']}"
        )

    @staticmethod
    def _parse_response(sub_question: str, chunk: Dict[str, Any], raw: str) -> GeneratorMessage:
        data = _extract_json(raw)
        if data and "answer" in data:
            ans = str(data["answer"]).strip()
            span = str(data.get("evidence_span", "")).strip()
        else:
            m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
            ans = (m.group(1) if m else raw).strip() or "NONE"
            span = ""
        if ans.upper() == "NONE" or ans.lower() in {"insufficient evidence", "insufficient", "n/a", "not mentioned"}:
            ans = "NONE"
            span = ""
        else:
            norm_chunk = re.sub(r"\s+", " ", chunk["text"]).lower()
            norm_span = re.sub(r"\s+", " ", span).lower()
            if not norm_span or norm_span not in norm_chunk:
                span, _, _ = _best_matching_sentence(ans, chunk["text"])
        return GeneratorMessage(
            sub_question=sub_question,
            chunk_id=chunk["chunk_id"],
            answer=ans,
            evidence_span=span,
        )

    def run(self, sub_question: str, chunk: Dict[str, Any]) -> GeneratorMessage:
        raw = self.llm.generate(self._build_prompt(sub_question, chunk), max_tokens=220)
        return self._parse_response(sub_question, chunk, raw)

    def run_many(self, sub_question: str, chunks: List[Dict[str, Any]]) -> List[GeneratorMessage]:
        prompts = [self._build_prompt(sub_question, c) for c in chunks]
        raws = self.llm.generate_batch(prompts, max_tokens=220)
        return [self._parse_response(sub_question, c, r) for c, r in zip(chunks, raws)]


# ---------- Agent 3: Judge + 1-shot Feedback ----------
class JudgeAgent:
    def __init__(self, llm: LLMClient, n: float = 0.5, floor: float = -6.0, min_keep: int = 2) -> None:
        self.llm = llm
        self.n = n
        self.floor = floor
        self.min_keep = min_keep

    @staticmethod
    def _build_prompt(gen: GeneratorMessage, chunk: Dict[str, Any]) -> str:
        return (
            "Is the passage from the relevant paper/method for the sub-question and does it support the candidate answer "
            "(even partially)? Answer Yes if it provides grounded facts for the target method/paper; "
            "answer No if it is from a different paper/method or lacks grounded support. "
            "Answer with Yes or No.\n\n"
            f"Sub-question: {gen.sub_question}\n"
            f"Candidate answer: {gen.answer}\n"
            f"Passage: {chunk['text']}"
        )

    def score_triplet(self, gen: GeneratorMessage, chunk: Dict[str, Any]) -> Tuple[float, str]:
        if gen.answer == "NONE":
            return -10.0, "auto_none"
        return self.llm.yes_no_score(self._build_prompt(gen, chunk))

    def filter_batch(self, items: List[Tuple[GeneratorMessage, Dict[str, Any]]]) -> List[JudgeMessage]:
        scored_pairs: List[Tuple[str, float]] = []
        raw_methods: Dict[str, str] = {}

        non_none_indices = [i for i, (g, _) in enumerate(items) if g.answer != "NONE"]
        prompts = [self._build_prompt(items[i][0], items[i][1]) for i in non_none_indices]
        batch_scores = self.llm.yes_no_score_batch(prompts) if prompts else []
        score_map = {idx: res for idx, res in zip(non_none_indices, batch_scores)}

        for i, (gen, _) in enumerate(items):
            if i in score_map:
                score, method = score_map[i]
            else:
                score, method = -10.0, "auto_none"
            scored_pairs.append((gen.chunk_id, score))
            raw_methods[gen.chunk_id] = method

        valid_pairs = [(cid, s) for (cid, s), (g, _) in zip(scored_pairs, items) if g.answer != "NONE" and s > self.floor]
        keep_set = set(kept_ids(valid_pairs, n=self.n)) if valid_pairs else set()
        if valid_pairs and len(keep_set) < self.min_keep:
            top = sorted(valid_pairs, key=lambda x: x[1], reverse=True)[: self.min_keep]
            keep_set |= {cid for cid, _ in top}

        return [
            JudgeMessage(
                chunk_id=cid,
                score=round(s, 4),
                scoring_method=raw_methods[cid],
                keep=(cid in keep_set),
            )
            for cid, s in scored_pairs
        ]

    def rewrite_query(self, sub_question: str) -> FeedbackMessage:
        prompt = (
            "No relevant grounded passages were found for the sub-question below. "
            "Rewrite it into a concise search query with alternative technical keywords or paper terms to improve retrieval. "
            "Return ONLY the rewritten search query.\n\n"
            f"Sub-question: {sub_question}"
        )
        rewritten = self.llm.generate(prompt, max_tokens=64).strip().strip('"')
        return FeedbackMessage(sub_question=sub_question, reformulated_query=rewritten or sub_question)


# ---------- Agent 4: Answer Generator + Code Citation Verifier ----------
def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _best_matching_sentence(answer_sent: str, chunk_text: str) -> Tuple[str, int, int]:
    sent_words = set(re.findall(r"[a-z0-9]{3,}", answer_sent.lower()))
    best_sent = chunk_text[:180]
    best_score = -1.0
    best_start = 0
    best_end = min(len(chunk_text), 180)
    cursor = 0
    for s in split_sentences(chunk_text):
        idx = chunk_text.find(s, cursor)
        if idx == -1:
            idx = chunk_text.find(s)
        sw = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
        overlap = len(sent_words & sw) / max(1, len(sent_words | sw))
        if overlap > best_score:
            best_score = overlap
            best_sent = s
            best_start = max(0, idx)
            best_end = best_start + len(s)
        if idx != -1:
            cursor = idx + len(s)
    return best_sent, best_start, best_end


def verify_citations(answer_text: str, evidence_map: Dict[str, Dict[str, Any]]) -> Tuple[List[CitationRecord], List[str], List[str]]:
    citations: List[CitationRecord] = []
    unverified: List[str] = []
    uncited: List[str] = []

    if answer_text.strip().lower().startswith("insufficient evidence"):
        return citations, unverified, uncited

    for sent in split_sentences(answer_text):
        found_ids = re.findall(r"\[(E\d+)\]", sent)
        if not found_ids:
            uncited.append(sent)
            continue
        for eid in found_ids:
            if eid not in evidence_map:
                unverified.append(eid)
                continue
            chunk = evidence_map[eid]
            matched_sent, rel_start, rel_end = _best_matching_sentence(sent, chunk["text"])
            citations.append(
                CitationRecord(
                    evidence_id=eid,
                    chunk_id=chunk["chunk_id"],
                    paper_id=chunk["paper_id"],
                    section=chunk["section"],
                    sentence=sent,
                    matched_sentence=matched_sent,
                    start_offset=int(chunk["start_offset"]) + rel_start,
                    end_offset=int(chunk["start_offset"]) + rel_end,
                )
            )
    return citations, sorted(set(unverified)), uncited


def _repair_citations(answer_text: str, evidence_map: Dict[str, Dict[str, Any]]) -> str:
    """Remove invalid [E#] tags and attach best-matching [E#] to uncited grounded sentences."""
    if not answer_text or answer_text.strip().lower().startswith("insufficient evidence"):
        return answer_text

    valid_ids = set(evidence_map.keys())
    repaired_sents: List[str] = []
    for sent in split_sentences(answer_text):
        cleaned = re.sub(r"\[(E\d+)\]", lambda m: m.group(0) if m.group(1) in valid_ids else "", sent)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if not cleaned:
            continue
        if re.search(r"\[(E\d+)\]", cleaned):
            repaired_sents.append(cleaned)
            continue

        sw = {w for w in re.findall(r"[a-z0-9]{4,}", cleaned.lower())}
        best_eid: Optional[str] = None
        best_cov = 0.0
        for eid, chunk in evidence_map.items():
            matched_sent, _, _ = _best_matching_sentence(cleaned, chunk["text"])
            mw = {w for w in re.findall(r"[a-z0-9]{4,}", matched_sent.lower())}
            cov = (len(sw & mw) / len(sw)) if sw else 0.0
            if cov > best_cov:
                best_cov = cov
                best_eid = eid
        if best_eid and best_cov >= 0.25:
            m_end = re.search(r"([.!?]+)$", cleaned)
            if m_end:
                cleaned = f"{cleaned[:m_end.start()].rstrip()} [{best_eid}]{m_end.group(1)}"
            else:
                cleaned = f"{cleaned} [{best_eid}]."
        repaired_sents.append(cleaned)
    return " ".join(repaired_sents) if repaired_sents else answer_text


def build_answer_prompt(
    question: str,
    ev_lines: List[str],
    missing_note: str = "",
    allow_insufficient: bool = True,
) -> str:
    """Shared answer prompt used by both Multi-Agent RAG and Single-Agent baselines."""
    abstention_rule = (
        "6. If NONE of the passages contain information relevant to the question, reply exactly: insufficient evidence\n"
        if allow_insufficient
        else "6. The passages below have already been verified as relevant. Do NOT reply 'insufficient evidence'; answer every supported part using [E#] citations.\n"
    )
    return (
        "Write a thorough, factual answer to the question using ONLY the numbered passages below.\n"
        "Rules:\n"
        "1. Every factual sentence MUST end with inline citations such as [E1] or [E1][E2].\n"
        "2. Cite ONLY passages that directly support the sentence, and do NOT copy the '[E#] (Paper ...)' header.\n"
        "3. Include all relevant specific numbers, percentages, dataset names, model names, and named components/steps from the passages.\n"
        "4. Never invent numbers, datasets, or claims not in the passages.\n"
        "5. Do NOT add a concluding summary.\n"
        f"{abstention_rule}"
        "7. If the passages answer only part of the question, answer the supported part and state which part is not supported.\n"
        f"{missing_note}\n\n"
        f"Question: {question}\n\n"
        "Passages:\n" + "\n".join(ev_lines)
    )


class AnswerGeneratorAgent:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def run(
        self,
        question: str,
        kept_passages: List[Dict[str, Any]],
        missing_subquestions: List[str],
        max_tokens: int = 512,
    ) -> AnswerMessage:
        if not kept_passages:
            return AnswerMessage(answer_text="insufficient evidence", status="insufficient")

        evidence_map: Dict[str, Dict[str, Any]] = {}
        ev_lines: List[str] = []
        sub_qs_seen: List[str] = []
        for idx, p in enumerate(kept_passages, 1):
            eid = f"E{idx}"
            evidence_map[eid] = p
            sq = p.get("sub_question", "")
            if sq and sq not in sub_qs_seen:
                sub_qs_seen.append(sq)
            ext = p.get("extracted_answer", "")
            ext_line = f" | Key fact: {ext}" if ext and ext != "NONE" else ""
            ev_lines.append(
                f"[{eid}] (Paper {p['paper_id']}, {p['section']}) "
                f"Sub-question: {sq}{ext_line} | Passage: {p['text']}"
            )

        notes: List[str] = []
        if len(sub_qs_seen) > 1:
            numbered = "\n".join(f"  {i}. {s}" for i, s in enumerate(sub_qs_seen, 1))
            notes.append(
                f"IMPORTANT: You MUST explicitly answer ALL {len(sub_qs_seen)} sub-questions below "
                f"with [E#] citations—do NOT omit any sub-question:\n{numbered}"
            )
        if missing_subquestions:
            notes.append(
                f"Note: No evidence was found for these sub-questions: {'; '.join(missing_subquestions)}. "
                "Answer only the supported parts and explicitly name the missing part(s)."
            )
        missing_note = ("\n" + "\n".join(notes)) if notes else ""

        prompt = build_answer_prompt(question, ev_lines, missing_note, allow_insufficient=False)
        raw_answer = self.llm.generate(prompt, max_tokens=max_tokens).strip()
        answer_text = _repair_citations(raw_answer, evidence_map)
        citations, unverified, uncited = verify_citations(answer_text, evidence_map)

        if answer_text.lower().startswith("insufficient evidence"):
            status: Literal["answered", "partial", "insufficient"] = "insufficient"
        elif missing_subquestions:
            status = "partial"
        else:
            status = "answered"

        return AnswerMessage(
            answer_text=answer_text,
            citations=citations,
            unverified_citations=unverified,
            uncited_sentences=uncited,
            status=status,
        )
