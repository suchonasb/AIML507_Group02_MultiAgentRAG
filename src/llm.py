"""Unified LLM wrapper supporting OpenAI-compatible/Ollama APIs, local HuggingFace, and Mock mode."""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@dataclass
class UsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    def add(self, prompt_tokens: int, completion_tokens: int, elapsed: float) -> None:
        self.calls += 1
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)
        self.seconds += float(elapsed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "seconds": round(self.seconds, 4),
        }


@dataclass
class LLMClient:
    """Wrapper around OpenAI-compatible (Ollama/vLLM/OpenAI), local HF, or mock LLMs."""

    backend: str = field(default_factory=lambda: os.environ.get("LLM_BACKEND", "openai").lower())
    model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "qwen2.5:7b-instruct"))
    api_base: str = field(default_factory=lambda: os.environ.get("LLM_API_BASE", "http://localhost:11434/v1"))
    api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", "ollama"))
    temperature: float = 0.0
    judge_scoring_mode: str = "auto"  # "auto" | "logprobs" | "confidence"
    stats: UsageStats = field(default_factory=UsageStats)

    _openai_client: Any = field(default=None, init=False, repr=False)
    _hf_model: Any = field(default=None, init=False, repr=False)
    _hf_tokenizer: Any = field(default=None, init=False, repr=False)
    _logprobs_supported: Optional[bool] = field(default=None, init=False, repr=False)

    def _get_openai(self) -> Any:
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=self.api_key, base_url=self.api_base)
        return self._openai_client

    def _get_hf(self) -> Tuple[Any, Any]:
        if self._hf_model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model)
            if self._hf_tokenizer.pad_token_id is None:
                self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

            load_4bit = os.environ.get("LLM_LOAD_IN_4BIT", "0") == "1" and torch.cuda.is_available()
            kwargs: Dict[str, Any] = {
                "device_map": "auto" if torch.cuda.is_available() else None,
            }
            if load_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            else:
                kwargs["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

            self._hf_model = AutoModelForCausalLM.from_pretrained(self.model, **kwargs)
            self._hf_model.eval()
        return self._hf_tokenizer, self._hf_model

    def generate(self, prompt: str, max_tokens: int = 512, system: Optional[str] = None) -> str:
        """Generate text deterministically (temperature=0) and record token/time usage."""
        t0 = time.perf_counter()
        if self.backend == "mock":
            text = self._mock_generate(prompt)
            elapsed = time.perf_counter() - t0
            self.stats.add(len(prompt.split()), len(text.split()), elapsed)
            return text

        if self.backend == "hf":
            import torch

            tok, mdl = self._get_hf()
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            if hasattr(tok, "apply_chat_template"):
                inp_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                inp_text = (f"{system}\n\n{prompt}" if system else prompt)
            inputs = tok(inp_text, return_tensors="pt", truncation=True, max_length=4096).to(mdl.device)
            with torch.no_grad():
                out = mdl.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1]:]
            n_in = int(inputs["input_ids"].shape[1])
            n_out = int(len(gen_ids))
            text = tok.decode(gen_ids, skip_special_tokens=True).strip()
            del out, inputs, gen_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elapsed = time.perf_counter() - t0
            self.stats.add(n_in, n_out, elapsed)
            return text

        # Default: OpenAI-compatible (Ollama, vLLM, OpenAI, Groq, etc.)
        client = self._get_openai()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=max_tokens,
            messages=messages,
        )
        text = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "prompt_tokens", 0) if usage else 0
        ct = getattr(usage, "completion_tokens", 0) if usage else 0
        elapsed = time.perf_counter() - t0
        self.stats.add(pt, ct, elapsed)
        return text

    def generate_batch(self, prompts: List[str], max_tokens: int = 220) -> List[str]:
        """Batch-generate responses (left-padded for HF; sequential fallback otherwise)."""
        if not prompts:
            return []
        if self.backend != "hf":
            return [self.generate(p, max_tokens=max_tokens) for p in prompts]

        import torch

        t0 = time.perf_counter()
        tok, mdl = self._get_hf()
        tok.padding_side = "left"
        texts = [
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            if hasattr(tok, "apply_chat_template")
            else p
            for p in prompts
        ]
        inputs = tok(texts, return_tensors="pt", padding=True).to(mdl.device)
        with torch.no_grad():
            out = mdl.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        gen = out[:, inputs["input_ids"].shape[1] :]
        n_in = int(inputs["attention_mask"].sum())
        n_out = int((gen != (tok.pad_token_id or tok.eos_token_id)).sum())
        decoded = [tok.decode(g, skip_special_tokens=True).strip() for g in gen]
        del out, inputs, gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elapsed = time.perf_counter() - t0
        # Count each prompt in stats.calls so Calls/q remains fair across systems
        self.stats.calls += len(prompts) - 1
        self.stats.add(n_in, n_out, elapsed)
        return decoded

    def yes_no_score_batch(self, prompts: List[str]) -> List[Tuple[float, str]]:
        """Batch-compute Yes/No log-odds scores (left-padded for HF; sequential fallback otherwise)."""
        if not prompts:
            return []
        if self.backend != "hf":
            return [self.yes_no_score(p) for p in prompts]

        import torch

        t0 = time.perf_counter()
        tok, mdl = self._get_hf()
        tok.padding_side = "left"
        texts = [
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            if hasattr(tok, "apply_chat_template")
            else p
            for p in prompts
        ]
        inputs = tok(texts, return_tensors="pt", padding=True).to(mdl.device)
        with torch.no_grad():
            logits = mdl(**inputs).logits[:, -1, :]
            log_probs = torch.log_softmax(logits, dim=-1)

        yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes") if tok.encode(w, add_special_tokens=False)]
        no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no") if tok.encode(w, add_special_tokens=False)]
        elapsed = time.perf_counter() - t0
        self.stats.calls += len(prompts) - 1
        self.stats.add(int(inputs["attention_mask"].sum()), len(prompts), elapsed)

        results: List[Tuple[float, str]] = []
        for row_lp in log_probs:
            yes_lp = max(float(row_lp[i]) for i in yes_ids) if yes_ids else -20.0
            no_lp = max(float(row_lp[i]) for i in no_ids) if no_ids else -20.0
            results.append((yes_lp - no_lp, "hf_logprobs"))
        return results

    def yes_no_score(self, prompt: str) -> Tuple[float, str]:
        """Return (score, method) where higher score = more likely 'Yes'.

        Tries native logprobs (log p(Yes) - log p(No)) when supported, and falls back
        to a 0-10 verbalized confidence score (mapped to [-5, +5]) for APIs like Ollama
        that do not return top_logprobs.
        """
        if self.backend == "mock":
            t0 = time.perf_counter()
            score = self._mock_yes_no(prompt)
            self.stats.add(len(prompt.split()), 1, time.perf_counter() - t0)
            return score, "mock"

        if self.backend == "hf":
            return self._hf_yes_no(prompt), "hf_logprobs"

        use_logprobs = self.judge_scoring_mode == "logprobs" or (
            self.judge_scoring_mode == "auto" and self._logprobs_supported is not False
        )
        if use_logprobs:
            try:
                t0 = time.perf_counter()
                client = self._get_openai()
                resp = client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    max_tokens=1,
                    logprobs=True,
                    top_logprobs=10,
                    messages=[{"role": "user", "content": prompt}],
                )
                top = resp.choices[0].logprobs.content[0].top_logprobs
                lp = {t.token.strip().lower(): float(t.logprob) for t in top}
                if "yes" in lp or "no" in lp:
                    self._logprobs_supported = True
                    usage = getattr(resp, "usage", None)
                    self.stats.add(
                        getattr(usage, "prompt_tokens", 0) if usage else 0,
                        getattr(usage, "completion_tokens", 1) if usage else 1,
                        time.perf_counter() - t0,
                    )
                    return lp.get("yes", -20.0) - lp.get("no", -20.0), "api_logprobs"
            except Exception:
                self._logprobs_supported = False

        # Fallback: Option C from guideline — 0-10 verbalized confidence score
        conf_prompt = (
            prompt.rstrip()
            + "\n\nRate your confidence that the answer is Yes (relevant AND grounded) "
            "on a scale from 0 (definitely No) to 10 (definitely Yes). "
            "Reply with ONLY a single number from 0 to 10."
        )
        raw = self.generate(conf_prompt, max_tokens=8)
        m = re.search(r"\b(10|[0-9](?:\.\d+)?)\b", raw)
        val = float(m.group(1)) if m else 5.0
        val = max(0.0, min(10.0, val))
        return val - 5.0, "confidence_0_10"

    def _hf_yes_no(self, prompt: str) -> float:
        import torch

        t0 = time.perf_counter()
        tok, mdl = self._get_hf()
        messages = [{"role": "user", "content": prompt}]
        if hasattr(tok, "apply_chat_template"):
            inp_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            inp_text = prompt
        inputs = tok(inp_text, return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            logits = mdl(**inputs).logits[0, -1, :]
            log_probs = torch.log_softmax(logits, dim=-1)
        yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes") if tok.encode(w, add_special_tokens=False)]
        no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no") if tok.encode(w, add_special_tokens=False)]
        yes_lp = max(float(log_probs[i]) for i in yes_ids) if yes_ids else -20.0
        no_lp = max(float(log_probs[i]) for i in no_ids) if no_ids else -20.0
        self.stats.add(int(inputs["input_ids"].shape[1]), 1, time.perf_counter() - t0)
        return yes_lp - no_lp

    # --- Deterministic mock helpers for offline smoke testing ---
    @staticmethod
    def _mock_generate(prompt: str) -> str:
        low = prompt.lower()
        if "decompose" in low or '"sub_questions"' in low:
            m = re.search(r"Question:\s*(.+)", prompt)
            q = m.group(1).strip() if m else "test question"
            if " and " in q.lower() and len(q) > 65:
                parts = [p.strip(" ?.") + "?" for p in re.split(r"\band\b", q, maxsplit=1, flags=re.IGNORECASE)]
                return json.dumps({"split": True, "sub_questions": parts[:3]})
            return json.dumps({"split": False, "sub_questions": [q]})
        if "rewrite" in low or "reformulate" in low:
            m = re.search(r"Sub-question:\s*(.+)", prompt)
            return (m.group(1).strip() if m else "retrieval augmented generation") + " method"
        if "evidence_span" in low or "using only the given passage" in low:
            p_match = re.search(r"Passage:\s*(.+?)(?:\n\n|$)", prompt, re.DOTALL)
            passage = p_match.group(1).strip() if p_match else ""
            q_match = re.search(r"Question:\s*(.+)", prompt)
            q_words = {w for w in re.findall(r"[a-z0-9]{4,}", (q_match.group(1) if q_match else "").lower())}
            p_words = set(re.findall(r"[a-z0-9]{4,}", passage.lower()))
            if len(q_words & p_words) >= 2 and passage:
                first_sent = passage.split(".")[0].strip() + "."
                return json.dumps({"answer": first_sent, "evidence_span": first_sent})
            return json.dumps({"answer": "NONE", "evidence_span": ""})
        if "passages:\n" in low:
            passages_block = prompt[low.index("passages:\n") + len("passages:\n"):]
            e_ids = re.findall(r"\[(E\d+)\]", passages_block)
            if not e_ids:
                return "insufficient evidence"
            lines = []
            for eid in e_ids[:2]:
                m = re.search(rf"\[{eid}\][^\n]*?Passage:\s*([^\n]+)", passages_block)
                snippet = m.group(1).strip() if m else "The passage provides supporting details."
                sent = snippet.split(".")[0].strip()
                if sent:
                    lines.append(f"{sent} [{eid}].")
            return " ".join(lines) if lines else "insufficient evidence"
        return "insufficient evidence"

    @staticmethod
    def _mock_yes_no(prompt: str) -> float:
        if "answer: none" in prompt.lower():
            return -6.0
        q_m = re.search(r"Sub-question:\s*(.+)", prompt)
        p_m = re.search(r"Passage:\s*(.+)", prompt, re.DOTALL)
        if not (q_m and p_m):
            return 0.0
        qw = set(re.findall(r"[a-z0-9]{4,}", q_m.group(1).lower()))
        pw = set(re.findall(r"[a-z0-9]{4,}", p_m.group(1).lower()))
        overlap = len(qw & pw)
        return float(overlap - 1.5)
