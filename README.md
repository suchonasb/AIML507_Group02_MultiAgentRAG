# Evidence-Grounded Multi-Agent RAG for Scientific Question Answering

**Repository:** `https://github.com/suchonasb/AIML507_Group02_MultiAgentRAG`  
**Group:** AIML507 Group 02

Four-agent RAG system inspired by **SQuAI** (Besrour et al., CIKM '25) and **MAIN-RAG** (Chang et al., ACL '25), evaluated against two comparable single-agent RAG baselines (**B1** and **B2**) and two ablations (`no_decomposer`, `no_judge`) on a curated 200-paper arXiv corpus and 50-question benchmark.

## Repository Structure
- `src/`: Agents, hybrid retrieval (`e5-base-v2` + BM25 + RRF + `bge-reranker-base`), ingestion, chunking, indexing, and pipeline.
- `data/`: `papers.csv` (200 arXiv papers) and `questions.csv` (10 `tune` + 40 `test` questions).
- `evaluation/`: `test_questions.csv` and `run_evaluation.py` submission wrapper.
- `eval/`: Core evaluation scripts (`run_experiments.py`, `metrics.py`, `make_table.py`, `human_eval.py`).
- `results/`: Measured results (`results.csv`, `comparison_chart.png`, `human_eval_sheet.csv`, `human_eval_summary.csv`).
- `demo/`: Sample inputs and verified outputs (`sample_inputs_outputs.md`).
- `report/`: Project report (`Group02_Report.pdf` and source files).
- `slides/`: Presentation slides (`Group02_Slides.pdf` and `Group02_Slides.pptx`).

## Architecture
- **Decomposer:** Splits multi-part questions into 1–3 targeted sub-questions (JSON output).
- **Hybrid Retriever:** Combines `intfloat/e5-base-v2` (FAISS flat inner-product index on normalized vectors) and `rank_bm25`, rescaled per query via min-max normalization (`alpha = 0.65` dense weight).
- **Generator:** Extracts a Question–Answer–Evidence (`Q-A-E`) triplet per passage (or `NONE`).
- **Judge + Feedback Loop:** Scores each triplet using `log p(Yes) - log p(No)` (with automatic fallback to 0–10 verbalized confidence when an API omits `logprobs`), applies the adaptive threshold $\mu - n \cdot \sigma$ ($n = 0.5$), and triggers a 1-shot query rewrite if no chunks are kept.
- **Answer Generator + Citation Check:** Synthesizes `[E#]`-cited answers (or `"insufficient evidence"`), verifies every cited ID exists, and maps each factual sentence to its best-matching chunk sentence offsets.

## Setup (Local or Kaggle)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Kaggle: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Running on Kaggle with Ollama + Qwen
```bash
# In a Kaggle notebook cell:
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
ollama pull qwen2.5:7b-instruct
```
Set `LLM_BACKEND=openai`, `LLM_API_BASE=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, `LLM_MODEL=qwen2.5:7b-instruct` in `.env` (or environment variables).

### Running on Kaggle GPU with HuggingFace `transformers`
Set `LLM_BACKEND=hf` and `LLM_MODEL=Qwen/Qwen2.5-7B-Instruct` in `.env`. This directly computes `log p(Yes) - log p(No)` from token logits.

## Quickstart Commands

1. **Ingest & Clean PDFs** (use `--limit 5` for a quick test, omit for all 200 papers):
   ```bash
   python -m src.ingest --limit 5
   ```
2. **Chunk & Build Hybrid Index**:
   ```bash
   python -m src.chunk
   python -m src.index
   ```
3. **Interactive CLI Demo**:
   ```bash
   python -m src.demo --question "How does MAIN-RAG filter retrieved documents without training data?"
   ```
4. **Run Evaluation** (on `tune` or `test` split):
   ```bash
   python -m evaluation.run_evaluation --split test --ablations
   # Or run individual steps directly:
   python -m eval.run_experiments --split test --limit 5
   python -m eval.metrics --split test
   python -m eval.make_table
   ```

## Credits & Attribution
- **SQuAI** (BSD-3 License): Besrour et al., *"SQuAI: Scientific Question-Answering with Multi-Agent Retrieval-Augmented Generation,"* CIKM 2025. Used as architectural and prompt-design reference (`QuestionSplitter`, Q-A-E Generator, Judge, Citation Answer Generator).
- **MAIN-RAG**: Chang et al., *"MAIN-RAG: Multi-Agent Filtering Retrieval-Augmented Generation,"* ACL 2025. Used for the adaptive relevance filtering threshold ($\mu - n \cdot \sigma$).
