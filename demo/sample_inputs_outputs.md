# Sample Inputs & Outputs

Run the interactive demo locally or on Kaggle with:
```bash
python -m src.demo --question "<YOUR_QUESTION>"
```

All outputs below are from the verified `multiagentrag-v1.ipynb` run (`Qwen/Qwen2.5-7B-Instruct` 4-bit, `intfloat/e5-base-v2` + `BM25` + `RRF` + `BAAI/bge-reranker-base`).

---

## Example 1 — Multi-Part In-Corpus Question (Cell 12)

**Input:**
> `How does Corrective RAG (CRAG) augment retrieval when static-corpus results are sub-optimal, and how does the Context Awareness Gate (CAG) decide whether a query requires external retrieval?`

**Decomposer:**
- `Split: True`
- Sub-questions:
  1. `How does Corrective RAG (CRAG) augment retrieval when static-corpus results are sub-optimal?`
  2. `How does the Context Awareness Gate (CAG) decide whether a query requires external retrieval?`

**Output (`Status: answered`):**
> Corrective RAG (CRAG) augments retrieval by integrating large-scale web searches when static-corpus results are sub-optimal [E2][E3]. The Context Awareness Gate (CAG) decides whether a query requires external retrieval by classifying the query’s nature and deciding whether the query needs external context based on a confidence degree quantified by a lightweight retrieval evaluator [E2]. If the query needs external context, CAG triggers retrieval; otherwise, it relies on the internal knowledge of the model [E1].

**Citations:**
- `[E1]` `2411.16133__Method__001` (offsets 168–531)
- `[E2]` `2401.15884__Method__000` (offsets 559–815)
- `[E3]` `2401.15884__Discussion__002` (offsets 2108–2343)

---

## Example 2 — Out-of-Corpus Unanswerable Question (Cell 12)

**Input:**
> `How do the special reflection tokens ([Retrieve], [IsRel], [IsSup], and [IsUse]) in Asai et al.'s Self-RAG framework control adaptive retrieval and self-critique?`

**Decomposer:** `Split: False`

**Judge & Feedback Loop:** All 12 retrieved/retried passages scored below `judge_floor = -1.5` (`-3.74` to `-26.375`), `Kept: []`.

**Output (`Status: insufficient`):**
> `insufficient evidence`

---

## Example 3 — Simple Benchmark Questions (Cell 22)

### Q01 (FLARE)
**Input:** `In Forward-Looking Active Retrieval Augmented Generation (FLARE), how does the model decide when to retrieve additional documents during long-form generation?`

**Kept Chunks:** `['2305.06983__Conclusion__000', '2305.06983__Abstract__000', '2305.06983__System__001', '2305.06983__Appendix__000', '2305.06983__System__004']`

**Output:**
> The model decides to retrieve additional documents when the upcoming sentence contains low-confidence tokens, specifically when the language model (LM) generates a low-probability token [E2]. The model generates a temporary next sentence using the LM without conditioning on retrieved documents [E3]. If the LM is confident about this sentence, it accepts it without retrieving additional information [E4]. If not, it uses the sentence to formulate search queries and retrieves relevant documents before regenerating the next sentence [E4]. [E3][E4]

### Q02 (Parametric RAG)
**Input:** `Where does Parametric RAG integrate external knowledge inside an LLM, and what online cost does this eliminate compared to in-context RAG?`

**Kept Chunks:** `['2501.15915__Abstract__001', '2501.15915__Methods__001', '2501.15915__Conclusion__000', '2501.15915__Abstract__000']`

**Output:**
> Parametric RAG integrates external knowledge directly into the parameters of feed-forward networks of an LLM through document parameterization [E1][E2][E4]. This approach eliminates the online computational cost of injecting multiple documents into the LLMs' input context compared to in-context RAG [E1][E2][E3].

### Q03 (MAIN-RAG)
**Input:** `How does MAIN-RAG filter retrieved documents without requiring training data, and what answer accuracy improvement does it report across four QA benchmarks?`

**Kept Chunks:** `['2501.00332__Abstract__000', '2501.00332__Abstract__001', '2501.00332__Introduction__003', '2501.00332__Conclusion__000', '2501.00332__Introduction__002', '2501.00332__Introduction__004', '2501.00332__Experiments__004', '2501.00332__Experiments__005']`

**Output:**
> 1. How does MAIN-RAG filter retrieved documents without requiring training data [E1]? - MAIN-RAG uses a training-free multi-agent filtering approach where multiple LLM agents collaboratively filter and rank retrieved documents [E1]. The framework dynamically adjusts the relevance threshold based on the score distribution of retrieved documents, which allows it to handle diverse queries effectively and maintain robust performance without needing additional labeled data or model fine-tuning.[E3][E5][E6] 2. What answer accuracy improvement does MAIN-RAG report across four QA benchmarks [E2]? - MAIN-RAG reports a 2-11% improvement in answer accuracy across four QA benchmarks compared to baseline RAG approaches while reducing the inclusion of irrelevant documents.[E6][E7][E8]
